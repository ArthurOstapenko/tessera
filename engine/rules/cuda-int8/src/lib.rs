//! CUDA decode and Tensor-Core matmul for int8 group weights.

use tessera_cuda_linear::{match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree};
use tessera_lower::{GUESS, load_key};

const SRC: &str = include_str!("int8_g.cu");

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda(
        "int8_g.kernel",
        SRC,
        &[
            (
                "linear_util.cuh",
                include_str!("../../cuda-linear/src/linear_util.cuh")
            ),
            (
                "prefill_util.cuh",
                include_str!("../../cuda-linear/src/prefill_util.cuh")
            )
        ]
    )
);

tessera_lower::knob_table! {
    kernel "cuda_int8_g" as Tune;
    warps = 4, knob 1..=8;
    warps = 8, rows 1..=1, chip "sm_121";
    rn = 4, knob 1..=8;
    g128_rn, knob 1..=8, unset;
    g128_rn = 2, rows 7..=8, chip "sm_121";
    min_rows = 9, knob 2..=4096;
    swizzle = 8, knob 1..=64;
    fast_pipe = 1, knob 0..=1;
    pipe_min_rows = 129, knob 1..=4096;
}

/// Each int8 group form and its group size.
const FORMS: [(&str, usize); 4] = [
    ("int8_g16", 16),
    ("q8_0", 32),
    ("int8_g64", 64),
    ("int8_g128", 128),
];

/// Rows one matmul tile covers, and the outputs.
const TILE: [usize; 2] = [128, 128];

/// Inputs one matmul stage reads.
const STAGE: usize = 128;

/// The decode entry for `m` rows, or the matmul.
fn entry_for(m: usize, tall: bool) -> &'static str {
    match (tall, m) {
        (true, _) => "tessera_i8g_mm",
        (_, 1) => "tessera_i8g_mv_r1",
        (_, 2) => "tessera_i8g_mv_r2",
        (_, 3..=4) => "tessera_i8g_mv_r4",
        _ => "tessera_i8g_mv_r8",
    }
}

/// An int8 group matmul: decode GEMV or tiled matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_int8_g",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((self.m, self.n, self.k, self.group, self.io, self.warps, self.rn, self.swizzle, self.tall, self.fast_pipe)),
)]
struct Int8G {
    m: usize,
    n: usize,
    k: usize,
    group: usize,
    /// Whether x and y are bf16.
    io: [bool; 2],
    warps: usize,
    rn: usize,
    /// Output tiles in one band the matmul walks down.
    swizzle: usize,
    tall: bool,
    fast_pipe: bool,
    form: &'static dyn Stored,
}

impl Int8G {
    /// Bytes of one weight block: a scale and its codes.
    fn block(&self) -> usize {
        self.group + 2
    }
}

fn kernel_needs(k: &Int8G) -> Needs {
    if k.tall {
        let cb = STAGE + 2 * STAGE / k.group;
        let row = if cb.is_multiple_of(8) {
            cb
        } else {
            (cb + 4).next_multiple_of(8)
        };
        let stages = if k.fast_pipe { 2 } else { 1 };
        let sx_cols = if k.fast_pipe { STAGE / 2 } else { STAGE };
        let stage = stages * TILE[1] * row + TILE[0] * sx_cols * 2;
        return Needs {
            dynamic_shared: stage.max(64 * 132 * 4),
            ..needs(Backend::Cuda, 0, 256)
        };
    }
    needs(Backend::Cuda, k.warps * k.rn * 8 * k.block(), k.warps * 32)
}

fn kernel_accepts(k: &Int8G, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.io[0]),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &Int8G, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.io[1])
}

fn kernel_source(k: &Int8G) -> Source {
    let mut defs = vec![
        ("I8G_G", k.group),
        ("I8G_WARPS", k.warps),
        ("I8G_RN", k.rn),
        ("I8G_SW", k.swizzle),
        ("I8G_FAST_PIPE", usize::from(k.fast_pipe)),
    ];
    for (flag, name) in k.io.into_iter().zip(["X_BF16", "Y_BF16"]) {
        if flag {
            defs.push((name, 1));
        }
    }
    cuda_source_with(entry_for(k.m, k.tall), defs)
}

fn kernel_shape(k: &Int8G) -> Shape {
    match k.tall {
        true => Shape::Grid {
            across: k.n.div_ceil(TILE[1]),
            down: k.m.div_ceil(TILE[0]),
            threads: 256,
        },
        false => Shape::Grid {
            across: k.n.div_ceil(k.warps * k.rn),
            down: 1,
            threads: k.warps * 32,
        },
    }
}

fn kernel_launches(k: &Int8G, step: &Step) -> Vec<Launch> {
    let counts = [k.m, k.n, k.k].map(Arg::count);
    let args = [step.read(0), step.read(1), step.out()];
    vec![Launch {
        args: args.into_iter().chain(counts).collect(),
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Int8G, _: usize) -> Option<Load> {
    let [x_w, y_w] = k.io.map(|b| if b { 2 } else { 4 });
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let (x_bytes, y_bytes) = ((k.m * k.k * x_w) as f64, (k.m * k.n * y_w) as f64);
    let Shape::Grid {
        across,
        down,
        threads,
    } = kernel_shape(k)
    else {
        return None;
    };
    // Tiles re-read x per output tile, w per row tile.
    let (reads, trips, trip) = match k.tall {
        true => (
            vec![
                w_bytes * (down as f64).sqrt(),
                x_bytes * (across as f64).sqrt(),
            ],
            (k.k / 16) as f64,
            Ops {
                bf16_flops: (2 * TILE[0] * TILE[1] * 16 / threads) as f64,
                int: 24.0,
                held: 64.0,
                loads: 2.0,
                ..Ops::default()
            },
        ),
        false => (
            vec![w_bytes, x_bytes],
            (k.k / (8 * k.group)) as f64,
            Ops {
                float: (k.m * k.rn * k.group / 4) as f64,
                int: (k.rn * k.group / 2) as f64,
                loads: (k.rn * k.block()).div_ceil(64) as f64,
                ..Ops::default()
            },
        ),
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        trip: Ops {
            width: 16.0,
            fresh: 1.0,
            ..trip
        },
        reads,
        written: y_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

/// Whether each weight stage starts 4-byte aligned.
fn stage_aligned(group: usize) -> bool {
    (STAGE + 2 * STAGE / group).is_multiple_of(4)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    for (name, group) in FORMS {
        let Some(site) = match_matmul(tree, at, name, group) else {
            continue;
        };
        let target = Target {
            rows: site.m as u64,
            chip: &tree.chip,
        };
        let tune = Tune::at(&tree.knobs, target);
        let tall = site.m >= tune.min_rows();
        let fits = match tall {
            true => {
                site.k.is_multiple_of(STAGE) && site.n.is_multiple_of(4) && stage_aligned(group)
            }
            false => site.k.is_multiple_of(8 * group) && (1..=8).contains(&site.m),
        };
        if !fits {
            return None;
        }
        let rn = if group == 128 {
            tune.g128_rn().unwrap_or(tune.rn())
        } else {
            tune.rn()
        };
        let fast_pipe = tune.fast_pipe() != 0 && (!tall || site.m >= tune.pipe_min_rows());
        let kernel = Int8G {
            m: site.m,
            n: site.n,
            k: site.k,
            group,
            io: [site.x_bf16, site.y_bf16],
            warps: tune.warps(),
            rn,
            swizzle: tune.swizzle(),
            tall,
            fast_pipe,
            form: site.form,
        };
        let draft = Draft::new(kernel, [site.x_t, site.w_t], site.m * site.n);
        return Some(vec![draft]);
    }
    None
}

cuda_rule!("cuda_int8_g", propose);
