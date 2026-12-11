//! Fused gate and up NVFP4 GEMM, SwiGLU, then `w2` tiles.

use crate::Site;
use crate::mm::{self, MmCfg, THREADS};
use crate::quant::{self, padded, quant_len};
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::{MatmulBase, check_mm_base_with};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree, load_key,
};
use tessera_mem::form::Form;
use tessera_mem::nvfp4::NVFP4_MMA;

// Off by default: a recipe turns it on with `enable=1`.
tessera_lower::knob_table! {
    kernel "cuda_nvfp4_dual" as DualTune;
    search = 0, knob 0..=1;
    enable = 0, knob 0..=1;
}

/// f32 elements of `w2` tiles, one exponent per 64 columns.
fn dual_len(m: usize, nf: usize) -> usize {
    quant_len(m, nf) + padded(m) * nf / 256
}

/// Gate and up GEMMs on quantized rows, stored as SwiGLU.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_dual",
    sizes = [self.m, self.nf, self.k],
    work = 2.0 * (self.m as f64) * (self.nf as f64) * (self.k as f64),
    accepts = dual_accepts,
    emits = tessera_device::f32_only,
    needs = Needs {
        mxfp8_tile: true,
        dynamic_shared: mm::smem(self.cfg),
        ..needs(Backend::Cuda, 0, THREADS)
    },
    order = Order::PerConfig,
    source = mm::mm_text_with("cuda_nvfp4_dual", io_defs(dual_defs(self), false, false, false)),
    launches = dual_launches,
    shape = Shape::grid((self.nf / 64, self.m.div_ceil(256)), THREADS),
    load = dual_load,
    load_key = load_key((self.m, self.nf, self.k, self.cfg, self.search)),
    unproven,
)]
struct CudaNvfp4Dual {
    m: usize,
    nf: usize,
    k: usize,
    cfg: MmCfg,
    search: bool,
}

fn dual_defs(k: &CudaNvfp4Dual) -> Vec<(&'static str, usize)> {
    let mut defs = k.cfg.defs().to_vec();
    defs.push(("NV4_SEARCH", usize::from(k.search)));
    defs
}

fn dual_accepts(_: &CudaNvfp4Dual, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == NVFP4_MMA.name(),
        _ => false,
    }
}

fn dual_launches(k: &CudaNvfp4Dual, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.nf),
        Arg::count(k.k),
    ];
    let shape = k.shape().expect("a grid");
    vec![Launch { args, shape }]
}

fn dual_load(k: &CudaNvfp4Dual, rows: usize) -> Option<Load> {
    let mut load = mm::CudaNvfp4Mm {
        m: k.m,
        n: 2 * k.nf,
        k: k.k,
        y_bf16: false,
        cfg: k.cfg,
    }
    .load(rows)?;
    load.written = (4 * dual_len(k.m, k.nf)) as f64;
    Some(load)
}

/// Rescales each row's tile scales onto one row scale.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_fix",
    sizes = [self.m, self.k],
    work = (self.m as f64) * (self.k as f64) / 16.0,
    accepts = form.name() == "f32",
    emits = tessera_device::f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    },
    order = Order::PerConfig,
    source = quant::quant_text_with("cuda_nvfp4_fix", []),
    launches = fix_launches,
    shape = Shape::grid((padded(self.m) / 8, 1), 256),
    load = fix_load,
    load_key = load_key((self.m, self.k)),
    overwrites,
    unproven,
)]
struct CudaNvfp4Fix {
    m: usize,
    k: usize,
}

fn fix_launches(k: &CudaNvfp4Fix, step: &Step) -> Vec<Launch> {
    let args = vec![step.read(0), Arg::count(k.m), Arg::count(k.k)];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn fix_load(k: &CudaNvfp4Fix, _: usize) -> Option<Load> {
    let bytes = (padded(k.m) * k.k / 8) as f64;
    Some(Load {
        threads: padded(k.m) * 32,
        group: 256,
        trips: (k.k / 2048).max(1) as f64,
        reads: vec![bytes],
        written: bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn single_reader(tree: &Tree, t: T, reader: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && tree.readers_of(t).into_iter().all(|u| u == reader)
}

fn nvfp4(tree: &Tree, mat: T) -> Option<MatmulBase> {
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    (b.form.name() == NVFP4_MMA.name() && b.k.is_multiple_of(128)).then_some(b)
}

/// The gate and up matmuls of a SwiGLU `w2` input.
fn gate_up(tree: &Tree, w2: &MatmulBase, mat: T) -> Option<[(T, MatmulBase); 2]> {
    let mul = w2.x;
    if !single_reader(tree, mul, mat) || tree.node(mul).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = tree.node(mul).args[..] else {
        return None;
    };
    for (silu, up) in [(a, b), (b, a)] {
        let act = Term::Stage(Stage::Act(Act::Silu));
        if !single_reader(tree, silu, mul) || tree.node(silu).term != act {
            continue;
        }
        let [gate] = tree.node(silu).args[..] else {
            continue;
        };
        let mm = Term::Op(Op::Matmul);
        if !single_reader(tree, gate, silu)
            || !single_reader(tree, up, mul)
            || tree.node(gate).term != mm
            || tree.node(up).term != mm
        {
            continue;
        }
        let (g, u) = (nvfp4(tree, gate)?, nvfp4(tree, up)?);
        let same = g.x == u.x && g.k == u.k && g.m == w2.m && u.m == w2.m;
        if same && g.n == w2.k && u.n == w2.k {
            return Some([(gate, g), (up, u)]);
        }
    }
    None
}

/// A SwiGLU MLP into `w2`: dual GEMM, fix-up, then `w2`.
pub fn dual_site(tree: &Tree, at: T) -> Option<Site> {
    if DualTune::of(&tree.knobs).enable() == 0 {
        return None;
    }
    let w2 = nvfp4(tree, at)?;
    let [(gate, g), (up, u)] = gate_up(tree, &w2, at)?;
    let nf = w2.k;
    if !nf.is_multiple_of(128) || !mm::fits(w2.m, 2 * nf, g.k) || !mm::fits(w2.m, w2.n, nf) {
        return None;
    }
    let y_bf16 = mm::out_bf16(tree, at)?;
    let cfg = mm::cfg_at(tree, w2.m);
    let dual = CudaNvfp4Dual {
        m: w2.m,
        nf,
        k: g.k,
        cfg,
        search: DualTune::at(
            &tree.knobs,
            Target {
                rows: w2.m as u64,
                chip: &tree.chip,
            },
        )
        .search()
            > 0,
    };
    let fix = CudaNvfp4Fix { m: w2.m, k: nf };
    let out = mm::CudaNvfp4Mm {
        m: w2.m,
        n: w2.n,
        k: nf,
        y_bf16,
        cfg,
    };
    let len = dual_len(w2.m, nf);
    let after = vec![
        Draft::new(
            dual,
            [Read::Draft(0), Read::Node(g.w), Read::Node(u.w)],
            len,
        ),
        Draft::new(fix, [Read::Draft(1)], len),
        Draft::new(out, [Read::Draft(2), Read::Node(w2.w)], w2.m * w2.n),
    ];
    Some(Site {
        x: g.x,
        m: g.m,
        k: g.k,
        x_bf16: g.x_bf16,
        readers: vec![gate, up],
        after,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    dual_site(tree, at).map(|s| s.quantized(tree))
}

tessera_device::cuda_rule!("cuda_nvfp4_dual", propose);
