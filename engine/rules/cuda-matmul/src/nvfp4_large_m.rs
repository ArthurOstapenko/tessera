//! Persistent warp-specialized NVFP4 large-M prefill GEMM for Blackwell.

use tessera_cuda_linear::check_grid;
use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_linear::Projections;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, T, load_key,
};

pub(crate) const SRC: &str = include_str!("nvfp4_large_m.cu");
pub(crate) const GLU_SRC: &str = include_str!("nvfp4_large_m_glu.cuh");

/// Minimum token rows to engage large-M or small-tail kernels.
pub(crate) const MIN_ROWS: usize = 65;
/// Upper row bound for the 2-CTA/SM 128x64x128 small-tail specialization.
pub(crate) const TAIL_MAX_ROWS: usize = 256;
/// Minimum output columns to amortize persistent warp-specialization.
pub(crate) const MIN_N: usize = 512;
/// Minimum output tiles so persistent warp-specialization amortizes launch overhead.
pub(crate) const MIN_TILES: usize = 16;
pub(crate) const MIN_TAIL_TILES: usize = 32;
/// Dynamic SMEM sizes matching `static_assert(sizeof(...))` in `nvfp4_large_m.cu`.
pub(crate) const SMEM_STD: usize = 90_752;
pub(crate) const SMEM_STREAM: usize = 94_336;
pub(crate) const SMEM_TAIL: usize = 47_232;
pub(crate) const SMEM_GLU_PACK: usize = 99_456;
const THREADS: usize = 384;
const TAIL_THREADS: usize = 256;
const LOCAL: &[(&str, &str)] = &[
    ("nvfp4_common.cuh", super::nvfp4::NVFP4_COMMON_CUH),
    ("nvfp4_large_m_glu.cuh", GLU_SRC),
];

tessera_device::device_module!(
    nv4_lm_cuda,
    nv4_lm_source_with = Cuda("nvfp4_large_m.kernel", SRC, LOCAL)
);

pub(crate) fn is_blackwell(chip: &str) -> bool {
    matches!(chip, "sm_120" | "sm_120a" | "sm_121" | "sm_121a")
}

pub(crate) fn tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(256).saturating_mul(n.div_ceil(128))
}

pub(crate) fn tail_tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(128).saturating_mul(n.div_ceil(64))
}

pub(crate) fn use_tail_128x64(m: usize) -> bool {
    (MIN_ROWS..=TAIL_MAX_ROWS).contains(&m)
}

pub(crate) fn glu_pack_tile_count(m: usize, n: usize) -> usize {
    m.div_ceil(256).saturating_mul(n.div_ceil(64))
}

pub(crate) fn use_tiled_align(
    chip: &str,
    m: usize,
    k: usize,
    scale: Option<f32>,
    n: usize,
) -> bool {
    let (tiles, min_tiles) = if use_tail_128x64(m) {
        (tail_tile_count(m, n), MIN_TAIL_TILES)
    } else {
        (tile_count(m, n), MIN_TILES)
    };
    is_blackwell(chip)
        && scale.is_some()
        && m >= MIN_ROWS
        && n >= MIN_N
        && k.is_multiple_of(64)
        && tiles >= min_tiles
}

pub(crate) fn stream_weights(m: usize, k: usize, units: usize) -> bool {
    // Stream weights on small-L2 parts so activations stay L2-resident.
    k >= 12_288 && m <= 2048 && units <= 64
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_draft(
    chip: &str,
    units: usize,
    group: &Projections,
    x: Read,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    multi: bool,
    scale: f32,
    form: &'static dyn Stored,
) -> Option<Draft> {
    if !is_blackwell(chip) || m < MIN_ROWS || n < MIN_N || !k.is_multiple_of(64) {
        return None;
    }
    let tail = use_tail_128x64(m);
    let (tiles, min_tiles) = if tail {
        (tail_tile_count(m, n), MIN_TAIL_TILES)
    } else {
        (tile_count(m, n), MIN_TILES)
    };
    if tiles < min_tiles {
        return None;
    }
    let sms = units.max(1);
    let ctas = if tail {
        tiles.min(sms.saturating_mul(2))
    } else {
        tiles.min(sms)
    };
    let stream_w = tail || stream_weights(m, k, sms);
    let kernel = Nv4LargeM {
        widths: group.widths(),
        weight_bytes: group.weight_bytes(form, k),
        m,
        n,
        k,
        flags,
        multi,
        stream_w,
        tail,
        ctas,
        scale,
        form,
    };
    check_grid(kernel.grid())?;
    Some(group.draft(kernel, x, m))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_large_m",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.11,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        mxfp8_tile: true,
        dynamic_shared: self.dyn_smem(),
        ..needs(Backend::Cuda, 0, self.threads())
    },
    accepts = weight_x_accepts(input.min(1), false, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    emits_at = x_accepts(self.flags & 2 != 0, form),
    source = nv4_lm_source_with(self.entry(), self.defs()),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.widths, self.k, self.flags, self.multi, self.stream_w, self.tail, self.ctas)),
)]
struct Nv4LargeM {
    widths: [usize; 4],
    weight_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    multi: bool,
    stream_w: bool,
    tail: bool,
    ctas: usize,
    scale: f32,
    form: &'static dyn Stored,
}

impl Nv4LargeM {
    fn entry(&self) -> &'static str {
        if self.tail {
            "tessera_nvfp4_tail_128x64"
        } else {
            "tessera_nvfp4_large_m"
        }
    }

    fn threads(&self) -> usize {
        if self.tail { TAIL_THREADS } else { THREADS }
    }

    fn defs(&self) -> Vec<(&'static str, usize)> {
        let mut d = vec![
            ("NV4LM_MULTI", usize::from(self.multi)),
            ("NV4LM_STREAM_W", usize::from(self.stream_w)),
        ];
        if self.tail {
            d.push(("NV4LM_TAIL", 1));
        }
        d
    }

    fn dyn_smem(&self) -> usize {
        if self.tail {
            SMEM_TAIL
        } else if self.stream_w {
            SMEM_STREAM
        } else {
            SMEM_STD
        }
    }

    fn grid(&self) -> Shape {
        Shape::grid((self.ctas, 1), self.threads())
    }

    fn make_launches(&self, step: &tessera_lower::Step) -> Vec<Launch> {
        let mut launch = Projections::launch(
            step,
            [self.m, self.k],
            self.widths,
            self.flags,
            self.multi,
            self.grid(),
        );
        launch.args.push(Arg::value(&self.scale));
        vec![launch]
    }

    fn traffic(&self) -> Load {
        let y = if self.flags & 2 != 0 { 2 } else { 4 };
        let tiles = if self.tail {
            tail_tile_count(self.m, self.n)
        } else {
            tile_count(self.m, self.n)
        };
        let stages = self.k.div_ceil(128);
        let trip = Ops {
            int: if self.tail { 12.0 } else { 24.0 },
            loads: if self.tail { 8.0 } else { 14.0 },
            fresh: 1.0,
            width: 16.0,
            bf16_flops: if self.tail { 8_192.0 } else { 16_384.0 },
            ..Ops::default()
        };
        let bytes_x = self.m * self.k / 16 * 9;
        Load {
            group: self.threads(),
            threads: self.ctas * self.threads(),
            group_bytes: self.dyn_smem() as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![self.weight_bytes as f64, bytes_x as f64],
            written: (y * self.m * self.n) as f64,
            flight: if self.tail { 128.0 } else { 224.0 },
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_glu_pack_draft(
    chip: &str,
    units: usize,
    x: Read,
    w_gate: T,
    w_up: T,
    m: usize,
    n: usize,
    k: usize,
    out_words: usize,
    sigmoid: bool,
    in_scale: f32,
    out_scale: f32,
    form: &'static dyn Stored,
) -> Option<Draft> {
    if !is_blackwell(chip)
        || m < MIN_ROWS
        || n < MIN_N
        || !k.is_multiple_of(64)
        || !out_scale.is_finite()
        || out_scale <= 0.0
        || !in_scale.is_finite()
        || in_scale < 0.0
    {
        return None;
    }
    let tiles = glu_pack_tile_count(m, n);
    if tiles < MIN_TILES {
        return None;
    }
    let ctas = tiles.min(units.max(1));
    let kernel = Nv4LargeMGluPack {
        m,
        n,
        k,
        out_words,
        sigmoid,
        ctas,
        in_scale,
        out_scale,
        weight_bytes: form.bytes(n * k),
        form,
    };
    check_grid(kernel.grid())?;
    Some(Draft::new(
        kernel,
        [x, Read::Node(w_gate), Read::Node(w_up)],
        out_words,
    ))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_large_m_glu_pack",
    sizes = [self.m, self.n, self.k],
    work = 2.0 * self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        mxfp8_tile: true,
        dynamic_shared: SMEM_GLU_PACK,
        ..needs(Backend::Cuda, 0, THREADS)
    },
    accepts = weight_x_accepts(input.min(1), false, self.form, form),
    emits = x_accepts(false, form),
    source = nv4_lm_source_with("tessera_nvfp4_large_m_glu_pack", vec![("NV4LM_GLU_PACK", 1)]),
    launches = self.make_launches(step),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.n, self.k, self.out_words, self.sigmoid, self.ctas)),
)]
struct Nv4LargeMGluPack {
    m: usize,
    n: usize,
    k: usize,
    out_words: usize,
    sigmoid: bool,
    ctas: usize,
    in_scale: f32,
    out_scale: f32,
    weight_bytes: usize,
    form: &'static dyn Stored,
}

impl Nv4LargeMGluPack {
    fn grid(&self) -> Shape {
        Shape::grid((self.ctas, 1), THREADS)
    }

    fn make_launches(&self, step: &tessera_lower::Step) -> Vec<Launch> {
        let flags = u32::from(self.sigmoid);
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(self.m),
            Arg::count(self.n),
            Arg::count(self.k),
            Arg::value(&flags),
            Arg::value(&self.in_scale),
            Arg::value(&self.out_scale),
        ];
        vec![Launch {
            args,
            shape: self.grid(),
        }]
    }

    fn traffic(&self) -> Load {
        let tiles = glu_pack_tile_count(self.m, self.n);
        let stages = self.k.div_ceil(128);
        let trip = Ops {
            int: 24.0,
            loads: 14.0,
            fresh: 1.0,
            width: 16.0,
            bf16_flops: 16_384.0,
            ..Ops::default()
        };
        let bytes_x = self.m * self.k / 16 * 9;
        Load {
            group: THREADS,
            threads: self.ctas * THREADS,
            group_bytes: SMEM_GLU_PACK as f64,
            trips: (tiles.div_ceil(self.ctas) * stages) as f64,
            trip,
            reads: vec![
                bytes_x as f64,
                self.weight_bytes as f64,
                self.weight_bytes as f64,
            ],
            written: (self.out_words * 4) as f64,
            flight: 224.0,
        }
    }
}
