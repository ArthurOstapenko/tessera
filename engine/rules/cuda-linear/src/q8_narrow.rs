//! Warp-split-K narrow Q8_0 epilogue and down+inject CUDA rules.

use crate::mxfp8_narrow::{match_hc_di, narrow_mid_bf16};
use crate::{match_matmul_with, plain_bf16};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::gemv_epilogue;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{BF16_FORM, Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key,
};

pub(crate) const SRC: &str = include_str!("q8_narrow.cu");
const SM_WORDS: usize = 140;
const MAX_GRID_Y: usize = 65_535;
const MAX_K: usize = (u32::MAX as usize) - 512;
const MAX_N: usize = (u32::MAX as usize) - 16;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("q8_narrow.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "q8_narrow" as Q8NarrowTune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint, knob 0..=2, unset;
    max_narrow_n = 512, knob 0..=u32::MAX as u64;
    min_narrow_k = 2048, knob 32..=u32::MAX as u64;
    max_rows = 4, knob 0..=u32::MAX as u64;
    row_tile = 0, knob 0..=8;
}

fn load_hint(hint: Option<usize>, chip: &str) -> usize {
    hint.unwrap_or(usize::from(chip.starts_with("sm_121")))
}

fn mt_for(m: usize, cap: usize) -> usize {
    if cap == 0 {
        return match m {
            1 => 1,
            2..=4 => 2,
            _ => 4,
        };
    }
    let raw = match m {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        _ => 8,
    };
    let lim = match cap {
        1 => 1,
        2..=3 => 2,
        4..=7 => 4,
        _ => 8,
    };
    raw.min(lim)
}

fn q8_smem(warps: usize, mt: usize) -> usize {
    (warps * SM_WORDS + mt * warps) * 4
}

fn q8_grid(cols: usize, m: usize, mt: usize) -> (usize, usize) {
    (cols, m.div_ceil(mt))
}

fn q8_cfg(tune: &Q8NarrowTune<'_>, m: usize, k: usize, chip: &str) -> [usize; 4] {
    [
        tune.warps().min(k.div_ceil(512)).max(1),
        tune.min_blocks(),
        load_hint(tune.load_hint(), chip),
        mt_for(m, tune.row_tile()),
    ]
}

fn check_q8_bounds(m: usize, cols: usize, k: usize, mt: usize) -> Option<()> {
    if m == 0 || cols == 0 || cols > MAX_N || !(32..=MAX_K).contains(&k) || !k.is_multiple_of(32) {
        return None;
    }
    let gy = m.div_ceil(mt);
    if gy > MAX_GRID_Y || cols > i32::MAX as usize {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(cols).ok()?;
    u32::try_from(k).ok()?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(cols)?.checked_mul(4)?;
    cols.checked_mul((k / 32).checked_mul(34)?)?;
    Some(())
}

/// Narrow Q8_0 GEMV/small-M kernel with fused elementwise epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_q8_narrow",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, q8_smem(self.cfg[0], self.cfg[3]), self.cfg[0] * 32),
    accepts = match input {
        0 => plain_bf16(form) == Some(self.x_bf16),
        1 => form.name() == "q8_0",
        _ => false,
    },
    emits = x_accepts(self.y_bf16, form),
    source = narrow_source(self),
    launches = narrow_launches,
    shape = Shape::grid(q8_grid(self.n, self.m, self.cfg[3]), self.cfg[0] * 32),
    load = narrow_load,
    load_key = load_key((
        (self.m, self.n, self.k, self.x_bf16, self.y_bf16),
        (self.epi.0, self.epi.1, self.cfg),
    )),
    pdl,
)]
struct Q8Narrow {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    epi: (u8, u8, f32, f32),
    cfg: [usize; 4],
    form: &'static dyn Stored,
}

fn narrow_source(k: &Q8Narrow) -> Source {
    let [nw, nb, nl, mt] = k.cfg;
    let entry = match mt {
        1 => "tessera_q8_narrow_m1",
        2 => "tessera_q8_narrow_m2",
        4 => "tessera_q8_narrow_m4",
        _ => "tessera_q8_narrow_m8",
    };
    let mut defs = io_defs(
        [("Q8N_WARPS", nw), ("Q8N_BLK", nb), ("Q8N_LOAD", nl)],
        k.x_bf16,
        k.y_bf16,
        false,
    );
    defs.extend(k.k.is_multiple_of(512).then_some(("Q8N_K512", 1)));
    defs.push(("Q8N_EPI", usize::from(k.epi.0)));
    defs.extend((k.epi.1 != 0).then_some(("Q8N_MID_BF16", usize::from(k.epi.1))));
    cuda_source_with(entry, defs)
}

fn narrow_launches(k: &Q8Narrow, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.epi.2),
        Arg::value(&k.epi.3),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(q8_grid(k.n, k.m, k.cfg[3]), k.cfg[0] * 32),
    }]
}

fn q8_load(
    dims: [usize; 3],
    cfg: [usize; 4],
    x_bf16: bool,
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    let ([m, cols, k], [w, _, _, mt]) = (dims, cfg);
    let (gx, gy) = q8_grid(cols, m, mt);
    let x_w = if x_bf16 { 2 } else { 4 };
    let trips = (k as f64 / (w * 512) as f64).max(0.25);
    let r = m.min(mt) as f64;
    let loads = 1.0625 + 0.25 * r;
    let width = (17.0 + (x_w as f64) * r) / loads;
    Some(Load {
        threads: gx * gy * w * 32,
        group: w * 32,
        trips,
        trip: Ops {
            float: 16.0 + 2.0 * (r - 1.0),
            int: 16.0,
            loads,
            width,
            fresh: 1.0,
            held: 32.0 + 2.0 * r,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: q8_smem(w, mt) as f64,
    })
}

fn narrow_load(k: &Q8Narrow, _: usize) -> Option<Load> {
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    q8_load(
        [k.m, k.n, k.k],
        k.cfg,
        k.x_bf16,
        vec![k.form.bytes(k.n * k.k) as f64, (k.m * k.k * x_w) as f64],
        (k.m * k.n * y_w) as f64,
    )
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let (mat, mode, ep_a, ep_b) = gemv_epilogue(tree, at)?;
    if mode == 0 {
        return None;
    }
    let s = match_matmul_with(tree, mat, |f| f.name() == "q8_0", 32)?;
    let tgt = Target {
        rows: s.m as u64,
        chip: &tree.chip,
    };
    let tune = Q8NarrowTune::at(&tree.knobs, tgt);
    if s.m == 0
        || s.m > tune.max_rows()
        || s.n > tune.max_narrow_n().min(i32::MAX as usize)
        || s.k < tune.min_narrow_k()
    {
        return None;
    }
    let cfg = q8_cfg(&tune, s.m, s.k, &tree.chip);
    check_q8_bounds(s.m, s.n, s.k, cfg[3])?;
    let mid = narrow_mid_bf16(tree, at, mat, mode)?;
    let kernel = Q8Narrow {
        m: s.m,
        n: s.n,
        k: s.k,
        x_bf16: s.x_bf16,
        y_bf16,
        epi: (mode as u8, mid, ep_a, ep_b),
        cfg,
        form: s.form,
    };
    Some(vec![Draft::new(kernel, [s.x_t, s.w_t], s.m * s.n)])
}

/// Fused Q8_0 down and BF16 inject HyperConn pre-mix kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject_q8",
    sizes = [self.dims[0], self.dims[1] + self.dims[2], self.dims[3]],
    work = self.dims[0] * (self.dims[1] + self.dims[2]) * self.dims[3],
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, q8_smem(self.cfg[0], self.cfg[3]), self.cfg[0] * 32),
    accepts = match input {
        0 => plain_bf16(form) == Some(self.flag(0)),
        1 => form.name() == "q8_0",
        2 => form.name() == BF16_FORM.name(),
        _ => false,
    },
    emits = hc_di_emits_at(self, 0, form),
    emits_at = hc_di_emits_at,
    source = hc_di_source(self),
    launches = hc_di_launches,
    shape = Shape::grid(q8_grid(self.dims[1] + self.dims[2], self.dims[0], self.cfg[3]), self.cfg[0] * 32),
    load = hc_di_load,
    load_key = load_key((self.dims, self.flags, self.cfg)),
    pdl,
)]
struct HcDownInjectQ8 {
    /// `[m, n_dn, n_inj, k]`.
    dims: [usize; 4],
    /// `[s1_dn, s1_inj, s2_inj]`.
    scales: [f32; 3],
    /// Bits: 0=x_bf16, 1=dn_bf16, 2=inj_bf16, 3=down_main.
    flags: u8,
    cfg: [usize; 4],
    form: &'static dyn Stored,
}

impl HcDownInjectQ8 {
    fn flag(&self, bit: u8) -> bool {
        ((self.flags >> bit) & 1) != 0
    }
}

fn hc_di_emits_at(k: &HcDownInjectQ8, output: usize, form: &dyn Stored) -> bool {
    output < 2
        && plain_bf16(form)
            == Some(if (output == 0) == k.flag(3) {
                k.flag(1)
            } else {
                k.flag(2)
            })
}

fn hc_di_source(k: &HcDownInjectQ8) -> Source {
    let [nw, nb, nl, mt] = k.cfg;
    let entry = match mt {
        1 => "tessera_q8_hc_di_m1",
        2 => "tessera_q8_hc_di_m2",
        4 => "tessera_q8_hc_di_m4",
        _ => "tessera_q8_hc_di_m8",
    };
    let mut defs = io_defs(
        [("Q8N_WARPS", nw), ("Q8N_BLK", nb), ("Q8N_LOAD", nl)],
        k.flag(0),
        false,
        false,
    );
    defs.extend(k.dims[3].is_multiple_of(512).then_some(("Q8N_K512", 1)));
    defs.extend(k.flag(1).then_some(("DN_BF16", 1)));
    defs.extend(k.flag(2).then_some(("INJ_BF16", 1)));
    cuda_source_with(entry, defs)
}

fn hc_di_launches(k: &HcDownInjectQ8, step: &Step) -> Vec<Launch> {
    let [m, n_dn, n_inj, depth] = k.dims;
    let down_main = k.flag(3);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(usize::from(!down_main)),
        step.out_at(usize::from(down_main)),
        Arg::count(m),
        Arg::count(n_dn),
        Arg::count(n_inj),
        Arg::count(depth),
        Arg::value(&k.scales[0]),
        Arg::value(&k.scales[1]),
        Arg::value(&k.scales[2]),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(q8_grid(n_dn + n_inj, m, k.cfg[3]), k.cfg[0] * 32),
    }]
}

fn hc_di_load(k: &HcDownInjectQ8, _: usize) -> Option<Load> {
    let [m, n_dn, n_inj, depth] = k.dims;
    let bytes = |b| if b { 2usize } else { 4 };
    let (x_w, dn_w, inj_w) = (bytes(k.flag(0)), bytes(k.flag(1)), bytes(k.flag(2)));
    q8_load(
        [m, n_dn + n_inj, depth],
        k.cfg,
        k.flag(0),
        vec![
            (m * depth * x_w) as f64,
            k.form.bytes(n_dn * depth) as f64,
            (2 * n_inj * depth) as f64,
        ],
        (m * (n_dn * dn_w + n_inj * inj_w)) as f64,
    )
}

tessera_composites::want! {
    /// Q8_0 down rows and BF16 inject gates.
    const DOWN_INJECT = "cuda_hc_down_inject_q8" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

fn propose_hc_di(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_hc_di(tree, at, &DOWN_INJECT, |f| f.name() == "q8_0")?;
    let tune = Q8NarrowTune::at(
        &tree.knobs,
        Target {
            rows: s.m as u64,
            chip: &tree.chip,
        },
    );
    let within = s.m <= tune.max_rows()
        && s.n_dn <= tune.max_narrow_n().min(i32::MAX as usize)
        && s.k >= tune.min_narrow_k();
    if !within {
        return None;
    }
    let cfg = q8_cfg(&tune, s.m, s.k, &tree.chip);
    check_q8_bounds(s.m, s.n_dn + s.n_inj, s.k, cfg[3])?;
    let flags = tessera_device::bf16_mask(&[s.x_bf16, s.dn_bf16, s.inj_bf16, s.down_main]);
    let kernel = HcDownInjectQ8 {
        dims: [s.m, s.n_dn, s.n_inj, s.k],
        scales: [s.s1_dn, s.s1_inj, s.s2_inj],
        flags,
        cfg,
        form: s.form,
    };
    Some(vec![s.draft(kernel)])
}

cuda_rule!("cuda_q8_narrow", propose_narrow);
cuda_rule!("cuda_hc_down_inject_q8", propose_hc_di);
