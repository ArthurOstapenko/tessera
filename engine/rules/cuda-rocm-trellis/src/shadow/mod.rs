//! Opt-in Blackwell boot-time NVFP4 shadow prefill rule for dense trellis.

use crate::{Backend, cuda_rule, dense_pick_cuda_pre, needs, plan_target, sm_arch};
use std::fmt;
use tessera_graph::{Op, Order};
use tessera_linear::io::x_accepts;
use tessera_linear::{Dense, Epi, match_trellis_site};
use tessera_lower::form::{Load as Stored, PrefillShadow};
use tessera_lower::{
    Arg, Compute, Draft, Fp4ShadowArg, GUESS, Kernel, Launch, Load, Needs, Read, ShadowFormat,
    Shape, SignSide, Source, Step, T, Term, Tree, load_key,
};

tessera_lower::knob_table! {
    kernel "trellis_nvfp4_shadow" as ShadowDenseTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 65..=65536;
    a4 = 2, knob 0..=2;
}

/// Compact `Debug` wrapper for `nvfp4.cu` source text.
#[derive(Clone, Copy)]
struct Nv4Text(&'static str);

impl fmt::Debug for Nv4Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("nvfp4.cu")
    }
}

fn nvfp4_text() -> Option<Nv4Text> {
    let m = tessera_lower::module::MODULES
        .iter()
        .find(|m| m.krate == "cuda-matmul" && m.file == "nvfp4.cu")?;
    Some(Nv4Text(tessera_device::module_text(m)))
}

fn nv4_source(text: Nv4Text, entry: &'static str, mode: usize, a4: usize) -> Source {
    tessera_device::cuda_source_with(
        text.0,
        entry,
        [("NV4_MULTI", 0), ("NV4_A4", a4), ("NV4_MODE", mode)],
    )
}

fn scale_ok(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "f16" | "b128_f16")
}

/// Finds `Op::Matmul` for `weight` under `at`, skipping `skip`.
fn find_weight_matmul(tree: &Tree, at: T, weight: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return (node.args.get(1) == Some(&weight)).then_some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_weight_matmul(tree, arg, weight, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

fn shadow_words(m: usize, k: usize, a4: bool) -> Option<usize> {
    let w = if a4 {
        let ns = k.div_ceil(128);
        let m_blk = m.div_ceil(256).checked_mul(2)?;
        m_blk
            .checked_mul(ns)?
            .checked_mul(2304)?
            .checked_add(m_blk.checked_mul(128)?)?
    } else {
        let nc = k / 64;
        let m_blk = m.div_ceil(128);
        m_blk.checked_mul(nc)?.checked_mul(4096)?
    };
    w.checked_mul(4)?;
    Some(w)
}

fn pack_grid_x(m: usize, k: usize, a4: bool) -> Option<usize> {
    if a4 {
        m.div_ceil(256).checked_mul(256)
    } else {
        let nc = k / 64;
        let m_pad = m.div_ceil(128).checked_mul(128)?;
        Some(m_pad.checked_mul(nc)?.checked_mul(8)?.div_ceil(256))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_nvfp4_shadow_pack",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.08,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, if self.a4 { 32_800 } else { 0 }, 256),
    accepts = x_accepts(self.x_bf16, form),
    emits = x_accepts(false, form),
    source = nv4_source(self.text, if self.a4 { "tessera_nvfp4_pack_dyn" } else { "tessera_nvfp4_pack_bf16" }, if self.a4 { 4 } else { 5 }, if self.a4 { 2 } else { 0 }),
    launches = pack_launches,
    load = Some(pack_load(self)),
    load_key = load_key((self.m, self.k, self.words, self.x_bf16, self.a4)),
    shared,
)]
struct Nv4ShadowPack {
    m: usize,
    k: usize,
    words: usize,
    x_bf16: bool,
    a4: bool,
    text: Nv4Text,
}

fn pack_launches(k: &Nv4ShadowPack, step: &Step) -> Vec<Launch> {
    let gx = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    vec![Launch::plain(
        step,
        &[k.m, k.k, usize::from(k.x_bf16)],
        Shape::grid((gx, 1), 256),
    )]
}

fn pack_load(k: &Nv4ShadowPack) -> Load {
    let ex = if k.x_bf16 { 2 } else { 4 };
    let ctas = pack_grid_x(k.m, k.k, k.a4).unwrap_or(1);
    Load {
        group: 256,
        threads: ctas * 256,
        group_bytes: if k.a4 { 32_800.0 } else { 0.0 },
        trips: 1.0,
        reads: vec![(k.m * k.k * ex) as f64],
        written: (k.words * 4) as f64,
        flight: 512.0,
        ..Load::default()
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_nvfp4_shadow_mm",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = mm_needs(self),
    accepts = mm_accepts,
    emits = x_accepts(self.y_bf16, form),
    source = nv4_source(self.text, if self.a4 { "tessera_nvfp4_a4" } else { "tessera_nvfp4_mma" }, if self.a4 { 3 } else { 5 }, if self.a4 { 2 } else { 0 }),
    launches = mm_launches,
    load = Some(mm_load(self)),
    load_key = load_key((self.m, self.n, self.k, self.x_bf16, self.y_bf16, self.a4, self.turned, self.form.name())),
)]
struct Nv4ShadowMm {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    a4: bool,
    turned: bool,
    form: &'static dyn Stored,
    text: Nv4Text,
}

fn mm_accepts(k: &Nv4ShadowMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        2 | 3 if k.turned => scale_ok(form),
        _ => false,
    }
}

fn mm_needs(k: &Nv4ShadowMm) -> Needs {
    if k.a4 {
        Needs {
            bf16_tile: true,
            mxfp8_tile: true,
            dynamic_shared: 84_096,
            ..needs(Backend::Cuda, 0, 256)
        }
    } else {
        Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, 45_072, 256)
        }
    }
}

fn mm_launches(k: &Nv4ShadowMm, step: &Step) -> Vec<Launch> {
    let shadow = Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
        format: ShadowFormat::Nvfp4,
        weight: step.reads[1],
        su: k.turned.then(|| step.reads[2]),
        sv: k.turned.then(|| step.reads[3]),
        signs: None,
        su_first: 0,
        sv_first: 0,
        sign_side: SignSide::None,
    }));
    let flags = u32::from(k.x_bf16) | (u32::from(k.y_bf16) << 1);
    let mut args = vec![
        step.read(0),
        shadow,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(flags as usize),
    ];
    if k.a4 {
        args.push(Arg::value(&0.0f32));
    }
    let grid = if k.a4 {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(256)), 256)
    } else {
        Shape::grid((k.n.div_ceil(128), k.m.div_ceil(128)), 256)
    };
    vec![Launch { args, shape: grid }]
}

fn mm_load(k: &Nv4ShadowMm) -> Load {
    let (gx, gy, k_step, smem) = if k.a4 {
        (k.n.div_ceil(128), k.m.div_ceil(256), 128, 84_096.0)
    } else {
        (k.n.div_ceil(128), k.m.div_ceil(128), 64, 45_072.0)
    };
    let w_bytes = 4 + k.n * (k.k / 16) * 9;
    let x_bytes = if k.a4 {
        k.m * (k.k / 16) * 9
    } else {
        k.m * k.k * 2
    };
    let y_bpe = if k.y_bf16 { 2 } else { 4 };
    Load {
        group: 256,
        threads: gx * gy * 256,
        group_bytes: smem,
        trips: k.k.div_ceil(k_step) as f64,
        reads: vec![w_bytes as f64, x_bytes as f64],
        written: (y_bpe * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    }
}

/// Checks whether `d` can run on NVFP4 shadows.
fn eligible_dense(
    tree: &Tree,
    at: T,
    d: &Dense,
    skip: Option<T>,
) -> Option<(Nv4Text, bool, usize)> {
    if tree.prefill_shadow != PrefillShadow::All
        || !sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || d.pre_rotated
        || !d.k.is_multiple_of(128)
        || !d.n.is_multiple_of(128)
        || d.m > u32::MAX as usize
        || d.n > u32::MAX as usize
        || d.k > u32::MAX as usize
    {
        return None;
    }
    let mm = find_weight_matmul(tree, at, d.w, skip, 12)?;
    if tree.compute_at(mm) != Compute::Bf16 {
        return None;
    }
    let tune = ShadowDenseTune::at(&tree.knobs, plan_target(tree, d.m));
    if tune.enabled() == 0 || d.m < tune.min_rows() {
        return None;
    }
    let a4 = tune.a4() != 0;
    let gy = d.m.div_ceil(if a4 { 256 } else { 128 });
    let pack_gx = pack_grid_x(d.m, d.k, a4)?;
    if gy > 65_535 || pack_gx > i32::MAX as usize || d.n.div_ceil(128) > i32::MAX as usize {
        return None;
    }
    let words = shadow_words(d.m, d.k, a4)?;
    Some((nvfp4_text()?, a4, words))
}

fn shadow_barred(tree: &Tree) -> bool {
    tree.bars("trellis_nvfp4_shadow")
        || tree.bars("trellis_nvfp4_shadow_pack")
        || tree.bars("trellis_nvfp4_shadow_mm")
}

/// Yields dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub(crate) fn yields(tree: &Tree, at: T, d: &Dense, epi: Epi, rule: &str) -> bool {
    if tree.favors(rule) || shadow_barred(tree) {
        return false;
    }
    eligible_dense(tree, at, d, epi.other).is_some()
}

/// Yields plain dense trellis rules when `trellis_nvfp4_shadow` covers `d`.
pub fn nvfp4_shadow_yields(tree: &Tree, at: T, d: &Dense, rule: &str) -> bool {
    yields(tree, at, d, Epi::default(), rule)
}

/// Lowers dense trellis prefill onto boot-time `nvfp4` shadows.
fn eval_shadow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if shadow_barred(tree) {
        return None;
    }
    let (d, epi) = match_trellis_site(tree, at, dense_pick_cuda_pre)?;
    if epi.mode != 0 {
        return None;
    }
    let (text, a4, words) = eligible_dense(tree, at, &d, None)?;
    let pack = Nv4ShadowPack {
        m: d.m,
        k: d.k,
        words,
        x_bf16: d.x_bf16,
        a4,
        text,
    };
    let mut reads = vec![Read::Draft(0), Read::Node(d.w)];
    if let Some([su, sv]) = d.turn {
        reads.extend([Read::Node(su), Read::Node(sv)]);
    }
    let mm_k = Nv4ShadowMm {
        m: d.m,
        n: d.n,
        k: d.k,
        x_bf16: d.x_bf16,
        y_bf16: d.y_bf16,
        a4,
        turned: d.turned(),
        form: d.form,
        text,
    };
    Some(vec![
        Draft::new(pack, [Read::Node(d.x)], words),
        Draft::new(mm_k, reads, d.m * d.n),
    ])
}

cuda_rule!("trellis_nvfp4_shadow", eval_shadow);
