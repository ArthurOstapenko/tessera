//! Blackwell single-pass fused MXFP8 verify matmul for M = 5..16.

use crate::kit::plan_target;
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2, has_other,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{MmDims, match_cuda_site};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub const SRC: &str = include_str!("verify.cu");
const BN: usize = 16;
const THREADS: usize = 128;
pub const MIN_M: usize = 5;
pub const MAX_M: usize = 16;
pub const MAX_N: usize = (u32::MAX as usize) - BN;
pub const MAX_K: usize = (u32::MAX as usize) - 512;

tessera_device::device_module!(
    verify_source,
    verify_source_with = Cuda("mxfp8_verify.kernel", SRC, &[])
);

tessera_registry::knob_table! {
    kernel "cuda_mxfp8_verify" as VerifyTune;
    evict, knob 0..=1, unset;
    splits, knob 1..=16, unset;
    min_groups = 128, knob 1..=2048;
    target_groups = 192, knob 1..=2048;
    m8_min_blocks, knob 1..=6, unset;
    m16_min_blocks, knob 1..=5, unset;
    sk_m8_min_blocks, knob 1..=6, unset;
    sk_m16_min_blocks, knob 1..=5, unset;
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

fn smem_bytes(k: usize, split: bool) -> usize {
    let base = if k.is_multiple_of(512) {
        2 * 16 * 140 * 4
    } else {
        2 * 16 * 140 * 4 + 32
    };
    base + if split { 16 } else { 0 }
}

fn pick_ks(n: usize, k: usize, tune: &VerifyTune<'_>) -> usize {
    let nchunks = (k / 32).div_ceil(16);
    if nchunks <= 1 {
        return 1;
    }
    if let Some(s) = tune.splits() {
        return s.min(nchunks).max(1);
    }
    let nb = n.div_ceil(BN);
    if nb == 0 || nb >= tune.min_groups() || nchunks < 4 {
        return 1;
    }
    tune.target_groups()
        .div_ceil(nb)
        .min(16)
        .min(nchunks / 2)
        .max(1)
}

/// Validates dimensions and 32-bit index bounds for `cuda_mxfp8_verify`.
pub fn check_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    let ok = (MIN_M..=MAX_M).contains(&m)
        && (1..=MAX_N).contains(&n)
        && (32..=MAX_K).contains(&k)
        && k.is_multiple_of(32);
    if !ok {
        return None;
    }
    let nblk = k / 32;
    let nchunks = nblk.div_ceil(16);
    if ks == 0 || ks > nchunks {
        return None;
    }
    let nb = n.div_ceil(BN);
    m.checked_mul(n)?.checked_mul(k)?;
    n.checked_mul(nblk.checked_mul(33)?)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    i32::try_from(nb.checked_mul(ks)?).ok()?;
    if ks > 1 {
        u32::try_from(ks.checked_mul(nchunks)?).ok()?;
        ks.checked_mul(m)?
            .checked_mul(nb)?
            .checked_mul(BN)?
            .checked_mul(4)?;
    }
    for v in [m, n, k, ks] {
        u32::try_from(v).ok()?;
    }
    Some(())
}

/// Single-pass Blackwell MXFP8 verify matmul for `M = 5..16`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_verify",
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = ver_accepts,
    emits = x_accepts(self.bf16[1], form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, smem_bytes(self.dims[2], self.ks > 1), THREADS)
    },
    order = Order::PerConfig,
    source = ver_source(self),
    launches = ver_launches,
    shape = Shape::grid((self.dims[1].div_ceil(BN) * self.ks, 1), THREADS),
    load = ver_load,
    load_key = load_key((
        (self.dims, self.ks, self.mode, self.bf16),
        (self.mid_bf16, self.form.name(), self.evict, self.min_blocks),
    )),
    unproven,
)]
struct CudaMxfp8Verify {
    dims: [usize; 3],
    ks: usize,
    mode: u32,
    bf16: [bool; 3],
    mid_bf16: bool,
    form: &'static dyn Stored,
    evict: Option<u32>,
    min_blocks: Option<u32>,
}

fn ver_entry(m: usize, ks: usize) -> &'static str {
    match (m <= 8, ks > 1) {
        (true, false) => "cuda_mxfp8_verify_m8",
        (false, false) => "cuda_mxfp8_verify_m16",
        (true, true) => "cuda_mxfp8_verify_m8_sk",
        (false, true) => "cuda_mxfp8_verify_m16_sk",
    }
}

fn ver_source(k: &CudaMxfp8Verify) -> Source {
    let mut defs = Vec::new();
    for (on, name) in [
        (k.mode == 0, "MV_PLAIN"),
        (k.mid_bf16, "MV_MID_BF16"),
        (k.dims[2].is_multiple_of(512), "MV_K512"),
    ] {
        defs.extend(on.then_some((name, 1)));
    }
    defs.extend(k.evict.map(|v| ("MV_EVICT", v as usize)));
    if let Some(blk) = k.min_blocks {
        let name = match (k.dims[0] <= 8, k.ks > 1) {
            (true, false) => "MV_M8_BLK",
            (false, false) => "MV_M16_BLK",
            (true, true) => "MV_SK_M8_BLK",
            (false, true) => "MV_SK_M16_BLK",
        };
        defs.push((name, blk as usize));
    }
    let io = io_defs(defs, k.bf16[0], k.bf16[1], k.bf16[2]);
    verify_source_with(ver_entry(k.dims[0], k.ks), io)
}

fn ver_accepts(k: &CudaMxfp8Verify, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.bf16[2], form);
    }
    weight_x_accepts(input, k.bf16[0], k.form, form)
}

fn ver_launches(k: &CudaMxfp8Verify, step: &Step) -> Vec<Launch> {
    let o = step.read(if has_other(k.mode) { 2 } else { 0 });
    let mut args = vec![
        step.read(0),
        step.read(1),
        o,
        step.out(),
        Arg::count(k.dims[0]),
        Arg::count(k.dims[1]),
        Arg::count(k.dims[2]),
        Arg::value(&k.mode),
    ];
    if k.ks > 1 {
        args.extend([Arg::count(k.ks), step.out_at(1), step.out_at(2)]);
    }
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn ver_load(k: &CudaMxfp8Verify, _: usize) -> Option<Load> {
    let (m, n, kk) = (k.dims[0], k.dims[1], k.dims[2]);
    let (x_bf16, y_bf16, o_bf16) = (k.bf16[0], k.bf16[1], k.bf16[2]);
    let nb = n.div_ceil(BN);
    let groups = nb * k.ks;
    let (x_e, y_e) = (if x_bf16 { 2 } else { 4 }, if y_bf16 { 2 } else { 4 });
    let mut reads = vec![k.form.bytes(n * kk) as f64, (x_e * m * kk) as f64];
    push_epi_reads(&mut reads, k.mode, o_bf16, m, n);
    let mut written = (y_e * m * n) as f64;
    if k.ks > 1 {
        let sk_bytes = (4 * k.ks * m * nb * BN) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    let (m_pad, k512) = (if m <= 8 { 8 } else { 16 }, kk.is_multiple_of(512));
    let trips = (kk as f64 / (512.0 * k.ks as f64)).max(1.0);
    let nt = if m <= 8 { 1.0 } else { 2.0 };
    let x_loads = 8.0 * nt * (m as f64 / m_pad as f64);
    let w_loads = if k512 { 4.125 } else { 4.25 };
    let (sk_st, sk_fl, sk_sp) = if k.ks > 1 {
        let pe = (m * BN) as f64 / (THREADS as f64 * trips);
        (pe, pe * k.ks as f64, 1.0 / (THREADS as f64 * trips))
    } else {
        (0.0, 0.0, 0.0)
    };
    let trip = Ops {
        float: 8.0 * nt + sk_fl,
        int: 8.0 + if k512 { 4.0 } else { 8.0 },
        special: sk_sp,
        loads: w_loads + x_loads + sk_fl * 0.25,
        stores: sk_st,
        width: (w_loads * 16.0 + x_loads * (4 * x_e) as f64) / (w_loads + x_loads),
        fresh: 1.0,
        shared: if k512 { 4.0 } else { 6.0 },
        held: if m <= 8 {
            if k.ks > 1 { 96.0 } else { 77.0 }
        } else {
            113.0
        },
        fp8_flops: (2 * BN * m_pad * 512 / THREADS) as f64,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        trip,
        reads,
        written,
        flight: 512.0,
        group_bytes: smem_bytes(kk, k.ks > 1) as f64,
    })
}

fn has_blocking_knobs(tree: &Tree, m: usize, n: usize, k: usize) -> bool {
    if !n.is_multiple_of(16) || !k.is_multiple_of(256) {
        return false;
    }
    const MM: &[&str] = &[
        "wide_rows",
        "tall_rows",
        "w8a16_rows",
        "target_groups",
        "tall_min_groups",
        "tall_target_groups",
        "min_blocks",
        "wide_min_blocks",
        "tall_min_blocks",
    ];
    const SK: &[&str] = &[
        "splits",
        "min_blocks",
        "wide_min_blocks",
        "tall_min_blocks",
        "reduce_min_blocks",
    ];
    let t = plan_target(tree, m);
    MM.iter()
        .any(|n| tree.knobs.at("fast_mm_mxfp8", n, &t).is_some())
        || SK
            .iter()
            .any(|n| tree.knobs.at("fast_mm_mxfp8_sk", n, &t).is_some())
}

struct VerifySite {
    x_t: T,
    w_t: T,
    form: &'static dyn Stored,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
}

impl MmDims for VerifySite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn pick_site(tree: &Tree, mat: T) -> Option<VerifySite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    if w_node.form.name() != "mxfp8" {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !k.is_multiple_of(32) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    if !(MIN_M..=MAX_M).contains(&m)
        || tree.elements(mat) != m.checked_mul(n)?
        || has_blocking_knobs(tree, m, n, k)
    {
        return None;
    }
    Some(VerifySite {
        x_t,
        w_t,
        form: w_node.form,
        m,
        n,
        k,
        x_bf16,
    })
}

fn mid_bf16(tree: &Tree, at: T, skip: [Option<T>; 3]) -> Option<bool> {
    let mut mid = false;
    let mut stack: Vec<T> = tree
        .node(at)
        .args
        .iter()
        .copied()
        .filter(|a| !skip.contains(&Some(*a)))
        .collect();
    while let Some(u) = stack.pop() {
        let n = tree.node(u);
        match (n.term == Term::Op(Op::Matmul), n.form.name()) {
            (true, "f32") => {}
            (true, "bf16") => mid = true,
            (false, "f32") => {
                stack.extend(n.args.iter().copied().filter(|a| !skip.contains(&Some(*a))))
            }
            _ => return None,
        }
    }
    Some(mid)
}

fn propose_verify(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_site)?;
    let code = epilogue::code(epi.mode);
    let bad = matches!(
        code,
        EPI_BIAS_ADD | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
    );
    if epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || bad {
        return None;
    }
    let mb = epi.mode != 0 && mid_bf16(tree, at, [Some(site.x_t), Some(site.w_t), epi.other])?;
    let tune = VerifyTune::at(&tree.knobs, plan_target(tree, site.m));
    let ks = pick_ks(site.n, site.k, &tune);
    check_bounds(site.m, site.n, site.k, ks)?;
    let w_bytes = site.form.bytes(site.n * site.k);
    let min_blocks = match (site.m <= 8, ks > 1) {
        (true, false) => tune.m8_min_blocks(),
        (false, false) => tune
            .m16_min_blocks()
            .or_else(|| (!site.k.is_multiple_of(512) || w_bytes <= 20 * 1024 * 1024).then_some(5)),
        (true, true) => tune.sk_m8_min_blocks(),
        (false, true) => tune.sk_m16_min_blocks(),
    }
    .map(|v| v as u32);
    let kernel = CudaMxfp8Verify {
        dims: [site.m, site.n, site.k],
        ks,
        mode: epi.mode,
        bf16: [site.x_bf16, epi.y_bf16, epi.o_bf16],
        mid_bf16: mb,
        form: site.form,
        evict: tune.evict().map(|v| v as u32),
        min_blocks,
    };
    let reads = [site.x_t, site.w_t].into_iter().chain(epi.other);
    let mut draft = Draft::new(kernel, reads, site.m * site.n);
    if ks > 1 {
        let nb = site.n.div_ceil(BN);
        draft = draft.scratch(ks * site.m * nb * BN).counters(nb);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_mxfp8_verify", propose_verify);
