//! Blackwell fused M=5..16 MXFP8 SwiGLU verify matmul kernel.

use super::{
    BN, MAX_M, MIN_M, THREADS, VerifyTune, balanced_warps, check_bounds, has_blocking_knobs,
    is_mx8_form, one_chunk, pick_fma_warps, pick_ks, pick_pre_x, plain_bf16, smem_bytes,
    smem_bytes_double,
};
use crate::kit::plan_target;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub const SRC: &str = include_str!("swiglu.cu");
const VERIFY_INC: &[(&str, &str)] = &[
    ("verify.cu", super::SRC),
    ("fma.cuh", super::FMA_SRC),
    ("bn32.cuh", super::BN32_SRC),
];

tessera_device::device_module!(
    swiglu_source,
    swiglu_source_with = Cuda("mxfp8_verify_swiglu.kernel", SRC, VERIFY_INC)
);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SgMode {
    Split,
    FusedSk,
    Fused,
    Fma(usize),
}

/// Fused Blackwell MXFP8 SwiGLU verify matmul for `M = 5..16`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_verify_swiglu",
    sizes = self.dims,
    work = 2 * self.dims[0] * self.dims[1] * self.dims[2],
    accepts = match input {
        0 => x_accepts(self.x_bf16, form),
        1 | 2 => form.name() == self.form.name(),
        _ => false,
    },
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, sg_smem_bytes(self), sg_threads(self))
    },
    order = Order::PerConfig,
    source = sg_src(self),
    launches = sg_launches,
    shape = Shape::grid((sg_groups(self), 1), sg_threads(self)),
    load = sg_load,
    load_key = load_key((
        (self.dims, self.ks, self.x_bf16, self.y_bf16, self.sg_mode),
        (
            self.mid_bf16,
            self.clamp_lim > 0.0,
            self.form.name(),
            self.evict,
            self.min_blocks,
            self.early,
            self.pre_x,
        ),
    )),
    pdl,
    unproven,
)]
struct CudaMxfp8VerifySwiglu {
    dims: [usize; 3],
    ks: usize,
    sg_mode: SgMode,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: u8,
    clamp_lim: f32,
    form: &'static dyn Stored,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    early: bool,
    pre_x: bool,
}

fn sg_threads(k: &CudaMxfp8VerifySwiglu) -> usize {
    match k.sg_mode {
        SgMode::Fma(w) => w * 32,
        SgMode::Split | SgMode::FusedSk | SgMode::Fused => THREADS,
    }
}

fn sg_groups(k: &CudaMxfp8VerifySwiglu) -> usize {
    let nb = k.dims[1].div_ceil(BN);
    match k.sg_mode {
        SgMode::Fma(_) => k.dims[1],
        SgMode::Fused => nb,
        SgMode::FusedSk => nb * k.ks,
        SgMode::Split => 2 * nb * k.ks,
    }
}

fn sg_smem_bytes(k: &CudaMxfp8VerifySwiglu) -> usize {
    let planar = k.form.name() == "mxfp8p";
    match k.sg_mode {
        SgMode::Fma(w) => {
            let stage = if planar { 0 } else { w * 2 * 136 };
            (stage + 2 * k.dims[0] * w) * 4
        }
        SgMode::Fused => smem_bytes_double(k.dims[2], planar) + 16,
        SgMode::FusedSk => {
            let red = if k.dims[0] <= 8 && k.pre_x && one_chunk(k.dims[2], k.ks) {
                2 * 4 * 8 * 17 * 4
            } else {
                0
            };
            smem_bytes_double(k.dims[2], planar) + red + 16
        }
        SgMode::Split => {
            smem_bytes(k.dims[0], k.dims[2], k.ks, planar) + if k.ks == 1 { 16 } else { 0 }
        }
    }
}

fn sg_entry(m: usize, planar: bool, sg_mode: SgMode) -> &'static str {
    match (sg_mode, m <= 8, planar) {
        (SgMode::Fma(_), _, false) | (SgMode::Fused, true, false) => {
            "cuda_mxfp8_verify_swiglu_m8_fused"
        }
        (SgMode::Fused, false, false) => "cuda_mxfp8_verify_swiglu_m16_fused",
        (SgMode::Fma(_), _, true) | (SgMode::Fused, true, true) => {
            "cuda_mxfp8p_verify_swiglu_m8_fused"
        }
        (SgMode::Fused, false, true) => "cuda_mxfp8p_verify_swiglu_m16_fused",
        (SgMode::Split | SgMode::FusedSk, true, false) => "cuda_mxfp8_verify_swiglu_m8",
        (SgMode::Split | SgMode::FusedSk, false, false) => "cuda_mxfp8_verify_swiglu_m16",
        (SgMode::Split | SgMode::FusedSk, true, true) => "cuda_mxfp8p_verify_swiglu_m8",
        (SgMode::Split | SgMode::FusedSk, false, true) => "cuda_mxfp8p_verify_swiglu_m16",
    }
}

fn sg_src(k: &CudaMxfp8VerifySwiglu) -> Source {
    let planar = k.form.name() == "mxfp8p";
    let sk = matches!(k.sg_mode, SgMode::Split | SgMode::FusedSk);
    let mut defs = Vec::new();
    for (on, name) in [
        (true, "MV_NO_ENTRIES"),
        (true, "MV_PLAIN"),
        (k.dims[2].is_multiple_of(512), "MV_K512"),
        (sk && one_chunk(k.dims[2], k.ks), "MV_ONE_CHUNK"),
        (sk && k.pre_x && one_chunk(k.dims[2], k.ks), "MV_PRE_X"),
        (k.sg_mode == SgMode::Fused, "MV_SG_FUSED"),
        (k.sg_mode == SgMode::FusedSk, "MV_SG_FUSED_SK"),
        (k.early, "MV_EARLY"),
        (planar, "MV_PLANAR"),
    ] {
        defs.extend(on.then_some((name, 1)));
    }
    if let SgMode::Fma(w) = k.sg_mode {
        defs.push(("MV_FMA_M", k.dims[0]));
        defs.push(("MV_FMA_WARPS", w));
    }
    if k.mid_bf16 != 0 {
        defs.push(("MV_SG_MID_BF16", usize::from(k.mid_bf16)));
    }
    defs.extend(k.evict.map(|v| ("MV_EVICT", v as usize)));
    if let Some(blk) = k.min_blocks {
        let name = match (k.sg_mode, k.dims[0] <= 8) {
            (SgMode::Fused, true) => "MV_M8_BLK",
            (SgMode::Fused, false) => "MV_M16_BLK",
            (SgMode::Split | SgMode::FusedSk, true) => "MV_SK_M8_BLK",
            (SgMode::Split | SgMode::FusedSk, false) => "MV_SK_M16_BLK",
            (SgMode::Fma(_), _) => "MV_SG_FMA_BLK",
        };
        defs.push((name, blk as usize));
    }
    let io = io_defs(defs, k.x_bf16, k.y_bf16, false);
    swiglu_source_with(sg_entry(k.dims[0], planar, k.sg_mode), io)
}

fn sg_launches(k: &CudaMxfp8VerifySwiglu, step: &Step) -> Vec<Launch> {
    let [m, n, kk] = k.dims;
    let args = if matches!(k.sg_mode, SgMode::Split | SgMode::FusedSk) {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(kk),
            Arg::count(k.ks),
            step.out_at(1),
            step.out_at(2),
            Arg::value(&k.clamp_lim),
        ]
    } else {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(m),
            Arg::count(n),
            Arg::count(kk),
            Arg::value(&k.clamp_lim),
        ]
    };
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn sg_load(k: &CudaMxfp8VerifySwiglu, _: usize) -> Option<Load> {
    let (m, n, kk) = (k.dims[0], k.dims[1], k.dims[2]);
    let nb = n.div_ceil(BN);
    let (x_e, y_e) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let w_bytes = k.form.bytes(n * kk) as f64;
    if let SgMode::Fma(w) = k.sg_mode {
        let planar = k.form.name() == "mxfp8p";
        let threads = w * 32;
        let trips = (kk as f64 / (512.0 * w as f64)).max(0.25);
        let vl = 2.0625 + 0.03125 * m as f64;
        return Some(Load {
            threads: n * threads,
            group: threads,
            trips,
            trip: Ops {
                float: (40 * m) as f64,
                int: 24.0,
                loads: vl,
                width: 16.0,
                fresh: 1.0,
                shared: if planar { 0.0 } else { 2.0 },
                held: if m <= 6 { 64.0 } else { 78.0 },
                e4m3: 32.0,
                ..Ops::default()
            },
            reads: vec![w_bytes, w_bytes, (x_e * m * kk) as f64],
            written: (y_e * m * n) as f64,
            flight: 256.0,
            group_bytes: sg_smem_bytes(k) as f64,
        });
    }
    let fused = k.sg_mode == SgMode::Fused;
    let fused_gu = matches!(k.sg_mode, SgMode::Fused | SgMode::FusedSk);
    let groups = sg_groups(k);
    let sk_bytes = if fused {
        0.0
    } else {
        (4 * 2 * k.ks * m * nb * BN) as f64
    };
    let mut reads = vec![w_bytes, w_bytes, (x_e * m * kk) as f64];
    if !fused {
        reads.push(sk_bytes);
    }
    let written = (y_e * m * n) as f64 + sk_bytes;
    let (m_pad, k512) = (if m <= 8 { 8 } else { 16 }, kk.is_multiple_of(512));
    let planar = k.form.name() == "mxfp8p";
    let fast = k512 || planar;
    let trips = (kk as f64 / (512.0 * k.ks as f64)).max(1.0);
    let nt = if m <= 8 { 1.0 } else { 2.0 };
    let x_loads = 8.0 * nt * (m as f64 / m_pad as f64);
    let w_loads = (if fused_gu { 2.0 } else { 1.0 }) * if fast { 4.125 } else { 4.25 };
    let (pe, sp) = if fused {
        (0.0, 0.0)
    } else {
        (
            ((if fused_gu { 2 } else { 1 }) * m * BN) as f64 / (THREADS as f64 * trips),
            1.0 / (THREADS as f64 * trips),
        )
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        trip: Ops {
            float: 8.0 * nt + pe,
            int: 8.0 + if fast { 4.0 } else { 8.0 },
            special: sp,
            loads: w_loads + x_loads,
            stores: pe,
            width: (w_loads * 16.0 + x_loads * (4 * x_e) as f64) / (w_loads + x_loads),
            fresh: 1.0,
            shared: if fused_gu {
                8.0
            } else if fast {
                4.0
            } else {
                6.0
            },
            held: if m <= 8 { 96.0 } else { 113.0 },
            fp8_flops: ((if fused_gu { 4 } else { 2 }) * BN * m_pad * 512 / THREADS) as f64,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: sg_smem_bytes(k) as f64,
    })
}

fn check_sg_bounds(m: usize, n: usize, k: usize, ks: usize) -> Option<()> {
    check_bounds(m, n, k, ks)?;
    let nb = n.div_ceil(BN);
    let ks2 = ks.checked_mul(2)?;
    i32::try_from(nb.checked_mul(ks2)?).ok()?;
    ks2.checked_mul(m)?
        .checked_mul(nb)?
        .checked_mul(BN)?
        .checked_mul(4)?;
    Some(())
}

struct SwigluSite {
    x_t: T,
    w_gate: T,
    w_up: T,
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    mid_bf16: u8,
    clamp_lim: f32,
    form: &'static dyn Stored,
}

fn peel_up_clamp(tree: &Tree, at: T, lim: f32) -> Option<(T, bool)> {
    let eps = 1e-6;
    let n1 = tree.node(at);
    let b1 = plain_bf16(n1.form)?;
    let mid = match n1.term {
        Term::Stage(Stage::Max(lo)) if (lo + lim).abs() <= eps => *n1.args.first()?,
        Term::Stage(Stage::Min(hi)) if (hi - lim).abs() <= eps => *n1.args.first()?,
        _ => return None,
    };
    if tree.root(mid) {
        return None;
    }
    let n2 = tree.node(mid);
    let b2 = plain_bf16(n2.form)?;
    let ok = match (&n1.term, &n2.term) {
        (Term::Stage(Stage::Max(_)), Term::Stage(Stage::Min(hi))) => (hi - lim).abs() <= eps,
        (Term::Stage(Stage::Min(_)), Term::Stage(Stage::Max(lo))) => (lo + lim).abs() <= eps,
        _ => false,
    };
    ok.then(|| Some((*n2.args.first()?, b1 || b2))).flatten()
}

fn match_swiglu(tree: &Tree, at: T) -> Option<SwigluSite> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (silu_t, up_out) in [(a, b), (b, a)] {
        if tree.root(silu_t) || tree.root(up_out) {
            continue;
        }
        let s_node = tree.node(silu_t);
        if s_node.term != Term::Stage(Stage::Act(Act::Silu)) {
            continue;
        }
        let [g_in] = s_node.args[..] else {
            continue;
        };
        if tree.root(g_in) {
            continue;
        }
        let (gate_t, up_t, clamp_lim, gc_bf16, uc_bf16) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(hi)) if hi.is_finite() && hi > 0.0 => {
                let Some(gc_b) = plain_bf16(tree.node(g_in).form) else {
                    continue;
                };
                let [gmat] = tree.node(g_in).args[..] else {
                    continue;
                };
                let Some((umat, uc_b)) = peel_up_clamp(tree, up_out, hi) else {
                    continue;
                };
                if tree.root(gmat) || tree.root(umat) {
                    continue;
                }
                (gmat, umat, hi, gc_b, uc_b)
            }
            _ => (g_in, up_out, 0.0f32, false, false),
        };
        let (g_node, u_node) = (tree.node(gate_t), tree.node(up_t));
        if g_node.term != Term::Op(Op::Matmul) || u_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let ([x_g, w_gate], [x_u, w_up]) = (g_node.args.as_slice(), u_node.args.as_slice()) else {
            continue;
        };
        if x_g != x_u || !tree.leaf(*w_gate) || !tree.leaf(*w_up) {
            continue;
        }
        let (wg_node, wu_node) = (tree.node(*w_gate), tree.node(*w_up));
        if wu_node.form.name() != wg_node.form.name() || wg_node.shape != wu_node.shape {
            continue;
        }
        let [n, k] = wg_node.shape[..] else {
            continue;
        };
        if n == 0 || k == 0 || !k.is_multiple_of(32) || !is_mx8_form(wg_node.form, k) {
            continue;
        }
        let Some(x_bf16) = plain_bf16(tree.node(*x_g).form) else {
            continue;
        };
        let (Some(g_bf16), Some(s_bf16), Some(u_bf16)) = (
            plain_bf16(g_node.form),
            plain_bf16(s_node.form),
            plain_bf16(u_node.form),
        ) else {
            continue;
        };
        let x_elems = tree.elements(*x_g);
        if !x_elems.is_multiple_of(k) {
            continue;
        }
        let m = x_elems / k;
        if !(MIN_M..=MAX_M).contains(&m)
            || tree.elements(at) != m.checked_mul(n)?
            || has_blocking_knobs(tree, m, n, k)
        {
            continue;
        }
        let mid = u8::from(g_bf16)
            | (u8::from(s_bf16) << 1)
            | (u8::from(u_bf16) << 2)
            | (u8::from(gc_bf16) << 3)
            | (u8::from(uc_bf16) << 4);
        return Some(SwigluSite {
            x_t: *x_g,
            w_gate: *w_gate,
            w_up: *w_up,
            m,
            n,
            k,
            x_bf16,
            mid_bf16: mid,
            clamp_lim,
            form: wg_node.form,
        });
    }
    None
}

fn propose_swiglu(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let SwigluSite {
        x_t,
        w_gate,
        w_up,
        m,
        n,
        k,
        x_bf16,
        mid_bf16,
        clamp_lim,
        form,
    } = match_swiglu(tree, at)?;
    let tune = VerifyTune::at(&tree.knobs, plan_target(tree, m));
    let planar = form.name() == "mxfp8p";
    let fma_w = if let Some(max_r) = tune.sg_fma_max_rows() {
        if tune.splits().is_none()
            && m <= max_r
            && k >= 2048
            && k.is_multiple_of(512)
            && n >= 256
            && n <= i32::MAX as usize
        {
            tune.fma_warps(|| balanced_warps(k))
        } else {
            0
        }
    } else if !planar
        && tune.splits().is_none()
        && m <= tune.fma_max_rows()
        && k >= 2048
        && k <= tune.sg_fma_max_k()
        && k.is_multiple_of(512)
        && n >= tune.sg_fma_min_n()
        && n <= tune.sg_fma_max_n()
    {
        tune.fma_warps(|| balanced_warps(k))
    } else {
        pick_fma_warps(m, n, k, planar, &tune)
    };
    let nb = n.div_ceil(BN);
    let fused_min_nb = tune.sg_fused_min_nb();
    let mut sg_mode = if fma_w > 0 {
        SgMode::Fma(fma_w)
    } else if fused_min_nb
        .is_some_and(|min_nb| tune.splits().is_none() && k.is_multiple_of(512) && nb >= min_nb)
    {
        SgMode::Fused
    } else {
        SgMode::Split
    };
    let ks = if sg_mode == SgMode::Split {
        pick_ks(n, k, &tune)
    } else {
        1
    };
    if sg_mode == SgMode::Split && tune.sg_fused_sk() != 0 && k.is_multiple_of(512) && ks > 1 {
        sg_mode = SgMode::FusedSk;
    }
    check_sg_bounds(m, n, k, ks)?;
    let min_blocks = match sg_mode {
        SgMode::Fma(_) => None,
        SgMode::Fused => match m <= 8 {
            true => tune.m8_min_blocks(),
            false => tune.m16_min_blocks(),
        }
        .map(|v| v as u32),
        SgMode::Split | SgMode::FusedSk => match m <= 8 {
            true => tune.sk_m8_min_blocks(),
            false => tune.sk_m16_min_blocks(),
        }
        .map(|v| v as u32),
    };
    let evict = tune
        .evict()
        .map(|v| v as u32)
        .or_else(|| matches!(sg_mode, SgMode::Fma(_)).then_some(2));
    let groups = match sg_mode {
        SgMode::Fma(_) => n,
        SgMode::Fused => nb,
        SgMode::FusedSk => nb * ks,
        SgMode::Split => 2 * nb * ks,
    };
    let kernel = CudaMxfp8VerifySwiglu {
        dims: [m, n, k],
        ks,
        sg_mode,
        x_bf16,
        y_bf16,
        mid_bf16,
        clamp_lim,
        form,
        evict,
        min_blocks,
        early: tree.weighed(w_gate) && tree.weighed(w_up),
        pre_x: matches!(sg_mode, SgMode::Split | SgMode::FusedSk) && pick_pre_x(&tune, groups),
    };
    let mut draft = Draft::new(kernel, [x_t, w_gate, w_up], m * n);
    if matches!(sg_mode, SgMode::Split | SgMode::FusedSk) {
        draft = draft.scratch(2 * ks * m * nb * BN).counters(nb);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_mxfp8_verify_swiglu", propose_swiglu);
