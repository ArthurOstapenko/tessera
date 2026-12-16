//! Blackwell SM120+ FP8 MMA packed varlen attention for head_dim = 256.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{DType, DimName, Op, Order, View};
use tessera_linear::io::{mxfp8_weight, tile_weight};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Attn, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree, load_key, sites,
};

const SRC: &str = include_str!("kernel.cu");
const QKV_SRC: &str = include_str!("qkv_prep.cu");
const BQ: usize = 64;
const BK: usize = 64;
const PREP_THREADS: usize = 128;
const ATTN_THREADS: usize = 128;
const PREP_SMEM: usize = BK * 256 * 2;
const ATTN_SMEM: usize = BK * 256 + 256 * BK + 4 * 2 * 32 * 16 + 2048;

const QP_F_X_BF16: u32 = 1 << 0;
const QP_F_WQ_BF16: u32 = 1 << 1;
const QP_F_WK_BF16: u32 = 1 << 2;
const QP_F_INTERLEAVED: u32 = 1 << 3;

const FP8_KV: (&str, &str) = ("fp8_kv.cuh", include_str!("fp8_kv.cuh"));

tessera_device::device_module!(
    packed_fp8_source,
    packed_fp8_source_with = Cuda("packed_d256_fp8.kernel", SRC, &[FP8_KV])
);
tessera_device::device_module!(
    qkv_prep_source = Cuda(
        "packed_d256_fp8.qkv_prep.kernel",
        QKV_SRC,
        &[FP8_KV, tessera_device::QK_ROPE]
    )
);

// FP8 attention is opt-in. BF16 packed attention stays the default.
tessera_kernel_registry::knob_table! {
    kernel "flash_packed_d256_fp8" as Fp8Tune;
    enable = 0, knob 0..=1;
}

fn kv_pack_bytes(m: usize, kv_heads: usize) -> usize {
    let n_tiles = m.div_ceil(BK);
    let m_pad = n_tiles * BK;
    let plane = kv_heads * m_pad * 256;
    let ksc = kv_heads * m_pad * 8;
    let vsc = kv_heads * n_tiles * 256 * 2;
    (2 * plane + ksc + vsc).next_multiple_of(16)
}

fn kv_pack_f32s(m: usize, kv_heads: usize) -> usize {
    kv_pack_bytes(m, kv_heads) / 4
}

fn qkv_pack_bytes(m: usize, heads: usize, kv_heads: usize) -> usize {
    let n_tiles = m.div_ceil(BK);
    let m_pad = n_tiles * BK;
    let kv_plane = kv_heads * m_pad * 256;
    let ksc = kv_heads * m_pad * 8;
    let vsc = kv_heads * n_tiles * 256 * 2;
    let q_base = 2 * kv_plane + ksc + vsc;
    let q_plane = heads * m_pad * 256;
    let qsc = heads * m_pad * 8;
    (q_base + q_plane + qsc).next_multiple_of(16)
}

fn qkv_pack_f32s(m: usize, heads: usize, kv_heads: usize) -> usize {
    qkv_pack_bytes(m, heads, kv_heads) / 4
}

/// Fused QKV slice + head RMSNorm + MRoPE + MXFP8 Q/K/V prep kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_packed_d256_fp8_qkv_prep",
    sizes = [self.m, self.heads, 256],
    work = (self.m as f64) * ((self.heads + 2 * self.kv_heads) as f64) * 256.0,
    accepts = self.accepts_at(input, form),
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, PREP_SMEM, PREP_THREADS)
    },
    order = Order::PerConfig,
    source = Source::cuda(qkv_prep_source(), "fa2_qkv_mrope_fp8_prep"),
    launches = self.build_launches(step),
    load = self.load_of(),
    load_key = load_key((
        [self.m, self.heads, self.kv_heads, self.src_stride],
        [self.q_off, self.k_off, self.v_off, self.axes as usize],
        self.sections,
        [
            self.scale.to_bits(),
            self.theta.to_bits(),
            self.eps_q.to_bits(),
            self.eps_k.to_bits(),
            self.flags(),
        ],
    )),
    unproven,
    pdl,
)]
struct PackedD256Fp8QkvPrep {
    m: usize,
    heads: usize,
    kv_heads: usize,
    src_stride: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    axes: u32,
    sections: [u32; 3],
    scale: f32,
    theta: f32,
    eps_q: f32,
    eps_k: f32,
    x_bf16: bool,
    wq_bf16: bool,
    wk_bf16: bool,
    interleaved: bool,
}

impl PackedD256Fp8QkvPrep {
    fn flags(&self) -> u32 {
        crate::pack_flags(&[
            (self.x_bf16, QP_F_X_BF16),
            (self.wq_bf16, QP_F_WQ_BF16),
            (self.wk_bf16, QP_F_WK_BF16),
            (self.interleaved, QP_F_INTERLEAVED),
        ])
    }

    fn accepts_at(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => form.name() == if self.x_bf16 { "bf16" } else { "f32" },
            1 => form.name() == if self.wq_bf16 { "bf16" } else { "f32" },
            2 => form.name() == if self.wk_bf16 { "bf16" } else { "f32" },
            3 => form.dtype() == DType::U32,
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = self.flags();
        let shape = Shape::Grid {
            across: self.m.div_ceil(BK),
            down: self.heads,
            threads: PREP_THREADS,
        };
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::value(&self.scale),
            Arg::count(self.m),
            Arg::count(self.heads),
            Arg::count(self.kv_heads),
            Arg::count(self.src_stride),
            Arg::count(self.q_off),
            Arg::count(self.k_off),
            Arg::count(self.v_off),
            Arg::value(&self.axes),
            Arg::value(&self.sections[0]),
            Arg::value(&self.sections[1]),
            Arg::value(&self.sections[2]),
            Arg::value(&self.theta),
            Arg::value(&self.eps_q),
            Arg::value(&self.eps_k),
            Arg::value(&flags),
        ];
        vec![Launch { args, shape }]
    }

    fn load_of(&self) -> Option<Load> {
        let x_w = if self.x_bf16 { 2 } else { 4 };
        let in_bytes = (x_w * self.m * (self.heads + 2 * self.kv_heads) * 256) as f64;
        let out_bytes = qkv_pack_bytes(self.m, self.heads, self.kv_heads) as f64;
        let groups = self.m.div_ceil(BK) * self.heads;
        let mut load = Load {
            threads: groups * PREP_THREADS,
            group: PREP_THREADS,
            trips: 1.0,
            reads: vec![
                in_bytes,
                (256 * if self.wq_bf16 { 2 } else { 4 }) as f64,
                (256 * if self.wk_bf16 { 2 } else { 4 }) as f64,
                (self.m * self.axes as usize * 4) as f64,
            ],
            written: out_bytes,
            flight: 512.0,
            group_bytes: PREP_SMEM as f64,
            ..Load::default()
        };
        load.trip.fresh = 1.0;
        Some(load)
    }
}

/// Pre-quantizes K and transposes V into E4M3 tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_packed_d256_fp8_prep",
    sizes = [self.m, self.kv_heads, 256],
    work = (self.m as f64) * (self.kv_heads as f64) * 512.0,
    accepts = prep_accepts,
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, PREP_SMEM, PREP_THREADS)
    },
    order = Order::PerConfig,
    source = prep_source(self),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key((self.m, self.kv_heads, self.x_bf16)),
    shared,
    unproven,
    pdl,
)]
struct PackedD256Fp8Prep {
    m: usize,
    kv_heads: usize,
    x_bf16: bool,
    k_stride: usize,
    k_off: usize,
    v_stride: usize,
    v_off: usize,
}

fn prep_accepts(k: &PackedD256Fp8Prep, _: usize, form: &dyn Stored) -> bool {
    form.name() == if k.x_bf16 { "bf16" } else { "f32" }
}

fn prep_source(k: &PackedD256Fp8Prep) -> Source {
    let mut defs = Vec::new();
    if k.x_bf16 {
        defs.push(("FA2_FP8_X_BF16", 1));
    }
    packed_fp8_source_with("fa2_fp8_prep_kv", defs)
}

fn prep_launches(k: &PackedD256Fp8Prep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.m.div_ceil(BK),
        down: k.kv_heads,
        threads: PREP_THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.kv_heads),
        Arg::count(k.k_stride),
        Arg::count(k.k_off),
        Arg::count(k.v_stride),
        Arg::count(k.v_off),
    ];
    vec![Launch { args, shape }]
}

fn prep_load(k: &PackedD256Fp8Prep, _: usize) -> Option<Load> {
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let in_bytes = (x_w * k.m * k.kv_heads * 256) as f64;
    let out_bytes = kv_pack_bytes(k.m, k.kv_heads) as f64;
    let groups = k.m.div_ceil(BK) * k.kv_heads;
    let mut load = Load {
        threads: groups * PREP_THREADS,
        group: PREP_THREADS,
        trips: 1.0,
        reads: vec![in_bytes, in_bytes],
        written: out_bytes,
        flight: 512.0,
        group_bytes: PREP_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

/// Blackwell SM120+ FP8 MMA packed attention for `head_dim = 256`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.out_xpre { "flash_packed_d256_fp8_xpre" } else { "flash_packed_d256_fp8" },
    sizes = self.attn.sizes(),
    work = self.attn.heads * self.attn.queries * self.attn.seen() * 256,
    accepts = fp8_accepts,
    emits = fp8_emits,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, ATTN_SMEM, ATTN_THREADS)
    },
    order = Order::PerConfig,
    source = fp8_source(self),
    launches = fp8_launches,
    load = fp8_load,
    load_key = load_key((
        self.attn.queries,
        self.attn.heads,
        self.attn.kv_heads,
        self.attn.mask.causal(),
        self.x_bf16,
        self.y_bf16,
        self.preq,
        self.out_xpre,
    )),
    unproven,
    pdl,
)]
struct PackedD256Fp8 {
    attn: Attn,
    scale: f32,
    x_bf16: bool,
    y_bf16: bool,
    preq: bool,
    out_xpre: bool,
    q_stride: usize,
    q_off: usize,
}

fn fp8_accepts(k: &PackedD256Fp8, input: usize, form: &dyn Stored) -> bool {
    if k.preq {
        return match input {
            0 => form.name() == "f32",
            1 => form.name() == "u32",
            _ => false,
        };
    }
    match input {
        0 => form.name() == if k.x_bf16 { "bf16" } else { "f32" },
        1 => form.name() == "f32",
        2 => form.name() == "u32",
        _ => false,
    }
}

fn fp8_emits(k: &PackedD256Fp8, form: &dyn Stored) -> bool {
    if k.out_xpre {
        return form.name() == "f32";
    }
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn fp8_source(k: &PackedD256Fp8) -> Source {
    let mut defs = crate::bf16_defs(
        "FA2_FP8_X_BF16",
        k.x_bf16,
        "FA2_FP8_Y_BF16",
        k.y_bf16 && !k.out_xpre,
    );
    if k.preq {
        defs.push(("FA2_FP8_PREQ", 1));
    }
    if k.out_xpre {
        defs.push(("FA2_FP8_OUT_XPRE", 1));
    }
    packed_fp8_source_with("fa2_packed_d256_fp8", defs)
}

fn fp8_load(k: &PackedD256Fp8, len: usize) -> Option<Load> {
    let a = &k.attn;
    let blocks = if k.out_xpre {
        a.queries.div_ceil(128) * 2
    } else {
        a.queries.div_ceil(BQ)
    };
    let groups = blocks * a.heads;
    let seen = a.seen().max(1);
    let x_w = if k.preq {
        1
    } else if k.x_bf16 {
        2
    } else {
        4
    };
    let q_bytes = (x_w * a.queries * a.heads * 256) as f64;
    let kv_bytes = (2 * seen * a.kv_heads * 256 * blocks.min(4)) as f64;
    let reads = if k.preq {
        vec![q_bytes + kv_bytes]
    } else {
        vec![q_bytes, kv_bytes]
    };
    let written = if k.out_xpre {
        (4 * pf::pre_len(a.queries, a.heads * 256)) as f64
    } else {
        let y_w = if k.y_bf16 { 2 } else { 4 };
        (y_w * len) as f64
    };
    let mut load = Load {
        threads: groups * ATTN_THREADS,
        group: ATTN_THREADS,
        trips: seen.div_ceil(BK) as f64,
        reads,
        written,
        flight: 1024.0,
        group_bytes: ATTN_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.held = 240.0;
    load.trip.fp8_flops = (4 * BQ * BK * 256) as f64 / ATTN_THREADS as f64;
    Some(load)
}

fn fp8_launches(k: &PackedD256Fp8, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let down = if k.out_xpre {
        a.queries.div_ceil(128) * 2
    } else {
        a.queries.div_ceil(BQ)
    };
    let shape = Shape::Grid {
        across: a.heads,
        down,
        threads: ATTN_THREADS,
    };
    let (q_arg, kv_arg, bnd_arg) = if k.preq {
        (step.read(0), step.read(0), step.read(1))
    } else {
        (step.read(0), step.read(1), step.read(2))
    };
    let args = vec![
        q_arg,
        kv_arg,
        bnd_arg,
        step.out(),
        Arg::value(&k.scale),
        Arg::count(a.queries),
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
        Arg::count(usize::from(a.mask.causal())),
        Arg::count(k.q_stride),
        Arg::count(k.q_off),
    ];
    vec![Launch { args, shape }]
}

fn single_reader(tree: &Tree, t: T, reader: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && tree.readers_of(t).into_iter().all(|u| u == reader)
}

/// Attention Q and K made from one QKV row.
pub struct QkvRope {
    pub q: crate::qkv_norm_rope::MropeHead,
    pub k: crate::qkv_norm_rope::MropeHead,
    pub src_stride: usize,
    pub v_off: usize,
}

/// The QKV row when only `at` reads Q and K.
pub fn match_qkv_rope(tree: &Tree, at: T, site: &sites::Attend, x_bf16: bool) -> Option<QkvRope> {
    let a = site.sizes;
    if !single_reader(tree, site.q, at) || !single_reader(tree, site.k, at) {
        return None;
    }
    let q = crate::qkv_norm_rope::match_mrope_head(tree, site.q)?;
    let k = crate::qkv_norm_rope::match_mrope_head(tree, site.k)?;
    if !single_reader(tree, q.norm_node, site.q) || !single_reader(tree, k.norm_node, site.k) {
        return None;
    }
    let (v_src, v_stride, v_off) =
        tessera_lower::sites::peel_row_slice(tree, site.v, a.queries, a.kv_heads * 256, 8)?;
    if q.src != v_src
        || k.src != v_src
        || (q.src_stride4 as usize) * 4 != v_stride
        || (k.src_stride4 as usize) * 4 != v_stride
        || q.positions != a.queries
        || k.positions != a.queries
        || q.heads != a.heads
        || k.heads != a.kv_heads
        || q.width != 256
        || k.width != 256
        || q.coords != k.coords
        || q.axes != k.axes
        || !(1..=3).contains(&q.axes)
        || q.sections != k.sections
        || q.theta.to_bits() != k.theta.to_bits()
        || q.interleaved != k.interleaved
        || q.x_bf16 != x_bf16
        || k.x_bf16 != x_bf16
    {
        return None;
    }
    let (src_stride, v_off) = (v_stride, v_off);
    Some(QkvRope {
        q,
        k,
        src_stride,
        v_off,
    })
}

fn match_fused_qkv_prep(tree: &Tree, at: T, site: &sites::Attend, x_bf16: bool) -> Option<Draft> {
    let a = site.sizes;
    let QkvRope {
        q,
        k,
        src_stride: v_stride,
        v_off,
    } = match_qkv_rope(tree, at, site, x_bf16)?;
    // BF16 angles from `rope:bf16` need the separate MRoPE kernel.
    if q.cos_bf16 {
        return None;
    }
    let kernel = PackedD256Fp8QkvPrep {
        m: a.queries,
        heads: a.heads,
        kv_heads: a.kv_heads,
        src_stride: v_stride,
        q_off: (q.col_off4 as usize) * 4,
        k_off: (k.col_off4 as usize) * 4,
        v_off,
        axes: q.axes,
        sections: q.sections,
        scale: site.scale,
        theta: q.theta,
        eps_q: q.eps,
        eps_k: k.eps,
        x_bf16,
        wq_bf16: q.w_bf16,
        wk_bf16: k.w_bf16,
        interleaved: q.interleaved,
    };
    Some(Draft::new(
        kernel,
        [
            Read::Node(q.src),
            Read::Node(q.weight),
            Read::Node(k.weight),
            Read::Node(q.coords),
        ],
        qkv_pack_f32s(a.queries, a.heads, a.kv_heads),
    ))
}

fn build_attn_drafts(
    tree: &Tree,
    attn_t: T,
    out_xpre: bool,
) -> Option<(sites::Attend, Vec<Draft>)> {
    if tree.compute_at(attn_t) != Compute::Bf16 {
        return None;
    }
    let site: sites::Attend = tree.site(attn_t)?;
    let bounds = site.packed?;
    let a = site.sizes;
    // FP8 numerics only for bidirectional packed attention.
    if a.width != 256
        || a.mask.causal()
        || a.queries == 0
        || a.queries != a.seen()
        || a.kv_heads == 0
        || !a.heads.is_multiple_of(a.kv_heads)
    {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(a.queries as u64),
        chip: &tree.chip,
    };
    if Fp8Tune::at(&tree.knobs, target).enable() == 0 {
        return None;
    }
    let x_bf16 = match (site.q_form.name(), a.k_form.name(), a.v_form.name()) {
        ("f32", "f32", "f32") => false,
        ("bf16", "bf16", "bf16") => true,
        _ => return None,
    };
    let y_bf16 = if out_xpre {
        false
    } else {
        match a.out_form.name() {
            "f32" => false,
            "bf16" => true,
            _ => return None,
        }
    };
    let out_len = if out_xpre {
        pf::pre_len(a.queries, a.heads * 256)
    } else {
        site.out()
    };
    let mut drafts = Vec::with_capacity(4);
    if let Some(qkv_prep) = match_fused_qkv_prep(tree, attn_t, &site, x_bf16) {
        let attn = Draft::new(
            PackedD256Fp8 {
                attn: a,
                scale: site.scale,
                x_bf16,
                y_bf16,
                preq: true,
                out_xpre,
                q_stride: 0,
                q_off: 0,
            },
            [Read::Draft(0), Read::Node(bounds)],
            out_len,
        );
        drafts.extend([qkv_prep.choice(0), attn.choice(0)]);
    }
    let qw = a.heads * 256;
    let kvw = a.kv_heads * 256;
    let (q, qs, qo) = tessera_lower::sites::peel_row_slice(tree, site.q, a.queries, qw, 8)
        .unwrap_or((site.q, qw, 0));
    let (k, ks, ko) = tessera_lower::sites::peel_row_slice(tree, site.k, a.queries, kvw, 8)
        .unwrap_or((site.k, kvw, 0));
    let (v, vs, vo) = tessera_lower::sites::peel_row_slice(tree, site.v, a.queries, kvw, 8)
        .unwrap_or((site.v, kvw, 0));
    let prep = Draft::new(
        PackedD256Fp8Prep {
            m: a.queries,
            kv_heads: a.kv_heads,
            x_bf16,
            k_stride: ks,
            k_off: ko,
            v_stride: vs,
            v_off: vo,
        },
        [Read::Node(k), Read::Node(v)],
        kv_pack_f32s(a.queries, a.kv_heads),
    );
    let attn = Draft::new(
        PackedD256Fp8 {
            attn: a,
            scale: site.scale,
            x_bf16,
            y_bf16,
            preq: false,
            out_xpre,
            q_stride: qs,
            q_off: qo,
        },
        [Read::Node(q), Read::Draft(0), Read::Node(bounds)],
        out_len,
    );
    drafts.extend([prep.choice(1), attn.choice(1)]);
    Some((site, drafts))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    build_attn_drafts(tree, at, false).map(|(_, drafts)| drafts)
}

pub(crate) fn peel_single_reshape(tree: &Tree, mut cur: T, mut reader: T) -> Option<T> {
    loop {
        if !single_reader(tree, cur, reader) {
            return None;
        }
        if matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
            reader = cur;
            cur = tree.node(cur).args[0];
        } else {
            return Some(cur);
        }
    }
}

struct AttnOSite {
    mat: T,
    b: MatmulBase,
    attn_t: T,
}

impl MmDims for AttnOSite {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

fn pick_attn_o(tree: &Tree, mat: T) -> Option<AttnOSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if b.x_mx8
        || !(mxfp8_weight(b.form) || tile_weight(b.form))
        || b.n < 16
        || !b.k.is_multiple_of(256)
    {
        return None;
    }
    let attn_t = peel_single_reshape(tree, b.x, mat)?;
    Some(AttnOSite { mat, b, attn_t })
}

fn propose_o(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, pick_attn_o)?;
    let b = &site.b;
    if !pf::epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let knobs = pf::prefill_knobs(tree, b.m);
    if b.m < knobs.min_rows_128 {
        return None;
    }
    let (attn_site, ways) = build_attn_drafts(tree, site.attn_t, true)?;
    if attn_site.sizes.queries != b.m || attn_site.sizes.heads * 256 != b.k {
        return None;
    }
    // Each way is a prep and an attention draft.
    let mut drafts = Vec::with_capacity(2 * ways.len());
    for way in ways.chunks(2) {
        let mut part = way.to_vec();
        crate::push_mxfp8_mm_drafts(tree, &mut part, b, &epi, &knobs)?;
        for d in &mut part {
            d.choice = way[0].choice;
        }
        drafts.extend(part);
    }
    Some(drafts)
}

/// The `o` GEMM over attention ways writing its MXFP8 tiles.
pub fn xpre_o_drafts(
    tree: &Tree,
    at: T,
    // The attention node and `[m, k, tiles length]`.
    ways: impl FnOnce(T, [usize; 3]) -> Option<Vec<Vec<Draft>>>,
) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, pick_attn_o)?;
    let b = &site.b;
    let knobs = pf::prefill_knobs(tree, b.m);
    if !pf::epi_supported(tree, at, site.mat, &epi) || b.m < knobs.min_rows_128 {
        return None;
    }
    let mut drafts = Vec::new();
    let mkl = [b.m, b.k, pf::pre_len(b.m, b.k)];
    for (choice, mut way) in ways(site.attn_t, mkl)?.into_iter().enumerate() {
        crate::push_mxfp8_mm_drafts(tree, &mut way, b, &epi, &knobs)?;
        drafts.extend(way.into_iter().map(|d| d.choice(choice)));
    }
    Some(drafts)
}

/// The `o` GEMM on packed BF16 attention tiles.
fn packed_o(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    xpre_o_drafts(tree, at, |attn, mkl| {
        tessera_cuda_rocm_attention::packed_o_ways(tree, attn, mkl)
    })
}

cuda_rule!("flash_packed_cuda_o", packed_o);
cuda_rule!("flash_packed_d256_fp8", propose);
cuda_rule!("flash_packed_d256_fp8_o", propose_o);
