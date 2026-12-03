//! Qwen Sparse Attention block key preparation and selection.

use tessera_codegen::form::U32_FORM;
use tessera_codegen::ir::Param;
use tessera_codegen::kept::{self, Dense, Layout};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, QsaMrope};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{Arg, Draft, Extent, Kernel, Launch, Read, Shape, Source, Step, T, Term, Tree};

/// Sentinel index skipped by listed attention.
const SKIP: u32 = 0xffff_ffffu32;

/// Selects every causal token when all blocks fit the budget.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_all(
    #[form(q_form)] _q: Buf<Dyn>,
    #[form(k_form)] _k: Buf<Dyn>,
    #[form(n_form)] _kn: Buf<Dyn>,
    _slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    queries: u32,
    picks: u32,
    ragged: u32,
    #[build] q_form: &'static dyn Stored,
    #[build] k_form: &'static dyn Stored,
    #[build] n_form: &'static dyn Stored,
) {
    if gid() >= rows * picks {
        return;
    }
    let row = gid() / picks;
    let i = gid() % picks;
    let mut pos = row % queries;
    if ragged == 1 {
        pos = positions[row as u64];
    }
    out[gid() as u64] = if i <= pos { i } else { SKIP };
}

/// Pools, normalizes and rotates one index key per complete block.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_keys(
    #[form(k_form)] k: Buf<Dyn>,
    #[form(n_form)] kn: Buf<Dyn>,
    mrope: Buf<U32>,
    mut out: BufMut<F32>,
    theta: f32,
    eps: f32,
    seqs: u32,
    max_blocks: u32,
    live_keys: u32,
    dim: u32,
    compress: u32,
    rotary: u32,
    axes: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    mrope_stride: u32,
    #[build] k_form: &'static dyn Stored,
    #[build] n_form: &'static dyn Stored,
    #[build] has_mrope: bool,
    #[build] interleaved: bool,
) {
    if gid() >= seqs * max_blocks {
        return;
    }
    let s = gid() / max_blocks;
    let b = gid() % max_blocks;
    let live_blocks = live_keys / compress;
    let dst = gid() as u64 * dim as u64;
    if b >= live_blocks {
        for d in 0..dim {
            out[dst + d as u64] = 0.0f32;
        }
        return;
    }
    let inv_r = 1.0f32 / compress as f32;
    let mut sq = 0.0f32;
    for d in 0..dim {
        let mut sum = 0.0f32;
        for o in 0..compress {
            let row = kept_row(s, b * compress + o);
            sum += k[row as u64 * dim as u64 + d as u64];
        }
        let m = sum * inv_r;
        out[dst + d as u64] = m;
        sq += m * m;
    }
    let inv = rsqrt(sq / dim as f32 + eps);
    for d in 0..dim {
        out[dst + d as u64] = out[dst + d as u64] * inv * (1.0f32 + kn[d as u64]);
    }
    let pairs = rotary / 2;
    let mut base = b * compress;
    if has_mrope {
        if mrope_stride == 0 {
            base = kept_row(s, base);
        } else {
            base = s * mrope_stride + base;
        }
    }
    for j in 0..pairs {
        let mut ang = 0.0f32;
        if has_mrope {
            let mut axis = 0u32;
            let mut local = j;
            let mut denom = rotary;
            if interleaved {
                let rem = j % 3;
                if rem == 1 && j < s1 * 3 {
                    axis = 1;
                } else if rem == 2 && j < s2 * 3 {
                    axis = 2;
                }
            } else {
                if j < s0 {
                    denom = 2 * s0;
                } else if j < s0 + s1 {
                    axis = 1;
                    local = j - s0;
                    denom = 2 * s1;
                } else {
                    axis = 2;
                    local = j - s0 - s1;
                    denom = 2 * s2;
                }
            }
            let pos = mrope[base as u64 * axes as u64 + axis as u64] as f32;
            ang = pos * pow(theta, -((2 * local) as f32) / denom as f32);
        } else {
            ang = base as f32 * pow(theta, -((2 * j) as f32) / rotary as f32);
        }
        let cs = cos(ang);
        let sn = sin(ang);
        let a = out[dst + j as u64];
        let c = out[dst + (j + pairs) as u64];
        out[dst + j as u64] = a * cs - c * sn;
        out[dst + (j + pairs) as u64] = a * sn + c * cs;
    }
}

/// Scores every visible complete block with ReLU-rectified head dots.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_score(
    #[form(q_form)] q: Buf<Dyn>,
    bk: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<F32>,
    rows: u32,
    queries: u32,
    max_blocks: u32,
    heads: u32,
    dim: u32,
    compress: u32,
    ragged: u32,
    #[build] q_form: &'static dyn Stored,
) {
    if gid() >= rows * max_blocks {
        return;
    }
    let row = gid() / max_blocks;
    let b = gid() % max_blocks;
    let mut slot = row / queries;
    let mut pos = row % queries;
    if ragged == 1 {
        slot = slots[row as u64];
        pos = positions[row as u64];
    }
    let complete = (pos + 1) / compress;
    if b >= complete {
        out[gid() as u64] = f32::NEG_INFINITY;
        return;
    }
    let kb = (slot * max_blocks + b) as u64 * dim as u64;
    let mut sum = 0.0f32;
    for h in 0..heads {
        let qh = (row * heads + h) as u64 * dim as u64;
        let mut dot = 0.0f32;
        for d in 0..dim {
            dot += q[qh + d as u64] * bk[kb + d as u64];
        }
        if dot > 0.0f32 {
            sum += dot;
        }
    }
    out[gid() as u64] = sum;
}

/// Selects top `k` blocks per row, lower index wins.
#[kernel]
fn qsa_top(x: Buf<F32>, mut out: BufMut<U32>, rows: u32, width: u32, k: u32) {
    if gid() >= rows * width {
        return;
    }
    let row = gid() / width;
    let t = gid() % width;
    let at = row as u64 * width as u64;
    let v = x[at + t as u64];
    let mut place = 0u32;
    let mut finite = 0u32;
    for i in 0..width {
        let w = x[at + i as u64];
        if w > f32::NEG_INFINITY {
            finite += 1;
        }
        if w > v || (w == v && i < t) {
            place += 1;
        }
    }
    if v > f32::NEG_INFINITY && place < k {
        out[(row * k + place) as u64] = t;
    }
    if t >= finite && t < k {
        out[(row * k + t) as u64] = width;
    }
}

/// Expands selected blocks into token indices plus the incomplete tail.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn qsa_expand(
    top: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U32>,
    rows: u32,
    queries: u32,
    picks: u32,
    block_topk: u32,
    compress: u32,
    ragged: u32,
) {
    if gid() >= rows * picks {
        return;
    }
    let row = gid() / picks;
    let i = gid() % picks;
    let mut pos = row % queries;
    if ragged == 1 {
        pos = positions[row as u64];
    }
    let complete = (pos + 1) / compress;
    if complete <= block_topk {
        out[gid() as u64] = if i <= pos { i } else { SKIP };
        return;
    }
    let block_tokens = block_topk * compress;
    let tail_len = (pos + 1) % compress;
    if i < block_tokens {
        let b = top[(row * block_topk + i / compress) as u64];
        out[gid() as u64] = b * compress + i % compress;
    } else if i < block_tokens + tail_len {
        out[gid() as u64] = complete * compress + (i - block_tokens);
    } else {
        out[gid() as u64] = SKIP;
    }
}

/// Sizes and storage forms for one QSA indexer launch.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    rows: usize,
    seqs: usize,
    queries: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    heads: usize,
    dim: usize,
    compress: usize,
    budget: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    ragged: bool,
    mrope: Option<QsaMrope>,
    axes: usize,
    mrope_stride: usize,
    q_form: &'static dyn Stored,
    k_form: &'static dyn Stored,
    n_form: &'static dyn Stored,
}

impl Sizes {
    fn picks(&self) -> usize {
        self.budget + self.compress - 1
    }

    fn block_topk(&self) -> usize {
        self.budget / self.compress
    }

    fn max_blocks(&self) -> usize {
        self.keys.most() / self.compress
    }

    fn out_len(&self) -> usize {
        self.rows * self.picks()
    }
}

/// Fast path when every visible block fits the budget.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_all",
    sizes = [self.0.rows, self.0.picks()],
    work = self.0.out_len(),
    accepts = all_accepts,
    source = all_source,
    launches = all_launches,
)]
struct QsaAll(Sizes);

fn all_accepts(k: &QsaAll, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.q_form.name(),
        1 => form.name() == k.0.k_form.name(),
        2 => form.name() == k.0.n_form.name(),
        3 | 4 if !k.0.ragged => true,
        5 => form.dtype() == DType::U32,
        _ => !form.narrow(),
    }
}

fn all_source(k: &QsaAll) -> Source {
    let s = &k.0;
    let mut body = qsa_all_ir(s.q_form, s.k_form, s.n_form);
    let mtag = if s.mrope.is_some() {
        body.params.insert(
            5,
            Param::Buffer {
                name: "_mrope".into(),
                form: U32_FORM,
                writes: false,
            },
        );
        "_mrope"
    } else {
        ""
    };
    let tag = crate::listed::Sizes::form_suffix(&[s.q_form, s.k_form, s.n_form]);
    Source::named(body, format!("plan_qsa_all{mtag}{tag}"))
}

fn all_launches(k: &QsaAll, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let counts = [s.rows, s.queries, s.picks(), usize::from(s.ragged)];
    vec![Launch::plain(step, &counts, Shape::Line(s.out_len()))]
}

/// Pass 1: pool, norm and rotate block keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_keys",
    sizes = [self.0.seqs, self.0.max_blocks(), self.0.dim],
    work = self.0.seqs * self.0.max_blocks() * self.0.dim * self.0.compress,
    accepts = keys_accepts,
    source = keys_source,
    launches = keys_launches,
)]
struct QsaKeys(Sizes);

fn keys_accepts(k: &QsaKeys, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.k_form.name(),
        1 => form.name() == k.0.n_form.name(),
        2 if k.0.mrope.is_some() => form.dtype() == DType::U32,
        _ => !form.narrow(),
    }
}

fn keys_source(k: &QsaKeys) -> Source {
    let s = &k.0;
    let (has_mrope, interleaved) = match s.mrope {
        Some(mr) => (true, mr.interleaved),
        None => (false, false),
    };
    let mut body = qsa_keys_ir(s.k_form, s.n_form, has_mrope, interleaved);
    let mtag = match s.mrope {
        Some(mr) if mr.interleaved => "_mrope_i",
        Some(_) => "_mrope",
        None => {
            body.params.retain(|p| {
                !matches!(
                    p.name(),
                    "mrope" | "axes" | "s0" | "s1" | "s2" | "mrope_stride"
                )
            });
            ""
        }
    };
    let body = kept::attach(body, s.kept);
    let tag = crate::listed::Sizes::form_suffix(&[s.k_form, s.n_form]);
    Source::named(body, format!("plan_qsa_keys_{}{mtag}{tag}", s.kept.name()))
}

fn keys_launches(k: &QsaKeys, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let jobs = s.seqs * s.max_blocks();
    let mut args = vec![step.read(0), step.read(1)];
    if s.mrope.is_some() {
        args.push(step.read(2));
    }
    args.push(step.out());
    args.extend(step.kept_for(s.kept, true));
    args.push(Arg::value(&s.theta));
    args.push(Arg::value(&s.eps));
    args.push(Arg::count(s.seqs));
    args.push(Arg::count(s.max_blocks()));
    args.push(Arg::size(s.keys));
    args.extend([s.dim, s.compress, s.rotary].map(Arg::count));
    if let Some(mr) = s.mrope {
        args.extend(
            [
                s.axes,
                mr.sections[0] as usize,
                mr.sections[1] as usize,
                mr.sections[2] as usize,
                s.mrope_stride,
            ]
            .map(Arg::count),
        );
    }
    args.extend(
        s.kept
            .values(s.seqs, s.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    vec![Launch {
        args,
        shape: Shape::Line(jobs),
    }]
}

/// Pass 2: score block keys per query row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_score",
    sizes = [self.0.rows, self.0.max_blocks(), self.0.heads, self.0.dim],
    work = self.0.rows * self.0.max_blocks() * self.0.heads * self.0.dim,
    accepts = score_accepts,
    source = score_source,
    launches = score_launches,
)]
struct QsaScore(Sizes);

fn score_accepts(k: &QsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.0.q_form.name(),
        2 | 3 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn score_source(k: &QsaScore) -> Source {
    let s = &k.0;
    let tag = crate::listed::Sizes::form_suffix(&[s.q_form]);
    Source::named(qsa_score_ir(s.q_form), format!("plan_qsa_score{tag}"))
}

fn score_launches(k: &QsaScore, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let counts = [
        s.rows,
        s.queries,
        s.max_blocks(),
        s.heads,
        s.dim,
        s.compress,
        usize::from(s.ragged),
    ];
    let jobs = s.rows * s.max_blocks();
    vec![Launch::plain(step, &counts, Shape::Line(jobs))]
}

/// Pass 3: stable top-k over block scores.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    qsa_top,
    threads = self.rows * self.width,
    work = self.rows * self.width * self.width,
)]
struct QsaTop {
    rows: usize,
    width: usize,
    k: usize,
}

/// Pass 4: expand top blocks and append tail tokens.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_expand",
    sizes = [self.0.rows, self.0.picks()],
    work = self.0.out_len(),
    accepts = expand_accepts,
    source = Source::named(qsa_expand_ir(), "plan_qsa_expand"),
    launches = expand_launches,
)]
struct QsaExpand(Sizes);

fn expand_accepts(k: &QsaExpand, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn expand_launches(k: &QsaExpand, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let counts = [
        s.rows,
        s.queries,
        s.picks(),
        s.block_topk(),
        s.compress,
        usize::from(s.ragged),
    ];
    vec![Launch::plain(step, &counts, Shape::Line(s.out_len()))]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k, kn) = (node.args[0], node.args[1], node.args[2]);
    let wide = |t: T| &tree.node(t).shape;
    let &[seqs, most, dim] = &wide(k)[..] else {
        return None;
    };
    let (rows, queries, heads, keys, context, kept, slots, positions) = if op.ragged {
        let &[rows, heads, _] = &wide(q)[..] else {
            return None;
        };
        let (kept, context): (&'static dyn Layout, usize) = match &tree.node(k).term {
            Term::Op(Op::Append(ki)) => {
                let (_, layout, ctx) = tree.kept_layout(*ki)?;
                (layout, ctx)
            }
            _ => (&Dense, most),
        };
        (
            rows,
            1,
            heads,
            tree.node(k).extents[1],
            context,
            kept,
            node.args[3],
            node.args[4],
        )
    } else {
        let &[_, queries, heads, _] = &wide(q)[..] else {
            return None;
        };
        let keys_ext = tree.node(k).extents[1];
        if keys_ext.runtime() || tree.kept.run(keys_ext.most()) < keys_ext.most() {
            return None;
        }
        (
            seqs * queries,
            queries,
            heads,
            Extent::Fixed(most),
            most,
            &Dense as &dyn Layout,
            q,
            q,
        )
    };
    let (mrope_node, axes, mrope_stride) = match op.mrope_arg() {
        Some(idx) => {
            let mr = node.args[idx];
            if tree.node(mr).form.dtype() != DType::U32 {
                return None;
            }
            let &[m_seqs, m_most, axes] = &wide(mr)[..] else {
                return None;
            };
            if m_seqs != seqs {
                return None;
            }
            let stride = match &tree.node(mr).term {
                Term::Op(Op::Append(mi)) => {
                    let (_, ml, mc) = tree.kept_layout(*mi)?;
                    if ml.name() != kept.name() || mc != context || tree.is_sparse_kept(*mi) {
                        return None;
                    }
                    0
                }
                _ => m_most,
            };
            (Some(mr), axes, stride)
        }
        None => (None, 0, 0),
    };
    let sizes = Sizes {
        rows,
        seqs,
        queries,
        keys,
        context,
        kept,
        heads,
        dim,
        compress: op.compress as usize,
        budget: op.budget as usize,
        rotary: op.rotary as usize,
        theta: op.theta,
        eps: op.eps,
        ragged: op.ragged,
        mrope: op.mrope,
        axes,
        mrope_stride,
        q_form: plain(tree.node(q).form),
        k_form: plain(tree.node(k).form),
        n_form: plain(tree.node(kn).form),
    };
    if sizes.max_blocks() <= sizes.block_topk() {
        let mut reads = vec![q, k, kn, slots, positions];
        if let Some(mr) = mrope_node {
            reads.push(mr);
        }
        return Some(vec![Draft::new(QsaAll(sizes), reads, sizes.out_len())]);
    }
    let blocks = sizes.max_blocks();
    let bk_len = seqs * blocks * dim;
    let scores_len = rows * blocks;
    let top_len = rows * sizes.block_topk();
    let top_kernel = QsaTop {
        rows,
        width: blocks,
        k: sizes.block_topk(),
    };
    let mut key_reads = vec![k, kn];
    if let Some(mr) = mrope_node {
        key_reads.push(mr);
    }
    Some(vec![
        Draft::new(QsaKeys(sizes), key_reads, bk_len),
        Draft::new(
            QsaScore(sizes),
            [
                Read::Node(q),
                Read::Draft(0),
                Read::Node(slots),
                Read::Node(positions),
            ],
            scores_len,
        ),
        Draft::new(top_kernel, [Read::Draft(1)], top_len),
        Draft::new(
            QsaExpand(sizes),
            [Read::Draft(2), Read::Node(positions)],
            sizes.out_len(),
        ),
    ])
}

tessera_lower::rule!("qsa", propose);
