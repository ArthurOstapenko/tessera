//! Fused CUDA QKV slice, head RMSNorm, and MRoPE rule.

use tessera_device::cuda_rule;
use tessera_graph::{DType, Order, Pairs, Stage};
use tessera_linear::io::cuda_needs;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key, sites,
};

const SRC: &str = include_str!("kernel.cu");
const THREADS: usize = 256;
const SMEM_BYTES: usize = 1024;

tessera_device::device_module!(
    qnr_source = Cuda("qkv_norm_rope.kernel", SRC, &[tessera_device::QK_ROPE])
);

const F_X_BF16: u32 = 1 << 0;
const F_WQ_BF16: u32 = 1 << 1;
const F_WK_BF16: u32 = 1 << 2;
const F_OUT_BF16: u32 = 1 << 3;
const F_INTERLEAVED: u32 = 1 << 4;
const F_HAS_K: u32 = 1 << 5;
const F_COS_BF16: u32 = 1 << 6;

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn form_of(bf16: bool) -> &'static dyn Stored {
    if bf16 { BF16_FORM } else { F32_FORM }
}

fn bytes_of(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Fused QKV slice, head RMSNorm, and MRoPE kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_k { "cuda_qkv_norm_mrope_qk" } else { "cuda_qkv_norm_mrope" },
    sizes = [self.positions, self.q_heads + if self.has_k { self.k_heads } else { 0 }, self.width],
    work = self.positions * (self.q_heads + if self.has_k { self.k_heads } else { 0 }) * self.width,
    accepts = self.accepts_at(input, form),
    emits = form.name() == form_of(self.out_bf16).name(),
    emits_at = self.emits_slot(output, form),
    needs = Needs { group_threads: THREADS, ..cuda_needs(SMEM_BYTES) },
    order = Order::PerConfig,
    source = Source::cuda(qnr_source(), "cuda_qkv_norm_mrope_k"),
    launches = self.build_launches(step),
    load = self.load_of(),
    load_key = load_key((
        [self.positions, self.q_heads, self.k_heads, self.width],
        [self.src_stride4, self.q_off4, self.k_off4, self.axes],
        self.sections,
        [self.theta.to_bits(), self.eps_q.to_bits(), self.eps_k.to_bits(), self.flags()],
    )),
    unproven,
    pdl,
)]
struct QkvNormMrope {
    positions: usize,
    q_heads: usize,
    k_heads: usize,
    width: usize,
    src_stride4: u32,
    q_off4: u32,
    k_off4: u32,
    axes: u32,
    sections: [u32; 3],
    theta: f32,
    eps_q: f32,
    eps_k: f32,
    x_bf16: bool,
    wq_bf16: bool,
    wk_bf16: bool,
    out_bf16: bool,
    interleaved: bool,
    has_k: bool,
    cos_bf16: bool,
}

impl QkvNormMrope {
    fn flags(&self) -> u32 {
        crate::pack_flags(&[
            (self.x_bf16, F_X_BF16),
            (self.wq_bf16, F_WQ_BF16),
            (self.wk_bf16, F_WK_BF16),
            (self.out_bf16, F_OUT_BF16),
            (self.interleaved, F_INTERLEAVED),
            (self.has_k, F_HAS_K),
            (self.cos_bf16, F_COS_BF16),
        ])
    }

    fn accepts_at(&self, input: usize, form: &dyn Stored) -> bool {
        match (self.has_k, input) {
            (_, 0) => form.name() == form_of(self.x_bf16).name(),
            (_, 1) => form.name() == form_of(self.wq_bf16).name(),
            (true, 2) => form.name() == form_of(self.wk_bf16).name(),
            (true, 3) | (false, 2) => form.dtype() == DType::U32,
            _ => false,
        }
    }

    fn emits_slot(&self, output: usize, form: &dyn Stored) -> bool {
        match output {
            0 => form.name() == form_of(self.out_bf16).name(),
            1 if self.has_k => form.name() == form_of(self.out_bf16).name(),
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = self.flags();
        let (wk, coords, out_k) = if self.has_k {
            (step.read(2), step.read(3), step.out_at(1))
        } else {
            (step.read(1), step.read(2), step.out())
        };
        let args = vec![
            step.read(0),
            step.read(1),
            wk,
            coords,
            step.out(),
            out_k,
            Arg::count(self.positions),
            Arg::count(self.q_heads),
            Arg::count(self.k_heads),
            Arg::count(self.width),
            Arg::value(&self.src_stride4),
            Arg::value(&self.q_off4),
            Arg::value(&self.k_off4),
            Arg::value(&self.axes),
            Arg::value(&self.sections[0]),
            Arg::value(&self.sections[1]),
            Arg::value(&self.sections[2]),
            Arg::value(&self.theta),
            Arg::value(&self.eps_q),
            Arg::value(&self.eps_k),
            Arg::value(&flags),
        ];
        vec![Launch {
            args,
            shape: Shape::Grid {
                across: self.positions,
                down: 1,
                threads: THREADS,
            },
        }]
    }

    fn load_of(&self) -> Option<Load> {
        let total_heads = self.q_heads + if self.has_k { self.k_heads } else { 0 };
        let elems = self.positions * total_heads * self.width;
        let mut reads = vec![
            (elems * bytes_of(self.x_bf16)) as f64,
            (self.width * bytes_of(self.wq_bf16)) as f64,
        ];
        if self.has_k {
            reads.push((self.width * bytes_of(self.wk_bf16)) as f64);
        }
        reads.push((self.positions * self.axes as usize * 4) as f64);
        Some(Load {
            threads: self.positions * THREADS,
            group: THREADS,
            trips: total_heads.div_ceil(8) as f64,
            trip: Ops::default(),
            reads,
            written: (elems * bytes_of(self.out_bf16)) as f64,
            flight: 128.0,
            group_bytes: SMEM_BYTES as f64,
        })
    }
}

/// RMSNorm and MRoPE heads over a QKV row slice.
pub struct MropeHead {
    pub src: T,
    pub norm_node: T,
    pub weight: T,
    pub coords: T,
    pub positions: usize,
    pub heads: usize,
    pub width: usize,
    pub src_stride4: u32,
    pub col_off4: u32,
    pub axes: u32,
    pub sections: [u32; 3],
    pub theta: f32,
    pub eps: f32,
    pub interleaved: bool,
    pub x_bf16: bool,
    pub w_bf16: bool,
    pub out_bf16: bool,
    /// `rope:bf16`: cosines and sines rounded to BF16.
    pub cos_bf16: bool,
}

fn peel_qkv_slice(
    tree: &Tree,
    orig: T,
    positions: usize,
    row_w: usize,
) -> Option<(T, usize, usize)> {
    tessera_lower::sites::peel_row_slice(tree, orig, positions, row_w, 4)
}

pub(crate) fn match_mrope_head(tree: &Tree, at: T) -> Option<MropeHead> {
    let sites::Stage {
        stage:
            Stage::Mrope {
                theta,
                sections,
                interleaved,
                pairs: Pairs::Halves,
            },
        x: norm_t,
        operand: Some((coords, op_len)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    if width == 0 || width > 256 || !width.is_multiple_of(8) || tree.root(norm_t) {
        return None;
    }
    let axes = *tree.node(coords).shape.last()?;
    if axes == 0 || !op_len.is_multiple_of(axes) {
        return None;
    }
    let positions = op_len / axes;
    if positions == 0 || !len.is_multiple_of(positions * width) {
        return None;
    }
    let heads = len / (positions * width);
    let norm_site: sites::Stage = tree.site(norm_t)?;
    let (eps, weighted) = norm_site.rms()?;
    if !weighted || norm_site.len != len || norm_site.width != width {
        return None;
    }
    let (weight, wlen) = norm_site.operand?;
    if wlen != width {
        return None;
    }
    let (src, stride, off) = peel_qkv_slice(tree, norm_site.x, positions, heads * width)?;
    let x_bf16 = is_bf16(tree.node(src).form)?;
    let w_bf16 = is_bf16(tree.node(weight).form)?;
    let out_bf16 = is_bf16(writable(tree.node(at).form))?;
    let target = tessera_lower::plan_target(tree, positions);
    Some(MropeHead {
        src,
        norm_node: norm_t,
        weight,
        coords,
        positions,
        heads,
        width,
        src_stride4: (stride / 4) as u32,
        col_off4: (off / 4) as u32,
        axes: axes as u32,
        sections,
        theta,
        eps,
        interleaved,
        x_bf16,
        w_bf16,
        out_bf16,
        cos_bf16: tree.knobs.at("rope", "bf16", &target) == Some(1),
    })
}

fn find_sibling_q(tree: &Tree, at: T, k: &MropeHead) -> Option<(T, MropeHead)> {
    for i in ((k.src.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(q) = match_mrope_head(tree, t) else {
            continue;
        };
        let same = q.src == k.src
            && q.coords == k.coords
            && q.positions == k.positions
            && q.width == k.width
            && q.src_stride4 == k.src_stride4
            && q.axes == k.axes
            && q.sections == k.sections
            && q.theta.to_bits() == k.theta.to_bits()
            && q.interleaved == k.interleaved
            && q.x_bf16 == k.x_bf16
            && q.out_bf16 == k.out_bf16;
        if !same {
            continue;
        }
        let used_between = ((t.0 + 1)..at.0)
            .map(T)
            .any(|u| tree.node(u).args.contains(&t));
        if !used_between {
            return Some((t, q));
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let cur = match_mrope_head(tree, at)?;
    let len = cur.positions * cur.heads * cur.width;
    let mut drafts = Vec::with_capacity(2);
    if let Some((q_t, q)) = find_sibling_q(tree, at, &cur) {
        let q_len = q.positions * q.heads * q.width;
        let pair = QkvNormMrope {
            positions: cur.positions,
            q_heads: cur.heads,
            k_heads: q.heads,
            width: cur.width,
            src_stride4: cur.src_stride4,
            q_off4: cur.col_off4,
            k_off4: q.col_off4,
            axes: cur.axes,
            sections: cur.sections,
            theta: cur.theta,
            eps_q: cur.eps,
            eps_k: q.eps,
            x_bf16: cur.x_bf16,
            wq_bf16: cur.w_bf16,
            wk_bf16: q.w_bf16,
            out_bf16: cur.out_bf16,
            interleaved: cur.interleaved,
            has_k: true,
            cos_bf16: cur.cos_bf16,
        };
        drafts.push(
            Draft::new(pair, [cur.src, cur.weight, q.weight, cur.coords], len)
                .also(q_t, q_len)
                .choice(0),
        );
    }
    let single = QkvNormMrope {
        positions: cur.positions,
        q_heads: cur.heads,
        k_heads: 0,
        width: cur.width,
        src_stride4: cur.src_stride4,
        q_off4: cur.col_off4,
        k_off4: 0,
        axes: cur.axes,
        sections: cur.sections,
        theta: cur.theta,
        eps_q: cur.eps,
        eps_k: 0.0,
        x_bf16: cur.x_bf16,
        wq_bf16: cur.w_bf16,
        wk_bf16: false,
        out_bf16: cur.out_bf16,
        interleaved: cur.interleaved,
        has_k: false,
        cos_bf16: cur.cos_bf16,
    };
    drafts.push(Draft::new(single, [cur.src, cur.weight, cur.coords], len).choice(1));
    Some(drafts)
}

opt_in!("cuda_qkv_norm_mrope");

cuda_rule!("cuda_qkv_norm_mrope", propose);
