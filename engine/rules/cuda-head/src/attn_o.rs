//! The `o` GEMM over packed attention and its QKV rows.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::cuda_rule;
use tessera_graph::{Op, View};
use tessera_linear::io::{mxfp8_weight, tile_weight};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::{Compute, Draft, T, Term, Tree, sites};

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
        sites::peel_row_slice(tree, site.v, a.queries, a.kv_heads * 256, 8)?;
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
    Some(QkvRope {
        q,
        k,
        src_stride: v_stride,
        v_off,
    })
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
