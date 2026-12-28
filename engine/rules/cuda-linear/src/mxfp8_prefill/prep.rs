//! Fused TMA-swizzled MXFP8 prefill prep: SwiGLU and prep chains.

use super::{
    CudaMxfp8Prep, PrefillSite, epi_supported, pick_site, pre_len, split_red_draft, ws128,
};
use tessera_device::form_bf16;
use tessera_graph::{Act, Stage};
use tessera_linear::{io::PrepSpec, match_mm_site};
use tessera_lower::{Draft, Read, T, Term, Tree};

fn match_clamp(tree: &Tree, t: T, lim: f32) -> Option<T> {
    let inner = (!tree.root(t)).then(|| tree.node(t).args[0])?;
    let ok = !tree.root(inner)
        && matches!(
            (&tree.node(t).term, &tree.node(inner).term),
            (Term::Stage(Stage::Max(lo)), Term::Stage(Stage::Min(hi)))
                | (Term::Stage(Stage::Min(hi)), Term::Stage(Stage::Max(lo)))
                if *lo == -lim && *hi == lim
        );
    ok.then_some(tree.node(inner).args[0])
}

fn match_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> Option<(T, T, bool, f32)> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let elems = m.checked_mul(k)?;
    for (g_silu, u_val) in [(a, b), (b, a)] {
        let Some(&[g_in]) = tree.inner(g_silu, &Term::Stage(Stage::Act(Act::Silu))) else {
            continue;
        };
        let (gate, up, lim) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(lim)) if !tree.root(g_in) && lim.is_finite() && lim > 0.0 => {
                let Some(up) = match_clamp(tree, u_val, lim) else {
                    continue;
                };
                (tree.node(g_in).args[0], up, lim)
            }
            _ => (g_in, u_val, 0.0f32),
        };
        let same_sz = tree.elements(gate) == elems
            && tree.elements(up) == elems
            && tree.node(gate).shape == tree.node(up).shape;
        if let (true, Some(g_bf), Some(u_bf)) = (
            same_sz,
            form_bf16(tree.node(gate).form),
            form_bf16(tree.node(up).form),
        ) && g_bf == u_bf
        {
            return Some((gate, up, g_bf, lim));
        }
    }
    None
}

/// Reports whether `x` matches a fusible SwiGLU producer.
pub(super) fn has_swiglu(tree: &Tree, x: T, m: usize, k: usize) -> bool {
    match_swiglu(tree, x, m, k).is_some()
}

/// Fuses upstream SwiGLU into the TMA-swizzled MXFP8 prep launch.
pub(super) fn swiglu_draft(tree: &Tree, s: &PrefillSite) -> Option<Draft> {
    let (gate, up, x_bf16, limit) = match_swiglu(tree, s.b.x, s.b.m, s.b.k)?;
    let (m, k, evict) = (s.b.m, s.b.k, s.evict);
    let spec = PrepSpec {
        m,
        k,
        x_bf16,
        evict,
        min_blocks: s.prep_blk.min_blocks,
    };
    let kernel = CudaMxfp8Prep {
        spec,
        quads: s.prep_blk.quads,
        flat: 3,
        limit: limit.to_bits(),
    };
    Some(Draft::new(
        kernel,
        [Read::Node(gate), Read::Node(up)],
        pre_len(m, k),
    ))
}

/// Fused TMA-swizzled prep chain paired with MXFP8 prefill matmul.
pub fn fused_prep_mm(
    tree: &Tree,
    at: T,
    make_prep: impl Fn(T, usize, usize) -> Option<Vec<Draft>>,
) -> Option<Vec<Draft>> {
    let mut out = Vec::new();
    let mut choices = 0usize;
    let mut add = |big: bool, pick: fn(&Tree, T) -> Option<PrefillSite>| -> Option<()> {
        let Some((mut s, epi)) = match_mm_site(tree, at, pick) else {
            return Some(());
        };
        if !epi_supported(tree, at, s.mat, &epi) {
            return Some(());
        }
        let preps = make_prep(s.b.x, s.b.m, s.b.k)?;
        let p = preps.len().checked_sub(1)?;
        s.inline_x = false;
        let mut emit = |ks: usize, preps: Vec<Draft>| {
            let c = choices;
            choices += 1;
            let eo = (ks == 1).then_some(&epi);
            let mut rd = vec![Read::Draft(p), Read::Node(s.b.w)];
            if ks == 1 {
                rd.extend(epi.other.into_iter().chain(epi.bias2).map(Read::Node));
            }
            let mm = ws128::mm_draft(&s, big, ks, eo, rd);
            out.extend(preps.into_iter().chain([mm]).map(|d| d.choice(c)));
            if ks > 1 {
                let st = [ks, s.strip[1]];
                let r = split_red_draft(true, s.b.m, s.b.n, st, &epi, p + 1, s.red_blk);
                out.push(r.choice(c));
            }
        };
        if s.ks > 1 {
            emit(1, preps.clone());
        }
        emit(s.ks, preps);
        Some(())
    };
    add(false, |tr, m| pick_site(tr, m, false))?;
    add(true, |tr, m| pick_site(tr, m, true))?;
    (!out.is_empty()).then_some(out)
}
