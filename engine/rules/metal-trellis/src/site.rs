//! Dense trellis site matching.

use crate::trellis_metal::{EPI_BIAS, EPI_GELU, EPI_GELU_TANH};
use tessera_graph::{Act, Stage};
use tessera_linear::Dense;
use tessera_linear::io::BLOCK;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Unscaled;
use tessera_lower::{Read, T, Term, Tree};
use tessera_mem::trellis::parse_form_half;

#[derive(Clone, Copy)]
pub(crate) struct MetalSite {
    pub(crate) shape: [usize; 3],
    pub(crate) bits: u32,
    pub(crate) book: u32,
    pub(crate) form: &'static dyn Stored,
    pub(crate) xw: [T; 2],
    pub(crate) turn: [Option<T>; 2],
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) bias_bf16: bool,
    pub(crate) epi: u32,
    pub(crate) bias: Option<T>,
}

/// Gated activation fused into turn-in or split-K reduce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum GatedAct {
    GeluTanh,
    Silu,
    Sigmoid,
    ClampedSilu(f32),
}

impl GatedAct {
    pub(crate) fn code(self) -> u32 {
        match self {
            Self::GeluTanh => 0,
            Self::Silu => 1,
            Self::Sigmoid | Self::ClampedSilu(_) => 2,
        }
    }

    pub(crate) fn cap(self) -> f32 {
        match self {
            Self::ClampedSilu(c) => c,
            _ => 0.0,
        }
    }

    pub(crate) fn cap_bits(self) -> u32 {
        self.cap().to_bits()
    }
}

fn match_clamp(tree: &Tree, at: T) -> Option<(T, f32)> {
    if tree.root(at) {
        return None;
    }
    let outer = tree.node(at);
    let inner_n = *outer.args.first()?;
    if tree.root(inner_n) {
        return None;
    }
    let (hi, lo) = match (outer.term.clone(), tree.node(inner_n).term.clone()) {
        (Term::Stage(Stage::Max(lo)), Term::Stage(Stage::Min(hi)))
        | (Term::Stage(Stage::Min(hi)), Term::Stage(Stage::Max(lo))) => (hi, lo),
        _ => return None,
    };
    if !(hi > 0.0 && hi.is_finite()) || (lo + hi).abs() > 1e-5 {
        return None;
    }
    Some((*tree.node(inner_n).args.first()?, hi))
}

/// Matches unshared GeGLU, SwiGLU, Sigmoid, or clamped SwiGLU feeding `x`.
pub(crate) fn find_gated(tree: &Tree, x: T) -> Option<([T; 2], [bool; 2], GatedAct)> {
    let &[a, b] = tree.inner(x, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let shape = &tree.node(x).shape;
    let check = |g: T, u: T, act: GatedAct| {
        if &tree.node(g).shape != shape || &tree.node(u).shape != shape {
            return None;
        }
        let g_bf16 = bf16_flag(tree.node(g).form.name())?;
        let u_bf16 = bf16_flag(tree.node(u).form.name())?;
        Some(([g, u], [g_bf16, u_bf16], act))
    };
    let gelu = Term::Stage(Stage::Act(Act::GeluTanh));
    let silu = Term::Stage(Stage::Act(Act::Silu));
    let sigmoid = Term::Stage(Stage::Act(Act::Sigmoid));
    for (g_node, u_node) in [(a, b), (b, a)] {
        if let Some(&[gate]) = tree.inner(g_node, &gelu)
            && let Some(hit) = check(gate, u_node, GatedAct::GeluTanh)
        {
            return Some(hit);
        }
        if let Some(&[gate]) = tree.inner(g_node, &sigmoid)
            && let Some(hit) = check(gate, u_node, GatedAct::Sigmoid)
        {
            return Some(hit);
        }
        if let Some(&[g_in]) = tree.inner(g_node, &silu) {
            if !tree.root(g_in)
                && let Term::Stage(Stage::Min(cap)) = tree.node(g_in).term
                && cap > 0.0
                && cap.is_finite()
                && let Some(&gate) = tree.node(g_in).args.first()
                && let Some((up, u_cap)) = match_clamp(tree, u_node)
                && (u_cap - cap).abs() <= 1e-5
                && let Some(hit) = check(gate, up, GatedAct::ClampedSilu(cap))
            {
                return Some(hit);
            }
            if let Some(hit) = check(g_in, u_node, GatedAct::Silu) {
                return Some(hit);
            }
        }
    }
    None
}

pub(crate) type GatedFlags = ([bool; 2], GatedAct);
pub(crate) type TurnInReads = (Vec<Read>, Vec<Read>, Option<GatedFlags>);

/// Input read lists for plain or gated turn-in.
pub(crate) fn turn_in_reads(
    x: T,
    suh: Option<T>,
    gated: Option<([T; 2], [bool; 2], GatedAct)>,
) -> TurnInReads {
    let plain: Vec<Read> = [Some(x), suh]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    match gated {
        Some(([g, u], fl, act)) => {
            let fused = [Some(g), Some(u), suh]
                .into_iter()
                .flatten()
                .map(Read::Node)
                .collect();
            (plain, fused, Some((fl, act)))
        }
        None => (plain.clone(), plain, None),
    }
}

/// The f32 or bf16 form name.
pub(crate) fn io(bf16: bool) -> &'static str {
    if bf16 { "bf16" } else { "f32" }
}

pub(crate) fn bf16_flag(name: &str) -> Option<bool> {
    [false, true].into_iter().find(|&b| io(b) == name)
}

/// Matches `Hadamard(Matmul(Hadamard(Mul(x, suh)), w))` without trailing `svh`.
pub(crate) fn find_unscaled(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    let Unscaled { x, w, suh, block } = tree.site::<Unscaled>(at)?;
    let form = tree.node(w).form;
    if block != BLOCK as u32 || !form.name().starts_with("trellis") {
        return None;
    }
    let Some(mid_bf16) = bf16_flag(tree.node(at).form.name()) else {
        return Some(Err(format!("output form {}", tree.node(at).form.name())));
    };
    let Some((bits, book)) = parse_form_half(form.name()) else {
        return Some(Err(format!("unsupported trellis form {}", form.name())));
    };
    let [n, k] = tree.node(w).shape[..] else {
        return Some(Err("trellis weight is not 2D".into()));
    };
    if !tree.leaf(w) {
        return Some(Err("trellis weight is not a direct leaf".into()));
    }
    if !n.is_multiple_of(BLOCK) || !k.is_multiple_of(BLOCK) {
        return Some(Err(format!("shape {n}x{k} must divide by {BLOCK}")));
    }
    let Some(x_bf16) = bf16_flag(tree.node(x).form.name()) else {
        return Some(Err(format!("input form {}", tree.node(x).form.name())));
    };
    let m = tree.elements(x) / k;
    if m == 0 {
        return Some(Err("m=0".into()));
    }
    if tree.elements(suh) != k || tree.node(suh).form.name() != "f32" {
        return Some(Err("rotation scale mismatch".into()));
    }
    let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
    Some(Ok(MetalSite {
        shape: [m, n, k],
        bits,
        book,
        form,
        xw: [x, w],
        turn: [Some(suh), None],
        x_bf16,
        y_bf16: out_bf16.unwrap_or(mid_bf16),
        bias_bf16,
        epi,
        bias: bias_t,
    }))
}

fn find_base(
    tree: &Tree,
    at: T,
    epi: u32,
    bias: Option<(T, bool)>,
    out_bf16: Option<bool>,
) -> Option<Result<MetalSite, String>> {
    if let Some(res) = Dense::find_half(tree, at, BLOCK, true) {
        return Some(res.map(|d| {
            let (bias_t, bias_bf16) = bias.map_or((None, false), |(t, b)| (Some(t), b));
            MetalSite {
                shape: [d.m, d.n, d.k],
                bits: d.k2,
                book: d.book,
                form: d.form,
                xw: [d.x, d.w],
                turn: d.turn.map_or([None, None], |[u, v]| [Some(u), Some(v)]),
                x_bf16: d.x_bf16,
                y_bf16: out_bf16.unwrap_or(d.y_bf16),
                bias_bf16,
                epi,
                bias: bias_t,
            }
        }));
    }
    find_unscaled(tree, at, epi, bias, out_bf16)
}

fn find_add(tree: &Tree, add: T, act: u32, out_bf16: bool) -> Option<MetalSite> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || bf16_flag(node.form.name()).is_none() {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, bias) in [(a, b), (b, a)] {
        let bn = tree.node(bias);
        let Some(b_bf16) = bf16_flag(bn.form.name()) else {
            continue;
        };
        let ok = mm != bias
            && !tree.root(mm)
            && tree.node(mm).shape == node.shape
            && bn.shape != node.shape
            && tree.elements(bias) == n
            && bn.shape.last() == Some(&n);
        if ok
            && let Some(Ok(s)) = find_base(
                tree,
                mm,
                act | EPI_BIAS,
                Some((bias, b_bf16)),
                Some(out_bf16),
            )
        {
            return Some(s);
        }
    }
    None
}

fn find_epi(tree: &Tree, at: T) -> Option<MetalSite> {
    let node = tree.node(at);
    let out_bf16 = bf16_flag(node.form.name())?;
    let bits = match node.term {
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Add) => return find_add(tree, at, 0, out_bf16),
        _ => return None,
    };
    let inner = *node.args.first()?;
    if tree.root(inner) {
        return None;
    }
    find_add(tree, inner, bits, out_bf16)
        .or_else(|| find_base(tree, inner, bits, None, Some(out_bf16))?.ok())
}

pub(crate) fn find_site(tree: &Tree, at: T) -> Option<Result<MetalSite, String>> {
    find_base(tree, at, 0, None, None).or_else(|| find_epi(tree, at).map(Ok))
}
