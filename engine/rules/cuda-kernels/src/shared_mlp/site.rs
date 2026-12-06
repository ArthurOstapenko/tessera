//! Pattern matchers for SiTU gate+up and unscaled down+residual sites.

use crate::kit::form_bf16;
use tessera_graph::{Act, Op, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{T, Term, Tree};

use super::{MAX_SITU_M, WeightKind, check_situ_bounds};

pub(super) struct SituSite {
    pub x: T,
    pub w_gate: T,
    pub w_up: T,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub kind: WeightKind,
    /// Bits: 0=x, 1=y, 2=gate, 3=up, 4=half bf16, 5=split half.
    pub io_flags: u32,
    pub g_inv: f32,
    pub g_half: f32,
    pub u_inv: f32,
    pub u_cap: f32,
    pub form: &'static dyn Stored,
}

pub(super) struct DownAddSite {
    pub x: T,
    pub w: T,
    pub res: T,
    pub n: usize,
    pub k: usize,
    pub io_flags: u32,
    pub form: &'static dyn Stored,
}

/// Matches `cap * tanh(x * inv)` where `cap * inv ~= 1.0`.
fn match_softcap(tree: &Tree, at: T) -> Option<(T, f32, f32)> {
    form_bf16(tree.node(at).form)?;
    let Term::Stage(Stage::Scale(cap)) = tree.node(at).term else {
        return None;
    };
    let tanh_t = *tree.node(at).args.first()?;
    let &[in_scale] = tree.inner(tanh_t, &Term::Stage(Stage::Act(Act::Tanh)))? else {
        return None;
    };
    form_bf16(tree.node(tanh_t).form)?;
    form_bf16(tree.node(in_scale).form)?;
    if tree.root(in_scale) {
        return None;
    }
    let Term::Stage(Stage::Scale(inv)) = tree.node(in_scale).term else {
        return None;
    };
    let ok = cap > 0.0 && cap.is_finite() && inv.is_finite() && (inv * cap - 1.0).abs() <= 1e-5;
    ok.then(|| (tree.node(in_scale).args[0], inv, cap))
}

/// Matches `half = (0.5 * beta) * tanh(gate / beta)`.
fn match_situ_half(tree: &Tree, at: T) -> Option<(T, f32, f32, bool, bool)> {
    let half_bf16 = form_bf16(tree.node(at).form)?;
    let Term::Stage(Stage::Scale(s)) = tree.node(at).term else {
        return None;
    };
    let prev = *tree.node(at).args.first()?;
    if s == 0.5
        && !tree.root(prev)
        && let Some((src, inv, cap)) = match_softcap(tree, prev)
    {
        return Some((src, inv, cap, true, half_bf16));
    }
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let &[in_scale] = tree.inner(prev, &Term::Stage(Stage::Act(Act::Tanh)))? else {
        return None;
    };
    form_bf16(tree.node(prev).form)?;
    form_bf16(tree.node(in_scale).form)?;
    if tree.root(in_scale) {
        return None;
    }
    let Term::Stage(Stage::Scale(inv)) = tree.node(in_scale).term else {
        return None;
    };
    if !inv.is_finite() || (s * inv - 0.5).abs() > 1e-5 {
        return None;
    }
    Some((tree.node(in_scale).args[0], inv, s, false, half_bf16))
}

/// Matches `half + half * tanh(0.5 * gate)`.
fn match_situ_gate(tree: &Tree, at: T) -> Option<(T, f32, f32, bool, bool)> {
    if tree.root(at) {
        return None;
    }
    let node = tree.node(at);
    form_bf16(node.form)?;
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    let mul = Term::Stage(Stage::Mul);
    let tanh = Term::Stage(Stage::Act(Act::Tanh));
    for (half, swung) in [(a, b), (b, a)] {
        let Some(&[m0, m1]) = tree.inner(swung, &mul) else {
            continue;
        };
        if form_bf16(tree.node(swung).form).is_none() {
            continue;
        }
        for (h_arg, t_arg) in [(m0, m1), (m1, m0)] {
            if h_arg != half {
                continue;
            }
            let Some(&[half_in]) = tree.inner(t_arg, &tanh) else {
                continue;
            };
            if form_bf16(tree.node(t_arg).form).is_none()
                || form_bf16(tree.node(half_in).form).is_none()
                || tree.root(half_in)
            {
                continue;
            }
            let Term::Stage(Stage::Scale(s)) = tree.node(half_in).term else {
                continue;
            };
            if s != 0.5 {
                continue;
            }
            let gate = tree.node(half_in).args[0];
            if let Some((g2, inv, g_half, split, half_bf16)) = match_situ_half(tree, half)
                && g2 == gate
            {
                return Some((gate, inv, g_half, split, half_bf16));
            }
        }
    }
    None
}

/// Matches softcapped or direct `up` matmul.
fn match_situ_up(tree: &Tree, at: T) -> Option<(T, f32, f32)> {
    if tree.root(at) {
        return None;
    }
    let node = tree.node(at);
    form_bf16(node.form)?;
    if node.term == Term::Op(Op::Matmul) {
        return Some((at, 0.0, 0.0));
    }
    let (up_mat, inv, cap) = match_softcap(tree, at)?;
    if tree.root(up_mat) || tree.node(up_mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    form_bf16(tree.node(up_mat).form)?;
    Some((up_mat, inv, cap))
}

pub(super) struct DualMats {
    pub x: T,
    pub w_gate: T,
    pub w_up: T,
    pub n: usize,
    pub k: usize,
    pub kind: WeightKind,
    pub x_bf16: bool,
    pub gate_bf16: bool,
    pub up_bf16: bool,
    pub form: &'static dyn Stored,
}

/// Validates paired `gate`/`up` matmuls sharing input `x` and weight shape.
pub(super) fn match_dual_mats(tree: &Tree, gate_t: T, up_t: T) -> Option<DualMats> {
    let g_node = tree.node(gate_t);
    let u_node = tree.node(up_t);
    if g_node.term != Term::Op(Op::Matmul) || u_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let gate_bf16 = form_bf16(g_node.form)?;
    let up_bf16 = form_bf16(u_node.form)?;
    let [x_g, w_gate] = g_node.args[..] else {
        return None;
    };
    let [x_u, w_up] = u_node.args[..] else {
        return None;
    };
    if x_g != x_u || !tree.leaf(w_gate) || !tree.leaf(w_up) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x_g).form)?;
    let wg_node = tree.node(w_gate);
    let wu_node = tree.node(w_up);
    let [n, k] = wg_node.shape[..] else {
        return None;
    };
    if wu_node.shape != wg_node.shape || wg_node.form.name() != wu_node.form.name() {
        return None;
    }
    let kind = WeightKind::from_form(wg_node.form)?;
    Some(DualMats {
        x: x_g,
        w_gate,
        w_up,
        n,
        k,
        kind,
        x_bf16,
        gate_bf16,
        up_bf16,
        form: wg_node.form,
    })
}

/// Matches fused SiTU `gate` + `up` site at `at`.
pub(super) fn match_situ(tree: &Tree, at: T, max_rows: usize) -> Option<SituSite> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let y_bf16 = form_bf16(node.form)?;
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    let cap_m = max_rows.min(MAX_SITU_M);
    for (g_branch, u_branch) in [(a, b), (b, a)] {
        let Some((gate_t, g_inv, g_half, split_half, half_bf16)) = match_situ_gate(tree, g_branch)
        else {
            continue;
        };
        let Some((up_t, u_inv, u_cap)) = match_situ_up(tree, u_branch) else {
            continue;
        };
        let Some(dm) = match_dual_mats(tree, gate_t, up_t) else {
            continue;
        };
        if tree.node(dm.x).shape.last() != Some(&dm.k) || node.shape.last() != Some(&dm.n) {
            continue;
        }
        let x_elems = tree.elements(dm.x);
        if dm.k == 0 || !x_elems.is_multiple_of(dm.k) {
            continue;
        }
        let m = x_elems / dm.k;
        if m == 0 || m > cap_m || tree.elements(at) != m * dm.n {
            continue;
        }
        check_situ_bounds(dm.kind, m, dm.n, dm.k)?;
        let up_cap_bf16 =
            u_cap > 0.0 && g_branch == a && form_bf16(tree.node(u_branch).form) == Some(true);
        let gate_out_bf16 =
            u_cap > 0.0 && u_branch == a && form_bf16(tree.node(g_branch).form) == Some(true);
        let io_flags = u32::from(dm.x_bf16)
            | (u32::from(y_bf16) << 1)
            | (u32::from(dm.gate_bf16) << 2)
            | (u32::from(dm.up_bf16) << 3)
            | (u32::from(half_bf16) << 4)
            | (u32::from(split_half) << 5)
            | (u32::from(up_cap_bf16) << 6)
            | (u32::from(gate_out_bf16) << 7);
        return Some(SituSite {
            x: dm.x,
            w_gate: dm.w_gate,
            w_up: dm.w_up,
            m,
            n: dm.n,
            k: dm.k,
            kind: dm.kind,
            io_flags,
            g_inv,
            g_half,
            u_inv,
            u_cap,
            form: dm.form,
        });
    }
    None
}

/// Matches unscaled single-row SiTU-fed `Add(Matmul, residual)` choices at `at`.
pub(super) fn match_down_adds(tree: &Tree, at: T) -> Vec<DownAddSite> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return Vec::new();
    }
    let Some(y_bf16) = form_bf16(node.form) else {
        return Vec::new();
    };
    let [a, b] = node.args[..] else {
        return Vec::new();
    };
    if a == b {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (mat_t, res_t) in [(a, b), (b, a)] {
        if tree.root(mat_t) {
            continue;
        }
        let mat_node = tree.node(mat_t);
        if mat_node.term != Term::Op(Op::Matmul) {
            continue;
        }
        let Some(mid_bf16) = form_bf16(mat_node.form) else {
            continue;
        };
        let Some(res_bf16) = form_bf16(tree.node(res_t).form) else {
            continue;
        };
        if tree.node(res_t).shape != node.shape {
            continue;
        }
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) || match_situ(tree, x, 1).is_none() {
            continue;
        }
        let Some(x_bf16) = form_bf16(tree.node(x).form) else {
            continue;
        };
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if tree.elements(x) != k || tree.elements(res_t) != n || tree.elements(at) != n {
            continue;
        }
        if w_node.form.name() != "mxfp8" {
            continue;
        }
        if check_situ_bounds(WeightKind::Mxfp8, 1, n, k).is_none() {
            continue;
        }
        let io_flags = u32::from(x_bf16)
            | (u32::from(y_bf16) << 1)
            | (u32::from(res_bf16) << 2)
            | (u32::from(mid_bf16) << 3);
        out.push(DownAddSite {
            x,
            w,
            res: res_t,
            n,
            k,
            io_flags,
            form: w_node.form,
        });
    }
    out
}
