//! Output role pinning and f32 preservation for masked top-k scores.

use crate::form::{F32_FORM, Load};
use crate::tree::Tree;
use crate::{Error, Pins, Site, Unsupported};
use std::collections::HashMap;
use tessera_graph::{Graph, Lower, Op, Output, Pin, Role, Select, Stage, View};

/// The pinned form for a float node or stage.
pub(super) fn pinned_form(
    pins: &Pins,
    op: &Op,
    stage: Option<&Stage>,
    role: Option<Role>,
    in_moe: bool,
) -> &'static dyn Load {
    if matches!(op, Op::Append(_)) {
        return pins.kept;
    }
    if let Some(role) = role {
        return role_form(role, pins);
    }
    let facts = stage.map(Stage::facts);
    if facts.is_some_and(|f| f.lower == Lower::Crossing) {
        return if pins.activations.name() == "bf16" {
            pins.activations
        } else {
            F32_FORM
        };
    }
    let routed = in_moe && pins.site_form(Site::Router).is_some();
    let pin = facts.map(|f| f.pin).filter(|p| *p != Pin::Plain);
    let site = match pin.unwrap_or(op.facts().pin) {
        Pin::Norm => Some(Site::Norm),
        Pin::Prob if routed => Some(Site::Router),
        Pin::Prob => Some(Site::Softmax),
        Pin::Residual if routed => Some(Site::Router),
        Pin::Residual => Some(Site::Residual),
        Pin::Router => Some(Site::Router),
        Pin::Attention => Some(Site::Attention),
        Pin::Matmul => Some(Site::Matmul),
        Pin::Plain if in_moe => Some(Site::Router),
        Pin::Plain => None,
    };
    site.and_then(|s| pins.site_form(s))
        .unwrap_or(pins.activations)
}

/// Checks that `sh`'s trailing axis meets `f`'s block alignment.
pub(super) fn check_align(node: usize, sh: &[usize], f: &'static dyn Load) -> Result<(), Error> {
    if !sh.last().is_none_or(|k| k.is_multiple_of(f.align())) {
        let (form, align) = (f.name(), f.align());
        return Err(Unsupported::Align { node, form, align }.into());
    }
    Ok(())
}

/// Whether `s` emits a stage node at `ranks`.
pub(super) fn emits_stage(s: &Stage, ranks: usize) -> bool {
    !matches!(s, Stage::OwnRows) && (ranks > 1 || s.facts().lower != Lower::Crossing)
}

/// Output storage form for `role` under `p`.
fn role_form(role: Role, p: &Pins) -> &'static dyn Load {
    match role {
        Role::Logits => p.site_form(Site::Logits).unwrap_or(p.outputs),
        _ => p.outputs,
    }
}

/// Scoped pins for graph node `id`, cached by label.
fn pins_for<'s, 'l>(
    id: usize,
    base: &'s Pins,
    labels: Option<&'l [String]>,
    spotted: &'s mut HashMap<&'l str, Pins>,
) -> &'s Pins {
    match labels {
        Some(l) => spotted
            .entry(l[id].as_str())
            .or_insert_with(|| base.at(&l[id])),
        None => base,
    }
}

/// Output role per graph node, propagated back through reshapes.
pub(super) fn output_roles<'l>(
    g: &Graph,
    entry: usize,
    base: &Pins,
    labels: Option<&'l [String]>,
    spotted: &mut HashMap<&'l str, Pins>,
) -> (Vec<Option<Role>>, Vec<bool>) {
    let (mut roles, mut clash) = (vec![None; g.nodes.len()], vec![false; g.nodes.len()]);
    for o in &g.entries[entry].outputs {
        if matches!(o.role, Role::Calib(_)) {
            continue;
        }
        let mut id = o.node.0 as usize;
        loop {
            let p = pins_for(id, base, labels, spotted);
            if roles[id].is_some_and(|r| role_form(r, p).name() != role_form(o.role, p).name()) {
                clash[id] = true;
            }
            roles[id] = (!clash[id]).then_some(o.role);
            let Op::View(View::Reshape(_)) = g.nodes[id].op else {
                break;
            };
            id = g.nodes[id].args[0].0 as usize;
        }
    }
    (roles, clash)
}

/// Masking stage whose scores feed top-k without narrow rounding.
fn mask_stage(s: &Stage) -> bool {
    matches!(s, Stage::Causal | Stage::Allow)
}

/// Copy-only row stage that preserves exact element values.
fn copy_stage(s: &Stage) -> bool {
    matches!(s, Stage::OwnRows | Stage::GatherRows | Stage::AllGather)
}

/// Scans `stages` backwards for a trailing mask/copy suffix.
fn scan_row(stages: &[Stage], ranks: usize) -> (Option<usize>, bool) {
    let (mut first_mask, mut blocked) = (None, false);
    for (j, s) in stages.iter().enumerate().rev() {
        if !emits_stage(s, ranks) || copy_stage(s) {
            continue;
        }
        if mask_stage(s) {
            first_mask = Some(j);
        } else {
            blocked = true;
            break;
        }
    }
    (first_mask, blocked)
}

/// Starting stage index per node kept in f32 for `Select::TopK`.
pub(super) fn masked_topk_f32(g: &Graph, live: &[bool], ranks: usize) -> Vec<Option<usize>> {
    let n = g.nodes.len();
    let mut feeds = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if live[i]
            && let Op::Select(Select::TopK { .. }) = node.op
            && let Some(a) = node.args.first()
        {
            feeds[a.0 as usize] = true;
        }
    }
    for i in (0..n).rev() {
        if !feeds[i] {
            continue;
        }
        let node = &g.nodes[i];
        match &node.op {
            Op::View(_) => {
                for a in &node.args {
                    feeds[a.0 as usize] = true;
                }
            }
            Op::Mask(_) | Op::Select(Select::Gather | Select::Take) => {
                feeds[node.args[0].0 as usize] = true;
            }
            Op::Row(r) if !scan_row(&r.0, ranks).1 => feeds[node.args[0].0 as usize] = true,
            _ => {}
        }
    }
    let mut keep = vec![None; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if !feeds[i] {
            continue;
        }
        keep[i] = match &node.op {
            Op::Mask(_) => Some(0),
            Op::View(_) => node
                .args
                .iter()
                .any(|a| keep[a.0 as usize].is_some())
                .then_some(0),
            Op::Select(Select::Gather | Select::Take) => {
                keep[node.args[0].0 as usize].is_some().then_some(0)
            }
            Op::Row(r) => {
                let (first_mask, blocked) = scan_row(&r.0, ranks);
                match !blocked && keep[node.args[0].0 as usize].is_some() {
                    true => Some(0),
                    false => first_mask,
                }
            }
            _ => None,
        };
    }
    keep
}

/// Desired output form, honoring per-output pins past f32 overrides.
pub(super) fn output_form(
    tree: &Tree,
    out: &Output,
    role_clash: &[bool],
    override_f32: &[Option<usize>],
    exact: &[bool],
    pins: (&Pins, Option<&[String]>, &HashMap<&str, Pins>),
) -> Result<&'static dyn Load, Error> {
    let (g, o) = (tree.g, out.node.0 as usize);
    let t = tree.at[o].expect("outputs are needed");
    let mut src = o;
    while matches!(g.nodes[src].op, Op::View(View::Reshape(_))) {
        src = g.nodes[src].args[0].0 as usize;
    }
    let skip = exact[src]
        || matches!(out.role, Role::Calib(_))
        || !g.nodes[o].ty.dtype.is_float()
        || matches!(
            g.nodes[src].op,
            Op::Weight(_) | Op::Input { .. } | Op::Append(_)
        )
        || (override_f32[src].is_none() && !role_clash[src]);
    if skip {
        return Ok(tree.node(t).form);
    }
    let p = pins.1.map_or(pins.0, |l| &pins.2[l[src].as_str()]);
    let form = role_form(out.role, p);
    check_align(o, &tree.node(t).shape, form)?;
    Ok(form)
}

/// Resolves quantized kept cache form for `int4` or `nvfp4`.
pub(super) fn kept_quant(
    plan: &super::own::MlaInt4Plan,
    k: u32,
    kept: &'static dyn Load,
) -> &'static dyn Load {
    let gqa_w = plan.gqa_kept.get(k as usize).copied().unwrap_or(0) as usize;
    if kept.name() == "nvfp4" {
        if gqa_w != 0 {
            crate::form::NVFP4_G16_FORM
        } else if plan.has_gqa_16 {
            crate::form::FP8_FORM
        } else {
            kept
        }
    } else {
        match plan.mla_kept.get(k as usize).copied().unwrap_or(0) as usize {
            tessera_mem::form::MLA_WIDTH => crate::form::INT4_FORM,
            tessera_mem::form::MLA_LATENT => crate::form::INT4_512_FORM,
            _ if gqa_w != 0 && gqa_w.is_multiple_of(32) => crate::form::INT4_G32_FORM,
            _ if plan.has_mla_kept || plan.has_gqa_32 => crate::form::FP8_FORM,
            _ => crate::form::INT4_FORM,
        }
    }
}

/// Whether `op` carries float elements unchanged without arithmetic.
fn exact_carry(op: &Op) -> bool {
    match op {
        Op::View(_) | Op::Select(tessera_graph::Select::Take | tessera_graph::Select::Gather) => {
            true
        }
        Op::Row(r) => {
            !r.0.is_empty()
                && r.0.iter().all(|s| {
                    matches!(
                        s,
                        tessera_graph::Stage::AllGather
                            | tessera_graph::Stage::GatherRows
                            | tessera_graph::Stage::OwnRows
                    )
                })
        }
        _ => false,
    }
}

/// Float nodes carrying integer round-trips that must stay f32.
pub(super) fn exact_f32(g: &Graph) -> Vec<bool> {
    let len = g.nodes.len();
    let mut fwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Cast(tessera_graph::DType::F32)
            && n.args
                .first()
                .is_some_and(|a| !g.nodes[a.0 as usize].ty.dtype.is_float())
        {
            fwd[i] = true;
            continue;
        }
        if !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        fwd[i] = match &n.op {
            Op::View(_) => n.args.iter().any(|a| fwd[a.0 as usize]),
            _ => n.args.first().is_some_and(|a| fwd[a.0 as usize]),
        };
    }
    let mut bwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate().rev() {
        if let Op::Cast(to) = n.op
            && !to.is_float()
            && let Some(a) = n.args.first()
        {
            bwd[a.0 as usize] = true;
            continue;
        }
        if !bwd[i] || !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        match &n.op {
            Op::View(_) => {
                for a in &n.args {
                    bwd[a.0 as usize] = true;
                }
            }
            _ => {
                if let Some(a) = n.args.first() {
                    bwd[a.0 as usize] = true;
                }
            }
        }
    }
    (0..len).map(|i| fwd[i] && bwd[i]).collect()
}

/// Nodes owned by `entry`, for append-only entries without outputs.
pub(super) fn entry_owned(g: &Graph, entry: usize) -> Vec<bool> {
    let mut owned = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        owned[i] = match n.op {
            Op::Input { entry: en, .. } => en as usize == entry,
            _ => n.args.iter().any(|a| owned[a.0 as usize]),
        };
    }
    owned
}
