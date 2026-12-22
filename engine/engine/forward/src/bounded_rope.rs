//! Rotary geometry extraction and dataflow position provenance for bounded KV.

use crate::bounded_kv::{RopeSpec, cfg_err, fixed_dim};
use std::collections::HashSet;
use tessera_graph::{Graph, NodeId, Op, Role, Stage, VerifyError, View};

#[derive(Clone, Copy)]
pub(crate) struct FoundRope {
    pub(crate) node: NodeId,
    pub(crate) spec: RopeSpec,
}

/// Walks back from `start` to locate rotary stage and offset.
pub(crate) fn find_rope(g: &Graph, start: NodeId) -> Result<Option<FoundRope>, VerifyError> {
    let (mut visited, mut hits) = (HashSet::new(), Vec::new());
    walk_rope(g, start, 0, &mut visited, &mut hits)?;
    if hits.len() > 1 {
        return Err(cfg_err(
            "bounded kv: multiple rotary stages on one path".into(),
        ));
    }
    Ok(hits.pop())
}

fn same_last_dim(g: &Graph, a: NodeId, b: NodeId) -> bool {
    let (Some(da), Some(db)) = (g.node(a).ty.shape.0.last(), g.node(b).ty.shape.0.last()) else {
        return false;
    };
    da == db
        || fixed_dim(g, da)
            .ok()
            .is_some_and(|va| fixed_dim(g, db).ok() == Some(va))
}

fn keeps_rope_stage(stage: &Stage) -> bool {
    matches!(
        stage,
        Stage::Scale(_) | Stage::LogScale { .. } | Stage::Rms { .. } | Stage::L2Clip { .. }
    )
}

/// True when `parent`'s `arg_pos` preserves rotary last-axis geometry.
fn rope_pass_edge(g: &Graph, parent: NodeId, arg_pos: usize) -> bool {
    let node = g.node(parent);
    match &node.op {
        Op::View(View::Concat) => {
            arg_pos == 0
                || (arg_pos == 1
                    && node
                        .args
                        .first()
                        .and_then(|&left| g.node(left).ty.shape.0.last())
                        .and_then(|d| fixed_dim(g, d).ok())
                        .is_some_and(|w| w > 0))
        }
        Op::View(View::Reshape(_)) => {
            arg_pos == 0
                && node
                    .args
                    .first()
                    .is_some_and(|&c| same_last_dim(g, c, parent))
        }
        Op::View(View::Permute(perm)) => {
            arg_pos == 0 && !perm.is_empty() && perm.last() == Some(&(perm.len() as u32 - 1))
        }
        Op::View(View::Slice { axis, .. } | View::Expand { axis, .. }) => {
            arg_pos == 0 && (*axis as usize) + 1 < node.ty.shape.0.len()
        }
        Op::Cast(_) => arg_pos == 0,
        Op::Row(row) => arg_pos == 0 && row.0.iter().all(keeps_rope_stage),
        _ => false,
    }
}

fn is_rope_pos_input(g: &Graph, id: NodeId) -> bool {
    matches!(
        g.node(id).op,
        Op::Input { entry, port }
            if g.entries[entry as usize].inputs[port as usize].role == Role::Positions
    )
}

fn is_mrope_input(g: &Graph, id: NodeId) -> bool {
    matches!(
        g.node(id).op,
        Op::Input { entry, port }
            if g.entries[entry as usize].inputs[port as usize].role == Role::Mrope
    )
}

fn walk_rope(
    g: &Graph,
    id: NodeId,
    offset: usize,
    visited: &mut HashSet<(NodeId, usize)>,
    hits: &mut Vec<FoundRope>,
) -> Result<(), VerifyError> {
    if !visited.insert((id, offset)) {
        return Ok(());
    }
    let node = g.node(id);
    match &node.op {
        Op::Row(row) => {
            let mut stage_args = Vec::with_capacity(row.0.len());
            let mut next_arg = 1usize;
            for stage in &row.0 {
                stage_args.push(next_arg);
                next_arg += stage.operands();
            }
            let mut saw_rope = false;
            for (stage, stage_arg) in row.0.iter().zip(stage_args).rev() {
                let (theta, pairs, turned, mrope) = match *stage {
                    Stage::Rope {
                        theta,
                        pairs,
                        turned,
                    } => {
                        if !node
                            .args
                            .get(stage_arg)
                            .is_some_and(|&a| is_rope_pos_input(g, a))
                        {
                            return Err(cfg_err(
                                "bounded kv: rotary stage requires Positions input".into(),
                            ));
                        }
                        (theta, pairs, turned, None)
                    }
                    Stage::Mrope {
                        theta,
                        sections,
                        interleaved,
                        pairs,
                    } => {
                        if !node
                            .args
                            .get(stage_arg)
                            .is_some_and(|&a| is_mrope_input(g, a))
                        {
                            return Err(cfg_err(
                                "bounded kv: mrope stage requires Mrope input".into(),
                            ));
                        }
                        (theta, pairs, None, Some((sections, interleaved)))
                    }
                    _ if saw_rope || keeps_rope_stage(stage) => continue,
                    _ => return Ok(()),
                };
                saw_rope = true;
                let last = node
                    .ty
                    .shape
                    .0
                    .last()
                    .ok_or_else(|| cfg_err("zero rank".into()))?;
                let width = fixed_dim(g, last)?;
                let half = width / 2;
                let turned = turned.map_or(half, |t| (t as usize).min(half));
                let spec = RopeSpec {
                    offset,
                    width,
                    turned,
                    theta,
                    pairs,
                    mrope,
                };
                hits.push(FoundRope { node: id, spec });
            }
            if let Some(&a) = node.args.first() {
                walk_rope(g, a, offset, visited, hits)?;
            }
            Ok(())
        }
        Op::View(View::Concat) => {
            let (left, right) = (node.args[0], node.args[1]);
            walk_rope(g, left, offset, visited, hits)?;
            let left_w = g
                .node(left)
                .ty
                .shape
                .0
                .last()
                .and_then(|d| fixed_dim(g, d).ok())
                .filter(|&w| w > 0);
            let before = hits.len();
            if let Some(w) = left_w {
                walk_rope(g, right, offset + w, visited, hits)?;
            } else {
                walk_rope(g, right, offset, &mut HashSet::new(), hits)?;
                if hits.len() > before {
                    return Err(cfg_err("bounded kv: non-fixed concat offset".into()));
                }
            }
            Ok(())
        }
        _ if rope_pass_edge(g, id, 0) => {
            if let Some(&a) = node.args.first() {
                walk_rope(g, a, offset, visited, hits)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// True when `id` is a position input port.
fn is_pos_input(g: &Graph, id: NodeId) -> bool {
    matches!(
        g.node(id).op,
        Op::Input { entry, port }
            if matches!(
                g.entries[entry as usize].inputs[port as usize].role,
                Role::Positions | Role::RopePositions | Role::Mrope
            )
    )
}

fn is_step_mixer(op: &Op) -> bool {
    op.keeps()
        || matches!(op, Op::Attend(a) if a.ragged)
        || matches!(op, Op::DualAttend(d) if d.ragged)
}

/// Dataflow tags `(pure_hca_post, has_other_data)` per graph node.
pub(crate) fn hca_flags(g: &Graph) -> (Vec<bool>, Vec<bool>) {
    let n = g.nodes.len();
    let (mut has_hca, mut has_other) = (vec![false; n], vec![false; n]);
    for (i, node) in g.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        let is_hca = matches!(node.op, Op::Hca(h) if h.state.is_some());
        has_hca[i] = is_hca || node.args.iter().any(|a| has_hca[a.0 as usize]);
        has_other[i] = match &node.op {
            Op::Weight(_) => false,
            Op::Input { .. } => !is_pos_input(g, id),
            Op::Hca(h) if h.state.is_some() => false,
            op if is_step_mixer(op) => true,
            _ => node.args.iter().any(|a| has_other[a.0 as usize]),
        };
    }
    let pure_hca_post = has_hca
        .into_iter()
        .zip(&has_other)
        .map(|(h, &o)| h && !o)
        .collect();
    (pure_hca_post, has_other)
}

/// True when `start` reads positions outside the paired rotary stage.
pub(crate) fn has_unsupported_pos(
    g: &Graph,
    start: NodeId,
    allowed_rope: Option<NodeId>,
    allow_log_scale: bool,
    (pure_hca_post, has_other_data): &(Vec<bool>, Vec<bool>),
) -> bool {
    let mut visited = vec![0u8; g.nodes.len()];
    let mut stack = vec![(start, false, true)];
    while let Some((id, past_proj, on_rope_path)) = stack.pop() {
        let idx = id.0 as usize;
        let bit = 1u8 << (u8::from(past_proj) | (u8::from(on_rope_path) << 1));
        if visited[idx] & bit != 0 {
            continue;
        }
        visited[idx] |= bit;
        if past_proj && pure_hca_post[idx] && allowed_rope != Some(id) {
            continue;
        }
        let node = g.node(id);
        match &node.op {
            Op::Input { .. } if is_pos_input(g, id) => return true,
            Op::Input { .. } | Op::Weight(_) => {}
            op if is_step_mixer(op) => {}
            Op::Matmul => {
                let next = past_proj
                    || node
                        .args
                        .first()
                        .is_some_and(|a| has_other_data[a.0 as usize]);
                for &a in &node.args {
                    stack.push((a, next, false));
                }
            }
            Op::Row(row) => {
                let data_on_path = if allowed_rope == Some(id) {
                    false
                } else {
                    on_rope_path && row.0.iter().all(keeps_rope_stage)
                };
                stack.push((node.args[0], past_proj, data_on_path));
                let mut arg_idx = 1usize;
                for stage in &row.0 {
                    let n = stage.operands();
                    if n == 0 {
                        continue;
                    }
                    let a0 = node.args[arg_idx];
                    let exempt = match stage {
                        Stage::Rope { .. } => {
                            on_rope_path
                                && !past_proj
                                && allowed_rope == Some(id)
                                && is_rope_pos_input(g, a0)
                        }
                        Stage::Mrope { .. } => {
                            on_rope_path
                                && !past_proj
                                && allowed_rope == Some(id)
                                && is_mrope_input(g, a0)
                        }
                        Stage::LogScale { .. } => allow_log_scale && is_pos_input(g, a0),
                        _ => false,
                    };
                    if !exempt {
                        for &a in &node.args[arg_idx..arg_idx + n] {
                            stack.push((a, past_proj, false));
                        }
                    }
                    arg_idx += n;
                }
            }
            _ => {
                for (arg_pos, &a) in node.args.iter().enumerate() {
                    stack.push((a, past_proj, on_rope_path && rope_pass_edge(g, id, arg_pos)));
                }
            }
        }
    }
    false
}

fn is_mrope_stage_arg(g: &Graph, consumer: NodeId, arg_pos: usize) -> bool {
    let Op::Row(row) = &g.node(consumer).op else {
        return false;
    };
    let mut idx = 1usize;
    for stage in &row.0 {
        let n = stage.operands();
        if matches!(stage, Stage::Mrope { .. }) && idx == arg_pos {
            return true;
        }
        idx += n;
    }
    false
}

/// True when any mutated rotary node feeds a non-bounded consumer.
pub(crate) fn has_unbounded_rope_use(
    g: &Graph,
    rope_nodes: &HashSet<NodeId>,
    mrope_nodes: &HashSet<NodeId>,
    global_k_appends: &HashSet<NodeId>,
    post_reader_ids: &HashSet<NodeId>,
    entries_with_global: &[u32],
) -> bool {
    let mut uses: Vec<Vec<(NodeId, usize)>> = vec![Vec::new(); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        let cid = NodeId(i as u32);
        for (arg_pos, &a) in n.args.iter().enumerate() {
            uses[a.0 as usize].push((cid, arg_pos));
        }
    }
    let entry_outputs: HashSet<NodeId> = g
        .entries
        .iter()
        .flat_map(|e| e.outputs.iter().map(|o| o.node))
        .collect();
    let mut visited = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = rope_nodes.iter().chain(mrope_nodes).copied().collect();
    while let Some(u) = stack.pop() {
        if visited[u.0 as usize] {
            continue;
        }
        visited[u.0 as usize] = true;
        if entry_outputs.contains(&u) {
            return true;
        }
        for &(consumer, arg_pos) in &uses[u.0 as usize] {
            if arg_pos == 0
                && (global_k_appends.contains(&consumer) || post_reader_ids.contains(&consumer))
            {
                continue;
            }
            if rope_pass_edge(g, consumer, arg_pos) {
                stack.push(consumer);
            } else {
                return true;
            }
        }
    }
    if !mrope_nodes.is_empty() {
        for (i, n) in g.nodes.iter().enumerate() {
            let Op::Input { entry, port } = n.op else {
                continue;
            };
            if !entries_with_global.contains(&entry)
                || g.entries[entry as usize].inputs[port as usize].role != Role::Mrope
            {
                continue;
            }
            let id = NodeId(i as u32);
            if entry_outputs.contains(&id) {
                return true;
            }
            for &(consumer, arg_pos) in &uses[i] {
                if !mrope_nodes.contains(&consumer) || !is_mrope_stage_arg(g, consumer, arg_pos) {
                    return true;
                }
            }
        }
    }
    false
}
