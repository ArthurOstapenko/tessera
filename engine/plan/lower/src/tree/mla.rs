//! INT4 MLA and GQA caches and their Hadamard sites.

use tessera_graph::{DimExpr, DimName, Graph, Op, View};
use tessera_mem::form::{MLA_LATENT, MLA_ROPE, MLA_WIDTH};

/// Precomputed INT4/NVFP4/FP8 MLA/GQA caches and Hadamard rotation sites.
#[derive(Default)]
pub(crate) struct MlaInt4Plan {
    pub mla_kept: Vec<u16>,
    pub has_mla_kept: bool,
    pub gqa_kept: Vec<u16>,
    pub has_gqa_32: bool,
    pub has_gqa_16: bool,
    pub has_gqa_rot: bool,
    pub rot_arg0: Vec<bool>,
    pub rot_prefix_arg0: Vec<bool>,
    pub rot_out: Vec<bool>,
    pub rot_prefix_out: Vec<bool>,
    /// Per node: GQA head width (`128`/`256`), or `0` for MLA.
    pub rot_arg0_gqa_w: Vec<u16>,
    pub rot_out_gqa_w: Vec<u16>,
}

/// Finds MLA/GQA caches and Hadamard sites for KV rotation.
pub(crate) fn mla_int4_plan(
    g: &Graph,
    sizes: &[(DimName, u64)],
    entry: usize,
    needed: &[bool],
    k_only: bool,
    want_mla: bool,
) -> MlaInt4Plan {
    let n_kept = g.kept.len();
    let n_nodes = g.nodes.len();
    if n_kept == 0 {
        return MlaInt4Plan::default();
    }
    let dim_val = |expr: &DimExpr| {
        let size = |name| {
            sizes
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| *v)
                .or_else(|| g.dim_max(name))
        };
        expr.value(&g.dims, &size).map(|v| v as usize)
    };
    let last_dim = |idx: usize| g.nodes[idx].ty.shape.0.last().and_then(dim_val);
    let mla_dim = |b| dim_val(b).filter(|&w| w == MLA_WIDTH || w == MLA_LATENT);
    let shape_w: Vec<u16> = g
        .kept
        .iter()
        .map(|k| match k.shape.0.as_slice() {
            [_, _, a, b] if dim_val(a) == Some(1) => mla_dim(b).unwrap_or(0) as u16,
            _ => 0,
        })
        .collect();
    let gqa_w: Vec<u16> = g
        .kept
        .iter()
        .map(|k| match k.shape.0.as_slice() {
            [_, _, _, b] | [_, _, b] => {
                dim_val(b).filter(|&w| w > 0 && w % 16 == 0).unwrap_or(0) as u16
            }
            _ => 0,
        })
        .collect();
    let mut kept_of: Vec<Option<u32>> = vec![None; n_nodes];
    let mut found = vec![false; n_kept];
    let mut gqa_found = vec![false; n_kept];
    let mut gqa_k = vec![false; n_kept];
    let mut gqa_v = vec![false; n_kept];
    let mut bad = vec![false; n_kept];
    let mut no_rot = vec![false; n_kept];
    for (i, n) in g.nodes.iter().enumerate() {
        if let Op::Append(k) | Op::CacheComp(tessera_graph::CacheComp { kept: k, .. }) = n.op {
            kept_of[i] = Some(k);
        }
        for (pos, a) in n.args.iter().enumerate() {
            if let Some(k) = kept_of[a.0 as usize]
                && (k as usize) < n_kept
            {
                let ku = k as usize;
                match &n.op {
                    Op::View(_) => kept_of[i] = Some(k),
                    Op::Attend(att) if att.ragged && n.args.len() >= 3 && matches!(pos, 1 | 2) => {
                        if n.args[1] == n.args[2] {
                            found[ku] = true
                        } else {
                            gqa_found[ku] = true;
                            gqa_k[ku] |= pos == 1;
                            gqa_v[ku] |= pos != 1;
                        }
                    }
                    Op::DualAttend(d) if d.ragged && matches!(pos, 1 | 2) => {
                        if d.no_sinks && d.ratio == 1 {
                            found[ku] = true;
                        } else {
                            gqa_found[ku] = true;
                            no_rot[ku] = true;
                        }
                    }
                    Op::SparseIndex(s) if s.ragged && pos == 2 => {
                        gqa_found[ku] = true;
                        no_rot[ku] = true;
                    }
                    _ => bad[ku] = true,
                }
            }
        }
    }
    let mla_kept: Vec<u16> = (0..n_kept)
        .map(|k| if found[k] && !bad[k] { shape_w[k] } else { 0 })
        .collect();
    let gqa_kept: Vec<u16> = (0..n_kept)
        .map(|k| {
            if gqa_found[k] && !found[k] && !bad[k] {
                gqa_w[k]
            } else {
                0
            }
        })
        .collect();
    let width_of = |k: u32| mla_kept.get(k as usize).copied().unwrap_or(0) as usize;
    let has_mla_kept = mla_kept.iter().any(|&w| w != 0);
    let (has_gqa_32, has_gqa_16) = (
        gqa_kept.iter().any(|&w| w != 0 && w.is_multiple_of(32)),
        gqa_kept.iter().any(|&w| w != 0),
    );
    let mut gqa_rot: Vec<bool> = gqa_kept
        .iter()
        .enumerate()
        .map(|(k, &w)| {
            !no_rot[k] && (!k_only || (gqa_k[k] && !gqa_v[k])) && w >= 128 && w.is_multiple_of(128)
        })
        .collect();
    for (i, n) in g.nodes.iter().enumerate() {
        let Op::Attend(att) = &n.op else {
            continue;
        };
        if !att.ragged || n.args.len() < 3 || n.args[1] == n.args[2] {
            continue;
        }
        if let Some(kk) = kept_of[n.args[1].0 as usize]
            && gqa_rot[kk as usize]
            && last_dim(n.args[0].0 as usize) != Some(gqa_kept[kk as usize] as usize)
        {
            gqa_rot[kk as usize] = false;
        }
        if let Some(vk) = kept_of[n.args[2].0 as usize]
            && gqa_rot[vk as usize]
            && last_dim(i) != Some(gqa_kept[vk as usize] as usize)
        {
            gqa_rot[vk as usize] = false;
        }
    }
    let has_gqa_rot = gqa_rot.iter().any(|&b| b);
    if !has_mla_kept && !has_gqa_rot {
        return MlaInt4Plan {
            gqa_kept,
            has_gqa_32,
            has_gqa_16,
            ..MlaInt4Plan::default()
        };
    }
    let mut readers = vec![0usize; n_nodes];
    let mut is_out = vec![false; n_nodes];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for (i, n) in g.nodes.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        for a in &n.args {
            let u = a.0 as usize;
            readers[u] += 1;
            users[u].push(i);
        }
    }
    for o in &g.entries[entry].outputs {
        let u = o.node.0 as usize;
        is_out[u] = true;
        readers[u] += 1;
    }
    let is_mla_concat = |idx: usize| {
        let node = &g.nodes[idx];
        node.op == Op::View(View::Concat)
            && node.args.len() == 2
            && last_dim(node.args[0].0 as usize) == Some(MLA_LATENT)
            && last_dim(node.args[1].0 as usize) == Some(MLA_ROPE)
            && readers[idx] == 1
    };
    let mut rot_arg0 = vec![false; n_nodes];
    let mut rot_prefix_arg0 = vec![false; n_nodes];
    let mut rot_out = vec![false; n_nodes];
    let mut rot_prefix_out = vec![false; n_nodes];
    let mut rot_arg0_gqa_w = vec![0u16; n_nodes];
    let mut rot_out_gqa_w = vec![0u16; n_nodes];
    let att_width = |n: &tessera_graph::Node| match &n.op {
        Op::Attend(a) if want_mla && a.ragged && n.args.len() >= 3 && n.args[1] == n.args[2] => {
            kept_of[n.args[1].0 as usize].map_or(0, width_of)
        }
        Op::DualAttend(d) if want_mla && d.ragged && d.no_sinks && d.ratio == 1 => {
            kept_of[n.args[1].0 as usize].map_or(0, width_of)
        }
        _ => 0,
    };
    for (i, n) in g.nodes.iter().enumerate().filter(|&(i, _)| needed[i]) {
        match (&n.op, att_width(n)) {
            (Op::Append(k), _) if want_mla && width_of(*k) == MLA_LATENT => rot_arg0[i] = true,
            (Op::Append(k), _) if want_mla && width_of(*k) == MLA_WIDTH => {
                let raw = n.args[0].0 as usize;
                let cat = match &g.nodes[raw].op {
                    Op::View(View::Reshape(_)) if readers[raw] == 1 => {
                        g.nodes[raw].args[0].0 as usize
                    }
                    _ => raw,
                };
                if is_mla_concat(cat) {
                    rot_arg0[cat] = true;
                } else {
                    rot_prefix_arg0[i] = true;
                }
            }
            (_, MLA_LATENT) => {
                rot_arg0[i] = true;
                rot_out[i] = true;
            }
            (_, MLA_WIDTH) => {
                let q = n.args[0].0 as usize;
                if is_mla_concat(q) {
                    let q_lat = g.nodes[q].args[0].0 as usize;
                    let swap = matches!(
                        &g.nodes[q_lat].op,
                        Op::View(View::Permute(order)) if order[..] == [1, 0, 2]
                    );
                    if swap && readers[q_lat] == 1 {
                        rot_arg0[q_lat] = true;
                    } else {
                        rot_arg0[q] = true;
                    }
                } else {
                    rot_prefix_arg0[i] = true;
                }
                let slices_only =
                    !is_out[i] && !users[i].is_empty() && users[i].iter().all(|&r| {
                        let rn = &g.nodes[r];
                        rn.args.len() == 1
                            && rn.args[0].0 as usize == i
                            && matches!(
                                &rn.op,
                                Op::View(View::Slice { axis: 2, start, len })
                                    if dim_val(start) == Some(0) && dim_val(len) == Some(MLA_LATENT)
                            )
                    });
                if slices_only {
                    for &r in &users[i] {
                        rot_out[r] = true;
                    }
                } else {
                    rot_prefix_out[i] = true;
                }
            }
            (Op::Append(k), _) if gqa_rot[*k as usize] => {
                rot_arg0[i] = true;
                rot_arg0_gqa_w[i] = gqa_kept[*k as usize];
            }
            (Op::Attend(a), 0) if a.ragged && n.args.len() >= 3 && n.args[1] != n.args[2] => {
                if let Some(kk) = kept_of[n.args[1].0 as usize]
                    && gqa_rot[kk as usize]
                {
                    let w = gqa_kept[kk as usize];
                    let q = n.args[0].0 as usize;
                    if !is_out[q] && readers[q] == 1 && !rot_out[q] {
                        rot_out[q] = true;
                        rot_out_gqa_w[q] = w;
                    } else {
                        rot_arg0[i] = true;
                        rot_arg0_gqa_w[i] = w;
                    }
                }
                if let Some(vk) = kept_of[n.args[2].0 as usize]
                    && gqa_rot[vk as usize]
                {
                    rot_out[i] = true;
                    rot_out_gqa_w[i] = gqa_kept[vk as usize];
                }
            }
            _ => {}
        }
    }
    MlaInt4Plan {
        mla_kept,
        has_mla_kept,
        gqa_kept,
        has_gqa_32,
        has_gqa_16,
        has_gqa_rot,
        rot_arg0,
        rot_prefix_arg0,
        rot_out,
        rot_prefix_out,
        rot_arg0_gqa_w,
        rot_out_gqa_w,
    }
}
