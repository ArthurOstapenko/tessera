//! Multimodal visual embedding and 3D M-RoPE input packing.

use crate::{Row, VisualPrompt};
use tessera_graph::{Graph, Port, Role};
use tessera_interp::Tensor;

/// Packs per-row 3D M-RoPE coordinates `(t, h, w)`.
fn fill_mrope(
    slot_visual: &[Option<VisualPrompt>],
    rows: &[Row],
    filled: usize,
    order: Option<&[usize]>,
) -> Tensor {
    let mut data = Vec::with_capacity(filled * 3);
    for i in 0..filled {
        let r = rows[order.map_or(i, |p| p[i]).min(rows.len() - 1)];
        let coords = slot_visual
            .get(r.slot as usize)
            .and_then(|v| v.as_ref())
            .map_or([r.position, r.position, r.position], |v| {
                v.mrope_at(r.position)
            });
        data.extend_from_slice(&coords);
    }
    Tensor::u32(vec![filled, 3], data)
}

/// Packs per-row visual embeddings for multimodal steps.
fn fill_visual(
    slot_visual: &[Option<VisualPrompt>],
    rows: &[Row],
    filled: usize,
    order: Option<&[usize]>,
    hidden: usize,
) -> Tensor {
    let mut data = vec![0.0f32; filled * hidden];
    for i in 0..filled {
        let r = rows[order.map_or(i, |p| p[i]).min(rows.len() - 1)];
        if let Some(emb) = slot_visual
            .get(r.slot as usize)
            .and_then(|v| v.as_ref())
            .and_then(|v| v.embed_at(r.position))
            && emb.len() == hidden
        {
            data[i * hidden..(i + 1) * hidden].copy_from_slice(emb);
        }
    }
    Tensor::f32(vec![filled, hidden], data)
}

/// Packs per-row text keep mask: 1 text, 0 visual.
fn fill_mask(
    slot_visual: &[Option<VisualPrompt>],
    rows: &[Row],
    filled: usize,
    order: Option<&[usize]>,
) -> Tensor {
    let mut data = Vec::with_capacity(filled);
    for i in 0..filled {
        let r = rows[order.map_or(i, |p| p[i]).min(rows.len() - 1)];
        let is_vis = slot_visual
            .get(r.slot as usize)
            .and_then(|v| v.as_ref())
            .is_some_and(|v| v.embed_at(r.position).is_some());
        data.push(if is_vis { 0.0f32 } else { 1.0f32 });
    }
    Tensor::f32(vec![filled, 1], data)
}

/// Whether the engine fills input ports of `role`.
pub fn fillable(role: Role) -> bool {
    matches!(
        role,
        Role::Tokens
            | Role::Positions
            | Role::Slots
            | Role::Picks
            | Role::Allowed
            | Role::Candidates
            | Role::Ple
            | Role::Mrope
            | Role::Visual
            | Role::VisualMask
    )
}

/// Fills a multimodal visual or M-RoPE input port.
pub fn fill_port(
    graph: &Graph,
    port: &Port,
    slot_visual: &[Option<VisualPrompt>],
    rows: &[Row],
    filled: usize,
    order: Option<&[usize]>,
) -> Tensor {
    match port.role {
        Role::Mrope => fill_mrope(slot_visual, rows, filled, order),
        Role::Visual => {
            let hidden = port
                .ty
                .shape
                .0
                .last()
                .and_then(|d| d.value(&graph.dims, &|_| None))
                .unwrap_or(0) as usize;
            fill_visual(slot_visual, rows, filled, order, hidden)
        }
        _ => fill_mask(slot_visual, rows, filled, order),
    }
}
