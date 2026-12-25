//! MoE router cone on owned rows.

use super::owned;
use tessera_graph::{Composite, Graph, Op, Placement, Region, Select};

/// Options for row-ownership graph rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnOpts {
    pub attn: bool,
    pub ple: bool,
    pub unshard_elems: usize,
    pub pairs: bool,
    pub own_router: bool,
}

impl OwnOpts {
    /// Plain row ownership (`own_rows`) options.
    pub const PLAIN: Self = Self {
        attn: false,
        ple: false,
        unshard_elems: 0,
        pairs: false,
        own_router: true,
    };

    /// Attention + PLE row ownership (`own_rows_attn_with`) options.
    pub const fn attn(unshard_elems: usize, pairs: bool) -> Self {
        Self {
            attn: true,
            ple: true,
            unshard_elems,
            pairs,
            own_router: true,
        }
    }
}

/// Whether any MoE region routes on owned rows.
pub fn has_owned_router(g: &Graph) -> bool {
    g.regions.iter().any(|r| {
        r.kind == Composite::Moe
            && g.nodes[r.start.0 as usize..r.end.0 as usize]
                .iter()
                .any(|n| {
                    matches!(n.op, Op::Select(Select::TopK { .. }))
                        && n.ty.placement == Placement::Owned { axis: 0 }
                })
    })
}

/// Router cone feeding `Select::TopK` when all router matmuls are replicated.
pub(super) fn moe_router_cone(g: &Graph, r: &Region, own_router: bool) -> Option<Vec<bool>> {
    // The sketch and replicated-router mode route on gathered rows.
    if !own_router || r.kind != Composite::Moe || super::sketch::on() {
        return None;
    }
    let (start, end) = (r.start.0 as usize, r.end.0 as usize);
    let mut cone = vec![false; end - start];
    for i in (start..end).rev() {
        let is_top = matches!(g.nodes[i].op, Op::Select(Select::TopK { .. }));
        if !is_top && !cone[i - start] {
            continue;
        }
        cone[i - start] = true;
        for &a in &g.nodes[i].args {
            let ai = a.0 as usize;
            if ai >= start && ai < end {
                cone[ai - start] = true;
            }
        }
    }
    let mut has_own_mm = false;
    for i in start..end {
        if !cone[i - start] || g.nodes[i].op != Op::Matmul {
            continue;
        }
        if g.node(g.nodes[i].args[1]).ty.placement != Placement::Replicated {
            return None;
        }
        has_own_mm |= owned(g, g.nodes[i].args[0]);
    }
    has_own_mm.then_some(cone)
}
