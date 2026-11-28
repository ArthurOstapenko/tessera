//! Checks that composite regions are sealed and nest.

use crate::infer::{ErrorKind, TypeError};
use crate::node::{Graph, NodeId, Region, Role};

fn inside(r: &Region, id: NodeId) -> bool {
    r.start <= id && id < r.end
}

fn fail(i: usize, msg: String) -> Result<(), TypeError> {
    Err(ErrorKind::Region.err(format!("region {i}: {msg}")))
}

/// Checks each region's range, inputs, outputs and nesting.
pub(crate) fn check(g: &Graph) -> Result<(), TypeError> {
    if g.regions.is_empty() {
        return Ok(());
    }
    let mut last_use = vec![0u32; g.nodes.len()];
    for (idx, n) in g.nodes.iter().enumerate() {
        for &a in &n.args {
            if let Some(slot) = last_use.get_mut(a.0 as usize) {
                *slot = (*slot).max(idx as u32);
            }
        }
    }
    for o in g.entries.iter().flat_map(|e| &e.outputs) {
        if !matches!(o.role, Role::Calib(_))
            && let Some(slot) = last_use.get_mut(o.node.0 as usize)
        {
            *slot = u32::MAX;
        }
    }
    let mut reads = Vec::new();
    for (i, r) in g.regions.iter().enumerate() {
        if r.start >= r.end || r.end.0 as usize > g.nodes.len() {
            return fail(i, format!("bad range {}..{}", r.start.0, r.end.0));
        }
        reads.clear();
        for n in &g.nodes[r.start.0 as usize..r.end.0 as usize] {
            for &a in &n.args {
                if a < r.start && !reads.contains(&a) {
                    reads.push(a);
                }
            }
        }
        if r.inputs != reads {
            return fail(i, format!("inputs {:?} differ from its reads", r.inputs));
        }
        if r.outputs.is_empty() || !r.outputs.iter().all(|&o| inside(r, o)) {
            return fail(i, format!("outputs {:?} must be inside it", r.outputs));
        }
        for u in r.start.0..r.end.0 {
            if last_use[u as usize] >= r.end.0 && !r.outputs.contains(&NodeId(u)) {
                return fail(i, format!("node {u} leaks out"));
            }
        }
    }
    check_nesting(&g.regions)
}

fn check_nesting(regions: &[Region]) -> Result<(), TypeError> {
    use std::cmp::Reverse;
    if regions.len() < 2 {
        return Ok(());
    }
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_unstable_by_key(|&i| (regions[i].start, Reverse(regions[i].end), i));
    let mut stack: Vec<usize> = Vec::new();
    for &i in &order {
        let r = &regions[i];
        while let Some(&top) = stack.last() {
            if regions[top].end <= r.start {
                stack.pop();
            } else {
                break;
            }
        }
        if let Some(&p) = stack.last() {
            let o = &regions[p];
            let same = o.start == r.start && o.end == r.end;
            if r.end > o.end || same {
                let (hi, lo) = (i.max(p), i.min(p));
                return fail(hi, format!("overlaps region {lo} without nesting"));
            }
        }
        stack.push(i);
    }
    Ok(())
}
