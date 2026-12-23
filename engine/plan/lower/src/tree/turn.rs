//! Aligned reshape and slice propagation for rotated weights.

use super::{Node, T, Term, Tree};
use crate::Extent;
use crate::form::F32_FORM;
use tessera_graph::{DimExpr, NodeId, Op, Shape, View};

impl<'a> Tree<'a> {
    pub(super) fn propagate_turn(
        &mut self,
        i: usize,
        dims: (&[usize], &[Extent]),
        at: &mut [Option<T>],
        turned: &mut [Option<[T; 3]>],
    ) -> bool {
        let n = &self.g.nodes[i];
        let parts = n.args.first().and_then(|a| turned[a.0 as usize]);
        let Some(parts) = parts.and_then(|p| self.view_turned(&n.op, p, dims, NodeId(i as u32)))
        else {
            return false;
        };
        at[i] = Some(parts[0]);
        turned[i] = Some(parts);
        true
    }

    /// Propagates rotated parts through aligned reshape or slice.
    pub(super) fn view_turned(
        &mut self,
        op: &Op,
        [codes, suh, svh]: [T; 3],
        (shape, extents): (&[usize], &[Extent]),
        from: NodeId,
    ) -> Option<[T; 3]> {
        let (svh_op, svh_shape, svh_ext) = match op {
            Op::View(View::Reshape(_)) => {
                let (&[total, width], &[b, br, nw]) = (self.node(codes).shape.as_slice(), shape)
                else {
                    return None;
                };
                if nw != width
                    || b * br != total
                    || br == 0
                    || !br.is_multiple_of(128)
                    || !width.is_multiple_of(128)
                {
                    return None;
                }
                let s = Shape(vec![
                    DimExpr::Const(b as u64),
                    DimExpr::Const(1),
                    DimExpr::Const(br as u64),
                ]);
                (
                    Op::View(View::Reshape(s)),
                    vec![b, 1, br],
                    vec![extents[0], Extent::Fixed(1), extents[1]],
                )
            }
            Op::View(View::Slice {
                axis: 1,
                start,
                len,
            }) => {
                if self.node(codes).shape.len() != 3 || self.node(svh).shape.len() != 3 {
                    return None;
                }
                let (s, l) = (self.eval(start)? as usize, self.eval(len)? as usize);
                if !s.is_multiple_of(128) || !l.is_multiple_of(128) {
                    return None;
                }
                let op = Op::View(View::Slice {
                    axis: 2,
                    start: start.clone(),
                    len: len.clone(),
                });
                (
                    op,
                    vec![shape[0], 1, shape[1]],
                    vec![extents[0], Extent::Fixed(1), extents[1]],
                )
            }
            _ => return None,
        };
        let cf = self.node(codes).form;
        let c = self.add(
            Node::new(
                Term::Op(op.clone()),
                vec![codes],
                (shape.to_vec(), extents.to_vec()),
                cf,
                from,
            ),
            None,
        );
        let sv = self.add(
            Node::new(
                Term::Op(svh_op),
                vec![svh],
                (svh_shape, svh_ext),
                F32_FORM,
                from,
            ),
            None,
        );
        Some([c, suh, sv])
    }
}
