//! Shared trellis form predicates and grouped-tile host math.

use crate::Dense;
use crate::io::BLOCK;
use tessera_graph::Op;
use tessera_lower::{Compute, T, Term, Tree};

/// Bytes of one `f32` or `bf16` element.
pub fn elem(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Whether `(k2, book)` needs f16 tiles, not MXFP8.
pub fn is_k2_form(k2: u32, book: u32) -> bool {
    book == 3 || book == tessera_mem::trellis::MUL1_F16_BOOK || !k2.is_multiple_of(2)
}

/// Whether every `(k2, book)` code runs on MXFP8 tiles.
pub fn mx8_codes(codes: &[(u32, u32)]) -> bool {
    codes.iter().all(|&(k2, book)| !is_k2_form(k2, book))
}

pub fn arg_bits(bits: u32, book: u32) -> u32 {
    if is_k2_form(bits, book) {
        bits
    } else {
        bits / 2
    }
}

pub fn find_matmul(tree: &Tree, at: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return Some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_matmul(tree, arg, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

pub fn dense_pick(tree: &Tree, at: T) -> Option<Dense> {
    let d = Dense::find_half(tree, at, BLOCK, true)?.ok()?;
    let mm = find_matmul(tree, at, None, 12).unwrap_or(at);
    if tree.compute_at(mm) == Compute::Exact && is_k2_form(d.k2, d.book) {
        return None;
    }
    Some(d)
}

/// Upper bound on grouped expert tiles for `rows` routed picks.
pub fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    (rows / bm + count + 1).min(rows)
}

/// Element count of the `r2_pf_group` metadata buffer.
pub fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
}
