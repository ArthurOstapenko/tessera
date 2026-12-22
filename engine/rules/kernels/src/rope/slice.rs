//! Fused strided slice and rotary embedding.

use crate::io_name;
use tessera_codegen::prelude::*;
use tessera_graph::{Op, View};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Home, Kernel, Launch, Load, Shape, Source, Step, T, Term, ToArg, Tree, load_key,
};

/// Fused strided slice and rotary embedding into a dense output.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn slice_rope(
    #[form(in_form)] x: Buf<Dyn>,
    freqs: Buf<F32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    positions: u32,
    heads: u32,
    width: u32,
    src_stride: u32,
    col_off: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] adjacent: bool,
) {
    let pairs = width / 2;
    if wide {
        if adjacent {
            let pairs2 = pairs / 2;
            if gid() >= positions * heads * pairs2 {
                return;
            }
            let p2 = gid() % pairs2;
            let h = (gid() / pairs2) % heads;
            let s = gid() / (pairs2 * heads);
            let src_at = s as u64 * src_stride as u64 + col_off as u64 + h as u64 * width as u64;
            let dst_at = (s as u64 * heads as u64 + h as u64) * width as u64;
            let f_base = s as u64 * width as u64;
            let off = (p2 * 4) as u64;
            let v = x.load4(src_at + off);
            let f = freqs.load4(f_base + off);
            out.store4(
                dst_at + off,
                F32x4::new(
                    v.x * f.x - v.y * f.y,
                    v.x * f.y + v.y * f.x,
                    v.z * f.z - v.w * f.w,
                    v.z * f.w + v.w * f.z,
                ),
            );
        } else {
            let pairs4 = pairs / 4;
            if gid() >= positions * heads * pairs4 {
                return;
            }
            let p4 = gid() % pairs4;
            let h = (gid() / pairs4) % heads;
            let s = gid() / (pairs4 * heads);
            let p = p4 * 4;
            let src_at = s as u64 * src_stride as u64 + col_off as u64 + h as u64 * width as u64;
            let dst_at = (s as u64 * heads as u64 + h as u64) * width as u64;
            let f_base = s as u64 * width as u64;
            let f_at = f_base + (2 * p) as u64;
            let a = x.load4(src_at + p as u64);
            let b = x.load4(src_at + (pairs + p) as u64);
            let f01 = freqs.load4(f_at);
            let f23 = freqs.load4(f_at + 4);
            let mut oa = F32x4::zero();
            let mut ob = F32x4::zero();
            oa.x = a.x * f01.x - b.x * f01.y;
            ob.x = a.x * f01.y + b.x * f01.x;
            oa.y = a.y * f01.z - b.y * f01.w;
            ob.y = a.y * f01.w + b.y * f01.z;
            oa.z = a.z * f23.x - b.z * f23.y;
            ob.z = a.z * f23.y + b.z * f23.x;
            oa.w = a.w * f23.z - b.w * f23.w;
            ob.w = a.w * f23.w + b.w * f23.z;
            out.store4(dst_at + p as u64, oa);
            out.store4(dst_at + (pairs + p) as u64, ob);
        }
    } else {
        if gid() >= positions * heads * pairs {
            return;
        }
        let pair = gid() % pairs;
        let h = (gid() / pairs) % heads;
        let s = gid() / (pairs * heads);
        let src_at = s as u64 * src_stride as u64 + col_off as u64 + h as u64 * width as u64;
        let dst_at = (s as u64 * heads as u64 + h as u64) * width as u64;
        let f_base = s as u64 * width as u64;
        let c = freqs[f_base + (2 * pair) as u64];
        let sn = freqs[f_base + (2 * pair) as u64 + 1];
        let a = if adjacent { 2 * pair } else { pair };
        let b = if adjacent { a + 1 } else { pairs + pair };
        let x0 = x[src_at + a as u64];
        let x1 = x[src_at + b as u64];
        out[dst_at + a as u64] = x0 * c - x1 * sn;
        out[dst_at + b as u64] = x0 * sn + x1 * c;
    }
}

/// Fused strided slice and RoPE, vectorized when four-aligned.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = slice_rope_name(self),
    launches = slice_rope_launch,
    shape = slice_rope_shape(self),
    work = self.positions * self.heads * self.width,
    accepts = slice_rope_accepts,
    emits = form.name() == self.out_form.name(),
    source = slice_rope_source,
    load = slice_rope_load, load_key = load_key((self.positions, self.heads, self.width, self.wide, self.adjacent, self.in_form.name(), self.out_form.name())),
    unproven,
)]
pub(super) struct SliceRope {
    pub positions: usize,
    pub heads: usize,
    pub width: usize,
    pub src_stride: usize,
    pub col_off: usize,
    pub in_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub wide: bool,
    pub adjacent: bool,
}

impl SliceRope {
    fn threads(&self) -> Option<usize> {
        let pairs = self.width / 2;
        let per = if self.wide {
            if self.adjacent { pairs / 2 } else { pairs / 4 }
        } else {
            pairs
        };
        if per == 0 {
            return None;
        }
        self.positions.checked_mul(self.heads)?.checked_mul(per)
    }

    /// Whether all scalar arguments and launch threads fit in `u32`.
    pub(super) fn fits(&self) -> bool {
        let max = u32::MAX as usize;
        let nz = |n: usize| (1..=max).contains(&n);
        if !nz(self.positions)
            || !nz(self.heads)
            || !nz(self.width)
            || self.src_stride > max
            || self.col_off > max
        {
            return false;
        }
        self.threads().is_some_and(|t| (1..=max).contains(&t))
    }
}

/// Whether `Angles` arguments and launch shape fit in `u32`.
pub(super) fn rope_angles_fit(count: usize, width: usize, turned: usize, threads: usize) -> bool {
    let max = u32::MAX as usize;
    if !(1..=max).contains(&count)
        || !(2..=max).contains(&width)
        || !width.is_multiple_of(2)
        || turned > max
        || threads > max
    {
        return false;
    }
    let Some(len) = count.checked_mul(width / 2) else {
        return false;
    };
    if !(1..=max).contains(&len) {
        return false;
    }
    if threads > 0 {
        let blocks = len.div_ceil(threads);
        if !(1..=max).contains(&blocks)
            || !blocks.checked_mul(threads).is_some_and(|n| n - 1 <= max)
        {
            return false;
        }
    }
    true
}

/// Whether `MropeAngles` arguments, sections, and launch fit in `u32`.
pub(super) fn mrope_angles_fit(
    positions: usize,
    width: usize,
    axes: usize,
    op_len: usize,
    sections: [u32; 3],
    interleaved: bool,
) -> bool {
    let max = u32::MAX as usize;
    if !(1..=max).contains(&positions)
        || !(1..=max).contains(&axes)
        || !(2..=max).contains(&width)
        || !width.is_multiple_of(2)
        || positions.checked_mul(axes) != Some(op_len)
    {
        return false;
    }
    let pairs = width / 2;
    if !positions
        .checked_mul(pairs)
        .is_some_and(|n| (1..=max).contains(&n))
    {
        return false;
    }
    let [s0, s1, s2] = sections.map(|s| s as usize);
    if interleaved {
        if s1 > max / 3 || s2 > max / 3 {
            return false;
        }
        let need_axes = if s2 > 0 && pairs > 2 {
            3
        } else if s1 > 0 && pairs > 1 {
            2
        } else {
            1
        };
        axes >= need_axes
    } else {
        if s0 > max / 2 || s1 > max / 2 || s2 > max / 2 || s0 + s1 > max {
            return false;
        }
        if pairs > s0 + s1 {
            s2 > 0 && axes >= 3
        } else if pairs > s0 {
            axes >= 2
        } else {
            axes >= 1
        }
    }
}

fn slice_rope_name(k: &SliceRope) -> &'static str {
    match (k.adjacent, k.wide) {
        (false, false) => "slice_rope",
        (false, true) => "slice_rope_x4",
        (true, false) => "slice_rope_adj",
        (true, true) => "slice_rope_adj_x4",
    }
}

fn slice_rope_shape(k: &SliceRope) -> Shape {
    Shape::Line(k.threads().expect("verified slice_rope threads"))
}

fn slice_rope_accepts(k: &SliceRope, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.in_form.name(),
        1 => form.name() == F32_FORM.name(),
        _ => !form.narrow(),
    }
}

fn slice_rope_body(k: &SliceRope) -> tessera_codegen::ir::Body {
    slice_rope_ir(k.in_form, k.out_form, k.wide, k.adjacent)
}

fn slice_rope_launch(k: &SliceRope, step: &Step) -> Vec<Launch> {
    let body = slice_rope_body(k);
    let scalar = |name: &str| match name {
        "positions" => k.positions.arg(),
        "heads" => k.heads.arg(),
        "width" => k.width.arg(),
        "src_stride" => k.src_stride.arg(),
        "col_off" => k.col_off.arg(),
        other => panic!("slice_rope has no field `{other}`"),
    };
    vec![Launch::of(&body, step, false, &scalar, slice_rope_shape(k))]
}

fn slice_rope_source(k: &SliceRope) -> Source {
    Source::named(slice_rope_body(k), io_name(k.name(), k.in_form, k.out_form))
}

fn slice_rope_load(k: &SliceRope, _: usize) -> Option<Load> {
    let body = slice_rope_body(k);
    let elems = k.positions * k.heads * k.width;
    let threads = k.threads().expect("verified slice_rope threads");
    let flight = if k.wide {
        if k.adjacent {
            k.in_form.bytes(4) as f64 + 16.0
        } else {
            k.in_form.bytes(8) as f64 + 32.0
        }
    } else {
        k.in_form.bytes(2) as f64 + 8.0
    };
    Some(Load {
        threads,
        group: 256,
        trips: 1.0,
        trip: body.trip(),
        reads: vec![
            k.in_form.bytes(elems) as f64,
            4.0 * (k.positions * k.width) as f64,
        ],
        written: k.out_form.bytes(elems) as f64,
        flight,
        ..Load::default()
    })
}

/// Unshared slice (past any reshapes) feeding `x`, if row-aligned.
pub(super) fn fused_slice(
    tree: &Tree,
    mut cur: T,
    positions: usize,
    heads: usize,
    width: usize,
) -> Option<(T, usize, usize)> {
    while matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        if tree.root(cur) {
            return None;
        }
        cur = tree.node(cur).args[0];
    }
    if tree.root(cur) {
        return None;
    }
    let node = tree.node(cur);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return None;
    };
    let src = node.args[0];
    let src_node = tree.node(src);
    if !src_node.form.dtype().is_float()
        || matches!(src_node.term, Term::Leaf(Home::Weight(_) | Home::Part(..)))
    {
        return None;
    }
    let a = *axis as usize;
    let outer = src_node.shape[..a]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
    let inner = src_node.shape[a + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
    let elems = positions.checked_mul(heads)?.checked_mul(width)?;
    let start = usize::try_from(tree.eval(start)?).ok()?;
    if outer != positions || tree.elements(cur) != elems {
        return None;
    }
    Some((
        src,
        src_node.shape[a].checked_mul(inner)?,
        start.checked_mul(inner)?,
    ))
}
