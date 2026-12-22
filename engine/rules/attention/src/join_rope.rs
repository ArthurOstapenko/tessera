//! Fused partial-RoPE and concat for MLA queries and partial heads.

use crate::kv_prep::{rope_angle, rope_angle_inline};
use tessera_codegen::prelude::*;
use tessera_graph::{DType, Op, Pairs, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Home, Kernel, Launch, Shape, Source, Step, T, Term, ToArg, Tree};

/// Elements one wide load brings per thread.
const WIDE: u32 = 4;

/// Rotation angle for one rotary pair, standard RoPE or MRoPE.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn pair_angle(
    pos: Buf<U32>,
    p: u32,
    pair: u32,
    rope_w: u32,
    turned: u32,
    axes: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    log_step: f32,
    theta: f32,
    #[build] mrope: bool,
    #[build] interleaved: bool,
) -> f32 {
    let mut angle = 0.0f32;
    if mrope {
        let mut axis = 0u32;
        let mut local = pair;
        let mut denom = rope_w;
        if interleaved {
            let rem = pair % 3u32;
            if rem == 1u32 && pair < s1 * 3u32 {
                axis = 1u32;
            } else if rem == 2u32 && pair < s2 * 3u32 {
                axis = 2u32;
            }
        } else {
            if pair < s0 {
                denom = 2u32 * s0;
            } else if pair < s0 + s1 {
                axis = 1u32;
                local = pair - s0;
                denom = 2u32 * s1;
            } else {
                axis = 2u32;
                local = pair - s0 - s1;
                denom = 2u32 * s2;
            }
        }
        let rpos = pos[p as u64 * axes as u64 + axis as u64];
        angle = rope_angle(rpos, local, denom, u32::MAX, theta);
    } else {
        if pair < turned {
            angle = (pos[p as u64] as f32) * exp(pair as f32 * log_step);
        }
    }
    angle
}

/// Copies a plain slice and rotates a rotary slice.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn join_rope(
    #[form(plain_form)] plain_buf: Buf<Dyn>,
    #[form(rot_form)] rot_buf: Buf<Dyn>,
    pos: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    positions: u32,
    heads: u32,
    plain_w: u32,
    rope_w: u32,
    plain_stride: u32,
    plain_off: u32,
    rot_stride: u32,
    rot_off: u32,
    turned: u32,
    axes: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    log_step: f32,
    theta: f32,
    #[build] wide: bool,
    #[build] wide_rot: bool,
    #[build] adjacent: bool,
    #[build] plain_swap: bool,
    #[build] rope_first: bool,
    #[build] mrope: bool,
    #[build] interleaved: bool,
    #[build] plain_form: &'static dyn Stored,
    #[build] rot_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let plain_tasks = if wide { plain_w / WIDE } else { plain_w };
    let pairs = rope_w / 2;
    let rope_tasks = if wide_rot {
        if adjacent { rope_w / 4 } else { rope_w / 8 }
    } else {
        pairs
    };
    let tasks = plain_tasks + rope_tasks;
    if gid() >= positions * heads * tasks {
        return;
    }
    let row_head = gid() / tasks;
    let task = gid() - row_head * tasks;
    let p = row_head / heads;
    let h = row_head - p * heads;
    let out_base = row_head as u64 * (plain_w as u64 + rope_w as u64);
    if task < plain_tasks {
        let plain_row = if plain_swap {
            h * positions + p
        } else {
            row_head
        };
        let src_at = plain_row as u64 * plain_stride as u64 + plain_off as u64;
        let out_off = if rope_first { rope_w as u64 } else { 0u64 };
        let dst_at = out_base + out_off;
        if wide {
            let k = (task * WIDE) as u64;
            let v = plain_buf.load4(src_at + k);
            out.store4(dst_at + k, v);
        } else {
            out[dst_at + task as u64] = plain_buf[src_at + task as u64];
        }
    } else {
        let src_at = row_head as u64 * rot_stride as u64 + rot_off as u64;
        let out_off = if rope_first { 0u64 } else { plain_w as u64 };
        let dst_at = out_base + out_off;
        let n = if wide_rot {
            if adjacent { 2u32 } else { 4u32 }
        } else {
            1u32
        };
        let pair = (task - plain_tasks) * n;
        let mut cs = [0.0f32; 4];
        let mut sn = [0.0f32; 4];
        for i in (0..n).unroll(4) {
            let a = pair_angle(
                pos,
                p,
                pair + i,
                rope_w,
                turned,
                axes,
                s0,
                s1,
                s2,
                log_step,
                theta,
                mrope,
                interleaved,
            );
            cs[i as usize] = cos(a);
            sn[i as usize] = sin(a);
        }
        if wide_rot {
            if adjacent {
                let off = (pair * 2) as u64;
                let v = rot_buf.load4(src_at + off);
                out.store4(
                    dst_at + off,
                    F32x4::new(
                        v.x * cs[0] - v.y * sn[0],
                        v.x * sn[0] + v.y * cs[0],
                        v.z * cs[1] - v.w * sn[1],
                        v.z * sn[1] + v.w * cs[1],
                    ),
                );
            } else {
                let off = pair as u64;
                let lo = rot_buf.load4(src_at + off);
                let hi = rot_buf.load4(src_at + pairs as u64 + off);
                out.store4(
                    dst_at + off,
                    F32x4::new(
                        lo.x * cs[0] - hi.x * sn[0],
                        lo.y * cs[1] - hi.y * sn[1],
                        lo.z * cs[2] - hi.z * sn[2],
                        lo.w * cs[3] - hi.w * sn[3],
                    ),
                );
                out.store4(
                    dst_at + pairs as u64 + off,
                    F32x4::new(
                        lo.x * sn[0] + hi.x * cs[0],
                        lo.y * sn[1] + hi.y * cs[1],
                        lo.z * sn[2] + hi.z * cs[2],
                        lo.w * sn[3] + hi.w * cs[3],
                    ),
                );
            }
        } else {
            let a = if adjacent { 2 * pair } else { pair };
            let b = if adjacent { a + 1 } else { pairs + pair };
            let x0 = rot_buf[src_at + a as u64];
            let x1 = rot_buf[src_at + b as u64];
            out[dst_at + a as u64] = x0 * cs[0] - x1 * sn[0];
            out[dst_at + b as u64] = x0 * sn[0] + x1 * cs[0];
        }
    }
}

/// Fused concat of an unrotated slice and a rotated slice.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "join_rope",
    sizes = [self.positions, self.heads, self.plain_w, self.rope_w],
    work = self.positions * self.heads * (self.plain_w + self.rope_w),
    accepts = crate::pair_accepts([self.plain_form, self.rot_form], input, form),
    emits = form.name() == self.out_form.name(),
    source = jr_source,
    launches = jr_launches,
    shape = Shape::Line(jr_threads(self)),
)]
pub(crate) struct JoinRope {
    pub positions: usize,
    pub heads: usize,
    pub plain_w: usize,
    pub rope_w: usize,
    pub plain_stride: usize,
    pub plain_off: usize,
    pub rot_stride: usize,
    pub rot_off: usize,
    pub turned: usize,
    pub axes: usize,
    pub s0: usize,
    pub s1: usize,
    pub s2: usize,
    pub theta: f32,
    pub wide: bool,
    pub wide_rot: bool,
    pub adjacent: bool,
    pub plain_swap: bool,
    pub rope_first: bool,
    pub mrope: bool,
    pub interleaved: bool,
    pub plain_form: &'static dyn Stored,
    pub rot_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl JoinRope {
    fn threads(&self) -> Option<usize> {
        let plain_tasks = if self.wide {
            self.plain_w / WIDE as usize
        } else {
            self.plain_w
        };
        let rope_tasks = if self.wide_rot {
            if self.adjacent {
                self.rope_w / 4
            } else {
                self.rope_w / 8
            }
        } else {
            self.rope_w / 2
        };
        let max = u32::MAX as usize;
        let tasks = plain_tasks.checked_add(rope_tasks)?;
        if tasks == 0 || tasks > max {
            return None;
        }
        self.positions.checked_mul(self.heads)?.checked_mul(tasks)
    }

    /// Whether all scalar arguments and launch threads fit in `u32`.
    fn fits(&self) -> bool {
        let max = u32::MAX as usize;
        let nz = |n: usize| (1..=max).contains(&n);
        if !nz(self.positions)
            || !nz(self.heads)
            || !nz(self.plain_w)
            || !nz(self.rope_w)
            || self.plain_stride > max
            || self.plain_off > max
            || self.rot_stride > max
            || self.rot_off > max
            || self.turned > max
            || self.axes > max
        {
            return false;
        }
        self.threads().is_some_and(|t| (1..=max).contains(&t))
    }
}

fn jr_body(k: &JoinRope) -> tessera_codegen::ir::Body {
    let mut body = join_rope_ir(
        k.wide,
        k.wide_rot,
        k.adjacent,
        k.plain_swap,
        k.rope_first,
        k.mrope,
        k.interleaved,
        k.plain_form,
        k.rot_form,
        k.out_form,
    );
    let unused: &[&str] = match (k.mrope, k.interleaved) {
        (false, _) => &["axes", "s0", "s1", "s2", "theta"],
        (true, false) => &["turned", "log_step"],
        (true, true) => &["turned", "log_step", "s0"],
    };
    body.params.retain(|p| !unused.contains(&p.name()));
    body
}

fn jr_source(k: &JoinRope) -> Source {
    let body = jr_body(k);
    let flags = usize::from(k.wide)
        | (usize::from(k.adjacent) << 1)
        | (usize::from(k.plain_swap) << 2)
        | (usize::from(k.rope_first) << 3)
        | (usize::from(k.wide_rot) << 4)
        | (usize::from(k.mrope) << 5)
        | (usize::from(k.interleaved) << 6);
    let entry = format!(
        "plan_join_rope_{flags}_{}_{}_{}",
        k.plain_form.name(),
        k.rot_form.name(),
        k.out_form.name(),
    );
    Source::named(body, entry)
}

fn jr_threads(k: &JoinRope) -> usize {
    k.threads().expect("verified join_rope threads")
}

fn jr_launches(k: &JoinRope, step: &Step) -> Vec<Launch> {
    let body = jr_body(k);
    let log_step = (-2.0 * (k.theta as f64).ln() / k.rope_w as f64) as f32;
    let scalar = |name: &str| match name {
        "positions" => k.positions.arg(),
        "heads" => k.heads.arg(),
        "plain_w" => k.plain_w.arg(),
        "rope_w" => k.rope_w.arg(),
        "plain_stride" => k.plain_stride.arg(),
        "plain_off" => k.plain_off.arg(),
        "rot_stride" => k.rot_stride.arg(),
        "rot_off" => k.rot_off.arg(),
        "turned" => k.turned.arg(),
        "axes" => k.axes.arg(),
        "s0" => k.s0.arg(),
        "s1" => k.s1.arg(),
        "s2" => k.s2.arg(),
        "log_step" => log_step.arg(),
        "theta" => k.theta.arg(),
        other => panic!("join_rope has no field `{other}`"),
    };
    let shape = k.shape().expect("a line");
    vec![Launch::of(&body, step, false, &scalar, shape)]
}

/// Whether `t` is a non-weight, non-append float tensor.
fn plain_float(tree: &Tree, t: T) -> bool {
    let n = tree.node(t);
    n.form.dtype().is_float()
        && !matches!(
            n.term,
            Term::Leaf(Home::Weight(_) | Home::Part(..)) | Term::Op(Op::Append(_))
        )
}

/// Peels a single-reader last-axis slice when present.
fn peel_slice(tree: &Tree, t: T) -> (T, usize, usize) {
    let width = *tree.node(t).shape.last().unwrap_or(&0);
    if tree.root(t) {
        return (t, width, 0);
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return (t, width, 0);
    };
    let parent = tree.node(t).args[0];
    let rank = tree.node(parent).shape.len();
    if *axis as usize + 1 != rank || !plain_float(tree, parent) {
        return (t, width, 0);
    }
    let Some(off) = start.value(&tree.g.dims, &|n| tree.size(n)) else {
        return (t, width, 0);
    };
    let stride = *tree.node(parent).shape.last().unwrap_or(&0);
    (parent, stride, off as usize)
}

/// Unwraps the plain side: slice, swap permute, or direct.
fn peel_plain(tree: &Tree, t: T, positions: usize, heads: usize) -> (T, usize, usize, bool) {
    let width = *tree.node(t).shape.last().unwrap_or(&0);
    let node = tree.node(t);
    if !tree.root(t)
        && let Term::Op(Op::View(View::Permute(order))) = &node.term
        && order[..] == [1, 0, 2]
        && node.shape[..] == [positions, heads, width]
        && plain_float(tree, node.args[0])
    {
        return (node.args[0], width, 0, true);
    }
    let (src, stride, off) = peel_slice(tree, t);
    (src, stride, off, false)
}

/// Matches `concat(plain, rope)` or `concat(rope, plain)`.
fn find_site(tree: &Tree, at: T) -> Option<(JoinRope, [T; 3])> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::View(View::Concat)) || !node.form.dtype().is_float() {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if !plain_float(tree, a) || !plain_float(tree, b) {
        return None;
    }
    let is_rope = |t: T| {
        matches!(
            tree.node(t).term,
            Term::Stage(Stage::Rope { .. } | Stage::Mrope { .. })
        )
    };
    let (plain_t, rope_t, rope_first) = match (is_rope(a), is_rope(b)) {
        (false, true) => (a, b, false),
        (true, false) => (b, a, true),
        _ => return None,
    };
    if tree.root(rope_t) {
        return None;
    }
    let rope_node = tree.node(rope_t);
    let [rot_in, pos_t] = rope_node.args[..] else {
        return None;
    };
    if tree.node(pos_t).form.dtype() != DType::U32 {
        return None;
    }
    let plain_w = *tree.node(plain_t).shape.last()?;
    let rope_w = *rope_node.shape.last()?;
    if plain_w == 0 || rope_w == 0 || !rope_w.is_multiple_of(2) {
        return None;
    }
    let half = rope_w / 2;
    let (theta, pairs, turned, positions, mrope, interleaved, axes, [s0, s1, s2]) = match rope_node
        .term
    {
        Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) => (
            theta,
            pairs,
            turned.map_or(half, |t| t as usize),
            tree.elements(pos_t),
            false,
            false,
            1,
            [0, 0, 0],
        ),
        Term::Stage(Stage::Mrope {
            theta,
            sections,
            interleaved,
            pairs,
        }) => {
            let axes = *tree.node(pos_t).shape.last()?;
            let pos_elems = tree.elements(pos_t);
            if axes == 0 || !pos_elems.is_multiple_of(axes) {
                return None;
            }
            let secs @ [s0, s1, s2] = sections.map(|s| s as usize);
            let max_u32 = u32::MAX as usize;
            if interleaved {
                if s1 > max_u32 / 3 || s2 > max_u32 / 3 {
                    return None;
                }
                let need_axes = if s2 > 0 && half > 2 {
                    3
                } else if s1 > 0 && half > 1 {
                    2
                } else {
                    1
                };
                if axes < need_axes {
                    return None;
                }
            } else {
                if s0 > max_u32 / 2 || s1 > max_u32 / 2 || s2 > max_u32 / 2 || s0 + s1 > max_u32 {
                    return None;
                }
                if half > s0 + s1 {
                    if s2 == 0 || axes < 3 {
                        return None;
                    }
                } else if half > s0 {
                    if axes < 2 {
                        return None;
                    }
                } else if axes < 1 {
                    return None;
                }
            }
            (
                theta,
                pairs,
                half,
                pos_elems / axes,
                true,
                interleaved,
                axes,
                secs,
            )
        }
        _ => return None,
    };
    let total_rows = tree.elements(rope_t) / rope_w;
    if positions == 0 || total_rows == 0 || !total_rows.is_multiple_of(positions) {
        return None;
    }
    let heads = total_rows / positions;
    let (rot_src, rot_stride, rot_off) = peel_slice(tree, rot_in);
    let (plain_src, plain_stride, plain_off, plain_swap) =
        peel_plain(tree, plain_t, positions, heads);
    let w = WIDE as usize;
    let adjacent = pairs == Pairs::Adjacent;
    let wide = plain_w.is_multiple_of(w)
        && plain_stride.is_multiple_of(w)
        && plain_off.is_multiple_of(w)
        && rope_w.is_multiple_of(w);
    let rot_align = if adjacent { w } else { 2 * w };
    let wide_rot = plain_w.is_multiple_of(w)
        && rope_w.is_multiple_of(rot_align)
        && rot_stride.is_multiple_of(w)
        && rot_off.is_multiple_of(w);
    let kernel = JoinRope {
        positions,
        heads,
        plain_w,
        rope_w,
        plain_stride,
        plain_off,
        rot_stride,
        rot_off,
        turned,
        axes,
        s0,
        s1,
        s2,
        theta,
        wide,
        wide_rot,
        adjacent,
        plain_swap,
        rope_first,
        mrope,
        interleaved,
        plain_form: plain(tree.node(plain_src).form),
        rot_form: plain(tree.node(rot_src).form),
        out_form: writable(node.form),
    };
    if !kernel.fits() {
        return None;
    }
    Some((kernel, [plain_src, rot_src, pos_t]))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (kernel, reads) = find_site(tree, at)?;
    Some(vec![Draft::new(kernel, reads, tree.elements(at))])
}

tessera_lower::rule!("join_rope", propose);
