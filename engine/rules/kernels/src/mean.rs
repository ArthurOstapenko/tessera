//! The mean or weighted sum over one axis.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Draft, Extent, Kernel, Source, T, Term, Tree};

/// Elements handled per thread on the vectorized path.
const WIDE: usize = 4;

/// Sums `count` strided values, in order. `w` weights each.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn mean<const WEIGHTED: bool>(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(x_form)] b: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    outer: u32,
    count: u32,
    count_b: u32,
    inner: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] joined: bool,
) {
    let mut total = count;
    if joined {
        total = count + count_b;
    }
    if wide {
        let inner4 = inner / 4;
        if gid() >= outer * inner4 {
            return;
        }
        let o = gid() / inner4;
        let i = (gid() % inner4) * 4;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for t in 0..count {
            let v = x.load4(((o * count + t) * inner + i) as u64);
            if WEIGHTED {
                let wt = w[(o * total + t) as u64];
                s0 += v.x * wt;
                s1 += v.y * wt;
                s2 += v.z * wt;
                s3 += v.w * wt;
            } else {
                s0 += v.x;
                s1 += v.y;
                s2 += v.z;
                s3 += v.w;
            }
        }
        if joined {
            for t in 0..count_b {
                let v = b.load4(((o * count_b + t) * inner + i) as u64);
                let wt = w[(o * total + count + t) as u64];
                s0 += v.x * wt;
                s1 += v.y * wt;
                s2 += v.z * wt;
                s3 += v.w * wt;
            }
        }
        let mut out4 = F32x4::zero();
        if WEIGHTED {
            out4.x = s0;
            out4.y = s1;
            out4.z = s2;
            out4.w = s3;
        } else {
            let denom = count as f32;
            out4.x = s0 / denom;
            out4.y = s1 / denom;
            out4.z = s2 / denom;
            out4.w = s3 / denom;
        }
        out.store4((gid() * 4) as u64, out4);
    } else {
        if gid() >= outer * inner {
            return;
        }
        let o = gid() / inner;
        let i = gid() % inner;
        let mut sum = 0.0f32;
        for t in 0..count {
            let mut v = x[((o * count + t) * inner + i) as u64];
            if WEIGHTED {
                v = v * w[(o * total + t) as u64];
            }
            sum += v;
        }
        if joined {
            for t in 0..count_b {
                sum +=
                    b[((o * count_b + t) * inner + i) as u64] * w[(o * total + count + t) as u64];
            }
        }
        if WEIGHTED {
            out[gid() as u64] = sum;
        } else {
            out[gid() as u64] = sum / count as f32;
        }
    }
}

/// `x` is `[outer, count, inner]`. The middle axis goes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    mean(
        self.x_form,
        self.w_form,
        self.out_form,
        self.inner.is_multiple_of(WIDE),
        self.joined,
    ),
    variant = self.weighted,
    name = match (self.joined, self.weighted) {
        (true, _) => "mix_join",
        (false, true) => "mix",
        (false, false) => "mean",
    },
    threads = if self.inner.is_multiple_of(WIDE) {
        self.outer.times(self.inner / WIDE)
    } else {
        self.outer.times(self.inner)
    },
    work = self.outer.most() * (self.count.most() + self.count_b) * self.inner,
    accepts = mean_accepts,
    emits = mean_emits,
    source = mean_source,
)]
pub struct Mean {
    pub outer: Extent,
    pub count: Extent,
    pub count_b: usize,
    pub inner: usize,
    /// Weights from the third read, else the plain mean.
    pub weighted: bool,
    /// Fuse `concat(x, b)` along the depth axis.
    pub joined: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn mean_accepts(k: &Mean, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == k.x_form.name(),
        2 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn mean_emits(k: &Mean, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn mean_source(k: &Mean) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let body = match k.weighted {
        true => mean_ir::<true>(k.x_form, k.w_form, k.out_form, wide, k.joined),
        false => mean_ir::<false>(k.x_form, k.w_form, k.out_form, wide, k.joined),
    };
    let base = match (k.joined, k.weighted) {
        (true, _) => "mix_join",
        (false, true) => "mix",
        (false, false) => "mean",
    };
    let tag = if wide { "_x4" } else { "" };
    let entry = match (k.x_form.name(), k.w_form.name(), k.out_form.name()) {
        ("f32", "f32", "f32") => format!("plan_{base}{tag}"),
        (xf, wf, of) => format!("plan_{base}{tag}_{xf}_{wf}_{of}"),
    };
    Source::named(body, entry)
}

/// Batched weighted sum reading `x` once for all queries.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn mix_expand(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(w_form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    outer: u32,
    queries: u32,
    count: u32,
    inner: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] w_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] d2: bool,
) {
    if wide {
        let inner4 = inner / 4;
        if gid() >= outer * inner4 {
            return;
        }
        let o = gid() / inner4;
        let i = (gid() % inner4) * 4;
        if d2 {
            let v0 = x.load4(((o * 2) * inner + i) as u64);
            let v1 = x.load4(((o * 2 + 1) * inner + i) as u64);
            for q in 0..queries {
                let wb = ((o * queries + q) * 2) as u64;
                let w0 = w[wb];
                let w1 = w[wb + 1];
                let mut out4 = F32x4::zero();
                out4.x = v0.x * w0 + v1.x * w1;
                out4.y = v0.y * w0 + v1.y * w1;
                out4.z = v0.z * w0 + v1.z * w1;
                out4.w = v0.w * w0 + v1.w * w1;
                out.store4(((o * queries + q) * inner + i) as u64, out4);
            }
        } else {
            for q in 0..queries {
                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                let wb = (o * queries + q) * count;
                for t in 0..count {
                    let v = x.load4(((o * count + t) * inner + i) as u64);
                    let wt = w[(wb + t) as u64];
                    s0 += v.x * wt;
                    s1 += v.y * wt;
                    s2 += v.z * wt;
                    s3 += v.w * wt;
                }
                let mut out4 = F32x4::zero();
                out4.x = s0;
                out4.y = s1;
                out4.z = s2;
                out4.w = s3;
                out.store4(((o * queries + q) * inner + i) as u64, out4);
            }
        }
    } else {
        if gid() >= outer * inner {
            return;
        }
        let o = gid() / inner;
        let i = gid() % inner;
        for q in 0..queries {
            let mut sum = 0.0f32;
            let wb = (o * queries + q) * count;
            for t in 0..count {
                sum += x[((o * count + t) * inner + i) as u64] * w[(wb + t) as u64];
            }
            out[((o * queries + q) * inner + i) as u64] = sum;
        }
    }
}

/// Fused `reshape -> expand(queries) -> mix` over depth.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    mix_expand(
        self.x_form,
        self.w_form,
        self.out_form,
        self.inner.is_multiple_of(WIDE),
        self.count == 2,
    ),
    name = "mix_expand",
    threads = if self.inner.is_multiple_of(WIDE) {
        self.outer.times(self.inner / WIDE)
    } else {
        self.outer.times(self.inner)
    },
    work = self.outer.most() * self.queries * self.count * self.inner,
    accepts = mix_expand_accepts,
    emits = mix_expand_emits,
    source = mix_expand_source,
)]
struct MixExpand {
    outer: Extent,
    queries: usize,
    count: usize,
    inner: usize,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn mix_expand_accepts(k: &MixExpand, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn mix_expand_emits(k: &MixExpand, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn mix_expand_source(k: &MixExpand) -> Source {
    let wide = k.inner.is_multiple_of(WIDE);
    let d2 = k.count == 2;
    let body = mix_expand_ir(k.x_form, k.w_form, k.out_form, wide, d2);
    let tag = match (wide, d2) {
        (true, true) => "_x4_d2",
        (true, false) => "_x4",
        (false, _) => "",
    };
    let entry = match (k.x_form.name(), k.w_form.name(), k.out_form.name()) {
        ("f32", "f32", "f32") => format!("plan_mix_expand{tag}"),
        (xf, wf, of) => format!("plan_mix_expand{tag}_{xf}_{wf}_{of}"),
    };
    Source::named(body, entry)
}

/// Strips unshared reshape views above `t`.
pub(crate) fn strip_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

/// Peels an unshared depth `Concat` feeding a `Mix`.
pub(crate) fn peel_mix_concat(
    tree: &Tree,
    x_id: T,
    outer_len: usize,
    count: usize,
    inner: usize,
    x_form: &'static dyn Stored,
) -> Option<(T, T, usize, usize)> {
    let cur = strip_reshapes(tree, x_id);
    if tree.root(cur) || tree.node(cur).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let cat = tree.node(cur);
    let (a_id, b_id) = (cat.args[0], cat.args[1]);
    let (a, b) = (tree.node(a_id), tree.node(b_id));
    if plain(a.form).name() != x_form.name() || plain(b.form).name() != x_form.name() {
        return None;
    }
    let a_last = *a.shape.last()?;
    let b_last = *b.shape.last()?;
    if inner == 0 || !a_last.is_multiple_of(inner) || !b_last.is_multiple_of(inner) {
        return None;
    }
    let a_outer: usize = a.shape[..a.shape.len() - 1].iter().product();
    let b_outer: usize = b.shape[..b.shape.len() - 1].iter().product();
    let (count_a, count_b) = (a_last / inner, b_last / inner);
    if a_outer != outer_len || b_outer != outer_len || count_a + count_b != count {
        return None;
    }
    Some((a_id, b_id, count_a, count_b))
}

/// Axes before the mean fold into one, those after too.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let (axis, weights) = match node.term {
        Term::Op(Op::Mean(axis)) => (axis, None),
        Term::Op(Op::Mix(axis)) => (axis, node.args.get(1).copied()),
        _ => return None,
    };
    let axis = axis as usize;
    let x = tree.node(node.args[0]);
    let before = &x.extents[..axis];
    let outer = match before {
        [one] => *one,
        _ => Extent::Fixed(x.shape[..axis].iter().product()),
    };
    let outer_len: usize = x.shape[..axis].iter().product();
    let inner = x.shape[axis + 1..].iter().product();
    let x_form = plain(x.form);
    let w_form = weights.map_or(x_form, |wt| plain(tree.node(wt).form));
    let out_form = writable(node.form);
    if let (Some(wt), Extent::Fixed(count)) = (weights, x.extents[axis])
        && axis >= 1
        && !tree.root(node.args[0])
        && let Term::Op(Op::View(View::Expand { axis: exp_axis, .. })) =
            tree.node(node.args[0]).term
        && exp_axis as usize == axis - 1
    {
        let queries = x.shape[axis - 1];
        let rows_before = &x.extents[..axis - 1];
        let rows_ext = match rows_before {
            [one] => *one,
            _ => Extent::Fixed(x.shape[..axis - 1].iter().product()),
        };
        let rows_len: usize = x.shape[..axis - 1].iter().product();
        let src = strip_reshapes(tree, tree.node(node.args[0]).args[0]);
        if queries > 1
            && plain(tree.node(src).form).name() == x_form.name()
            && tree.elements(src) == rows_len * count * inner
        {
            let expanded = MixExpand {
                outer: rows_ext,
                queries,
                count,
                inner,
                x_form,
                w_form,
                out_form,
            };
            let out_len = rows_ext.most() * queries * inner;
            return Some(vec![Draft::new(expanded, [src, wt], out_len).choice(0)]);
        }
    }
    if let (Some(wt), Extent::Fixed(count)) = (weights, x.extents[axis])
        && let Some((a_id, b_id, count_a, count_b)) =
            peel_mix_concat(tree, node.args[0], outer_len, count, inner, x_form)
    {
        let fused = Mean {
            outer,
            count: Extent::Fixed(count_a),
            count_b,
            inner,
            weighted: true,
            joined: true,
            x_form,
            w_form,
            out_form,
        };
        return Some(vec![
            Draft::new(fused, [a_id, b_id, wt], outer.most() * inner).choice(0),
        ]);
    }
    let mean = Mean {
        outer,
        count: x.extents[axis],
        count_b: 0,
        inner,
        weighted: weights.is_some(),
        joined: false,
        x_form,
        w_form,
        out_form,
    };
    // Unused extra reads alias `x`.
    let reads = [node.args[0], node.args[0], weights.unwrap_or(node.args[0])];
    Some(vec![Draft::new(mean, reads, outer.most() * inner)])
}

tessera_lower::rule!("mean", propose);
