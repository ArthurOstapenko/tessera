//! Fused intra-threadgroup depth attention residual kernels on Metal.

use tessera_graph::{Op, Order, Stage, View};
use tessera_kernels::mean::{peel_mix_concat, strip_reshapes};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Backend, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term,
    Tree,
};

const METAL_LACKS: &[Backend] = &[Backend::Cuda, Backend::Rocm];
const ATTN_RES_MAX_PREV: usize = 31;
const WIDE: usize = 4;
const METAL_ATTN_RES: &str = include_str!("attn_res_metal.metal");

/// Fused depth attention residual on Metal.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.queries == 3 { "attn_res_metal_n3" } else { "attn_res_metal" },
    sizes = [self.outer.most(), self.queries, self.prev, self.width],
    work = self.outer.most() * self.queries * (self.prev + 1) * self.width,
    guess = GUESS * 0.5,
    order = Order::PerConfig,
    accepts = attn_res_accepts,
    emits = attn_res_emits,
    needs = attn_res_needs(self),
    source = attn_res_source(self),
    launches = attn_res_launches,
    load = attn_res_load,
    load_key = tessera_lower::load_key((
        self.outer.most(),
        self.queries,
        self.prev,
        self.width,
        self.rms_last,
        self.q_bf16,
    )),
)]
struct AttnResMetal {
    outer: Extent,
    queries: usize,
    prev: usize,
    width: usize,
    eps: f32,
    scale: f32,
    rms_last: bool,
    q_bf16: bool,
}

fn attn_res_accepts(k: &AttnResMetal, input: usize, form: &dyn Stored) -> bool {
    match input {
        2 if k.q_bf16 => form.name() == BF16_FORM.name(),
        _ => form.name() == F32_FORM.name(),
    }
}

fn attn_res_emits(_: &AttnResMetal, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn attn_res_needs(k: &AttnResMetal) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: if k.queries == 3 { 3492 } else { 1188 },
        group_threads: 288,
        compiler: true,
        msl_bfloat: true,
        lacks: METAL_LACKS,
        ..Needs::default()
    }
}

fn attn_res_source(k: &AttnResMetal) -> Source {
    Source::metal(
        METAL_ATTN_RES,
        if k.queries == 3 {
            "attn_res_metal_n3"
        } else {
            "attn_res_metal_n1"
        },
    )
}

fn attn_res_launches(k: &AttnResMetal, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.outer.most(),
        down: 1,
        threads: 288,
    };
    let flags = usize::from(k.rms_last) | (usize::from(k.q_bf16) << 1);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::size(k.outer),
            Arg::count(k.prev),
            Arg::count(k.width),
            Arg::value(&k.eps),
            Arg::value(&k.scale),
            Arg::count(flags),
        ],
        shape,
    }]
}

fn attn_res_load(k: &AttnResMetal, _: usize) -> Option<Load> {
    let outer = k.outer.most();
    let q_elem = if k.q_bf16 { 2 } else { 4 };
    Some(Load {
        threads: outer * 288,
        group: 288,
        trips: (k.prev + 1) as f64,
        reads: vec![
            (4 * outer * k.prev * k.width) as f64,
            (4 * outer * k.width) as f64,
            (q_elem * k.queries * k.width) as f64,
        ],
        written: (4 * outer * k.queries * k.width) as f64,
        flight: 64.0,
        group_bytes: if k.queries == 3 { 3492.0 } else { 1188.0 },
        ..Load::default()
    })
}

/// Verifies the `[outer, depth, queries] -> [outer, queries, depth]` score transpose.
fn peel_score_transpose(
    tree: &Tree,
    at: T,
    outer_len: usize,
    depth: usize,
    queries: usize,
) -> Option<T> {
    if !tree.root(at)
        && let Term::Op(Op::View(View::Permute(order))) = &tree.node(at).term
    {
        let src = tree.node(at).args[0];
        let shape = &tree.node(src).shape;
        let rank = shape.len();
        if rank < 2
            || order.len() != rank
            || !(0..rank - 2).all(|i| order[i] == i as u32)
            || order[rank - 2] != (rank - 1) as u32
            || order[rank - 1] != (rank - 2) as u32
            || shape[rank - 2] != depth
            || shape[rank - 1] != queries
            || shape[..rank - 2].iter().product::<usize>() != outer_len
        {
            return None;
        }
        return Some(strip_reshapes(tree, src));
    }
    if queries == 1
        && tree.node(at).shape.last() == Some(&depth)
        && tree.elements(at) == outer_len * depth
    {
        return Some(strip_reshapes(tree, at));
    }
    None
}

/// Matches depth-attention score and softmax chain feeding `Mix`.
#[allow(clippy::too_many_arguments)]
fn match_attn_res(
    tree: &Tree,
    w_id: T,
    joined: T,
    last: T,
    outer_len: usize,
    prev: usize,
    inner: usize,
    queries: usize,
) -> Option<(T, f32, bool)> {
    let mut cur = strip_reshapes(tree, w_id);
    if queries == 1
        && !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term
    {
        if tree.eval(start) != Some(0) || tree.node(cur).shape[*axis as usize] != 1 {
            return None;
        }
        cur = strip_reshapes(tree, tree.node(cur).args[0]);
    }
    if tree.root(cur) || tree.node(cur).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    cur = tree.node(cur).args[0];
    let scale = match tree.node(cur).term {
        Term::Stage(Stage::Scale(s)) if !tree.root(cur) => s,
        _ => return None,
    };
    cur = peel_score_transpose(tree, tree.node(cur).args[0], outer_len, prev + 1, queries)?;
    if tree.root(cur) || tree.node(cur).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let c0 = tree.node(cur).args[0];
    let c1 = tree.node(cur).args[1];
    if tree.node(c0).shape.last() != Some(&(prev * queries))
        || tree.node(c1).shape.last() != Some(&queries)
    {
        return None;
    }
    let s_prev = strip_reshapes(tree, c0);
    let s_last = strip_reshapes(tree, c1);
    if tree.root(s_prev)
        || tree.root(s_last)
        || tree.node(s_prev).term != Term::Op(Op::Matmul)
        || tree.node(s_last).term != Term::Op(Op::Matmul)
    {
        return None;
    }
    if tree.elements(s_prev) != outer_len * prev * queries
        || tree.elements(s_last) != outer_len * queries
    {
        return None;
    }
    let query = tree.node(s_prev).args[1];
    if tree.node(s_last).args[1] != query
        || strip_reshapes(tree, tree.node(s_prev).args[0]) != joined
        || strip_reshapes(tree, tree.node(s_last).args[0]) != last
        || tree.elements(query) != queries * inner
    {
        return None;
    }
    let q_form = plain(tree.node(query).form).name();
    let q_bf16 = match q_form {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    Some((query, scale, q_bf16))
}

#[allow(clippy::too_many_arguments)]
fn build_drafts(
    tree: &Tree,
    outer: Extent,
    queries: usize,
    a_id: T,
    b_id: T,
    count_a: usize,
    width: usize,
    query: T,
    scale: f32,
    q_bf16: bool,
    out_len: usize,
) -> Vec<Draft> {
    let mut drafts = Vec::new();
    if let Term::Stage(Stage::Rms { eps }) = tree.node(b_id).term
        && plain(tree.node(tree.node(b_id).args[0]).form).name() == "f32"
    {
        let partial = tree.node(b_id).args[0];
        let ar_rms = AttnResMetal {
            outer,
            queries,
            prev: count_a,
            width,
            eps,
            scale,
            rms_last: true,
            q_bf16,
        };
        drafts.push(Draft::new(ar_rms, [a_id, partial, query], out_len).choice(0));
    }
    let ar = AttnResMetal {
        outer,
        queries,
        prev: count_a,
        width,
        eps: 0.0,
        scale,
        rms_last: false,
        q_bf16,
    };
    drafts.push(Draft::new(ar, [a_id, b_id, query], out_len).choice(1));
    drafts
}

/// Proposes fused depth attention residual drafts on Metal.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    let wt = *node.args.get(1)?;
    let axis = axis as usize;
    let x = tree.node(node.args[0]);
    let Extent::Fixed(count) = x.extents[axis] else {
        return None;
    };
    let inner: usize = x.shape[axis + 1..].iter().product();
    let x_form = plain(x.form);
    let w_form = plain(tree.node(wt).form);
    let out_form = writable(node.form);
    if !inner.is_multiple_of(WIDE)
        || x_form.name() != "f32"
        || w_form.name() != "f32"
        || out_form.name() != "f32"
    {
        return None;
    }
    if axis >= 1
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
        if queries == 3
            && tree.elements(src) == rows_len * count * inner
            && let Some((a_id, b_id, count_a, count_b)) =
                peel_mix_concat(tree, src, rows_len, count, inner, x_form)
            && count_b == 1
            && (1..=ATTN_RES_MAX_PREV).contains(&count_a)
            && let Some((query, scale, q_bf16)) =
                match_attn_res(tree, wt, a_id, b_id, rows_len, count_a, inner, 3)
        {
            let out_len = rows_ext.most() * 3 * inner;
            return Some(build_drafts(
                tree, rows_ext, 3, a_id, b_id, count_a, inner, query, scale, q_bf16, out_len,
            ));
        }
        return None;
    }
    let before = &x.extents[..axis];
    let outer = match before {
        [one] => *one,
        _ => Extent::Fixed(x.shape[..axis].iter().product()),
    };
    let outer_len: usize = x.shape[..axis].iter().product();
    let (a_id, b_id, count_a, count_b) =
        peel_mix_concat(tree, node.args[0], outer_len, count, inner, x_form)?;
    if count_b != 1 || !(1..=ATTN_RES_MAX_PREV).contains(&count_a) {
        return None;
    }
    let (query, scale, q_bf16) =
        match_attn_res(tree, wt, a_id, b_id, outer_len, count_a, inner, 1)?;
    let out_len = outer.most() * inner;
    Some(build_drafts(
        tree, outer, 1, a_id, b_id, count_a, inner, query, scale, q_bf16, out_len,
    ))
}

tessera_lower::rule!("attn_res_metal", propose);
