//! Fused 4-stream mHC CUDA lowering rules.

use crate::kit::{
    flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, strip_reshapes, with_cuda_define,
};
use base::Tune;
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

tessera_lower::knob_table! {
    kernel "mhc" as MhcTune;
    sinkhorn_min_blocks, knob 1..=12, unset;
    mix_min_blocks, knob 1..=5, unset;
}

fn bf16_mask(flags: &[bool]) -> u8 {
    flags
        .iter()
        .enumerate()
        .fold(0u8, |m, (i, &b)| m | (u8::from(b) << i))
}

fn is_swap_last2(order: &[u32], rank: usize) -> bool {
    order.len() == rank
        && rank >= 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
}

/// Peels a last-axis slice off `[.., 24]`.
fn peel_scaled_slice(tree: &Tree, t: T, rows: usize, start_v: u64, len: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return None;
    };
    if tree.eval(start) != Some(start_v) || n.shape.last() != Some(&len) {
        return None;
    }
    let src = n.args[0];
    let sn = tree.node(src);
    let rank = sn.shape.len();
    (rank >= 2
        && axis as usize == rank - 1
        && sn.shape[rank - 1] == 24
        && tree.elements(src) == rows * 24)
        .then_some(src)
}

#[derive(Clone, Copy, Debug)]
enum MhcKind {
    Sinkhorn(usize, f32, usize, usize),
    PostMix(usize, f32, bool, usize, f32, usize, usize),
    ScaleBias,
    PreMix(usize, f32, Option<f32>, usize),
}

/// Fused 4-stream mHC CUDA kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = Mhc::NAMES[self.kind_idx()],
    sizes = self.sizes(),
    work = self.work(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = mhc_accepts,
    emits = mhc_emits,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, 0, self.threads()) },
    source = mhc_source(self),
    launches = mhc_launches,
    load = mhc_load,
    load_key = self.key(),
    pdl,
)]
struct Mhc {
    kind: MhcKind,
    rows: usize,
    bf16: u8,
    port: &'static base::Port,
    tune: Tune,
    min_blocks: Option<usize>,
}

fn mhc_source(k: &Mhc) -> Source {
    let base = k.port.source(k.tune, Mhc::ENTRIES[k.kind_idx()]);
    let Some(mb) = k.min_blocks else {
        return base;
    };
    let def = if matches!(k.kind, MhcKind::Sinkhorn(..)) {
        "MHC_SINKHORN_MIN_BLOCKS"
    } else {
        "MHC_MIX_MIN_BLOCKS"
    };
    with_cuda_define(base, def, mb)
}

impl Mhc {
    const NAMES: [&'static str; 5] = [
        "cuda_mhc_sinkhorn",
        "cuda_mhc_post_mix",
        "cuda_mhc_scale_bias",
        "cuda_mhc_pre_mix",
        "cuda_mhc_pre_norm",
    ];
    const ENTRIES: [&'static str; 5] = [
        "tessera_mhc_sinkhorn",
        "tessera_mhc_post_mix",
        "tessera_mhc_scale_bias",
        "tessera_mhc_pre_mix",
        "tessera_mhc_pre_norm",
    ];

    fn kind_idx(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(..) => 0,
            MhcKind::PostMix(..) => 1,
            MhcKind::ScaleBias => 2,
            MhcKind::PreMix(_, _, None, _) => 3,
            MhcKind::PreMix(_, _, Some(_), _) => 4,
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.kind {
            MhcKind::Sinkhorn(iters, ..) => [self.rows, iters],
            MhcKind::PostMix(dim, ..) | MhcKind::PreMix(dim, ..) => [self.rows, dim],
            MhcKind::ScaleBias => [self.rows, 24],
        }
    }

    fn work(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(iters, ..) => self.rows * 16 * iters,
            MhcKind::PostMix(dim, ..) | MhcKind::PreMix(dim, ..) => self.rows * 4 * dim,
            MhcKind::ScaleBias => self.rows * 24 * 2,
        }
    }

    fn threads(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(..) => 128,
            MhcKind::PostMix(..) => 64,
            MhcKind::PreMix(_, _, Some(_), _) => 512,
            _ => 256,
        }
    }

    fn key(&self) -> u64 {
        let base = (
            self.kind_idx() as u8,
            self.rows,
            self.bf16,
            self.tune,
            self.min_blocks,
        );
        match self.kind {
            MhcKind::Sinkhorn(iters, _, stride, off) => load_key((base, iters, stride, off)),
            MhcKind::PostMix(dim, _, fused, it, _, st, of) => {
                load_key((base, dim, fused, it, st, of))
            }
            MhcKind::ScaleBias => load_key(base),
            MhcKind::PreMix(dim, _, _, stride) => load_key((base, dim, stride)),
        }
    }

    fn tuned(
        tree: &Tree,
        rows: usize,
        bf16: u8,
        port: &'static base::Port,
        kind: MhcKind,
        min_blocks: Option<usize>,
    ) -> Self {
        let tune = port.tune(&tree.knobs, &plan_target(tree, rows));
        Self {
            kind,
            rows,
            bf16,
            port,
            tune,
            min_blocks,
        }
    }
}

fn mhc_accepts(k: &Mhc, input: usize, form: &dyn Stored) -> bool {
    let n = match k.kind {
        MhcKind::Sinkhorn(..) => 1,
        MhcKind::PostMix(..) => 4,
        MhcKind::ScaleBias | MhcKind::PreMix(_, _, Some(_), _) => 3,
        MhcKind::PreMix(_, _, None, _) => 2,
    };
    input < n && form_bf16(form) == Some(flag_bf16(k.bf16, input as u8))
}

fn mhc_emits(k: &Mhc, form: &dyn Stored) -> bool {
    let bit = match k.kind {
        MhcKind::Sinkhorn(..) => 1,
        MhcKind::PostMix(..) => 4,
        MhcKind::ScaleBias | MhcKind::PreMix(..) => 3,
    };
    form_bf16(form) == Some(flag_bf16(k.bf16, bit))
}

fn post_grid(r: usize, dim: usize, m: u8) -> (bool, usize) {
    let v8 = (m & 19) == 19 && dim.is_multiple_of(8);
    let bpr = (dim / if v8 { 8 } else { 4 }).div_ceil(64).max(1);
    (v8, (r * bpr).max(1))
}

fn mhc_load(k: &Mhc, _: usize) -> Option<Load> {
    let (r, m, group, mut trip) = (k.rows, k.bf16, k.threads(), Ops::default());
    let (blocks, trips, rd, wr, flight) = match k.kind {
        MhcKind::Sinkhorn(it, ..) => {
            (trip.float, trip.special) = (4.0, 1.0);
            (
                r.div_ceil(8).max(1),
                it as f64,
                flag_bytes(m, 0, r * 16),
                flag_bytes(m, 1, r * 16),
                16.0,
            )
        }
        MhcKind::PostMix(dim, ..) => {
            let (v8, blks) = post_grid(r, dim, m);
            (trip.loads, trip.stores, trip.float, trip.width) =
                (2.0, 1.0, 20.0, if v8 { 8.0 } else { 4.0 });
            let rd = flag_bytes(m, 0, r * 4 * dim) + flag_bytes(m, 1, r * dim);
            (blks, 4.0, rd, flag_bytes(m, 4, r * 4 * dim), 32.0)
        }
        MhcKind::ScaleBias => {
            trip.float = 2.0;
            let n = (r * 24).max(1);
            (n.div_ceil(256), 1.0, (n * 2) as f64, (n * 2) as f64, 8.0)
        }
        MhcKind::PreMix(dim, _, None, _) => {
            (trip.loads, trip.stores, trip.float, trip.width) = (4.0, 1.0, 8.0, 4.0);
            (
                (r * (dim / 4)).div_ceil(256).max(1),
                1.0,
                flag_bytes(m, 0, r * 4 * dim),
                flag_bytes(m, 3, r * dim),
                16.0,
            )
        }
        MhcKind::PreMix(dim, _, Some(_), _) => {
            (trip.loads, trip.stores, trip.float, trip.width) = (5.0, 1.0, 12.0, 8.0);
            let rd = flag_bytes(m, 0, r * 4 * dim) + flag_bytes(m, 2, dim);
            (
                r.max(1),
                (dim / 8).div_ceil(512).max(1) as f64,
                rd,
                flag_bytes(m, 3, r * dim),
                24.0,
            )
        }
    };
    Some(Load {
        threads: blocks * group,
        group,
        trips,
        trip,
        reads: vec![rd],
        written: wr,
        flight,
        ..Load::default()
    })
}

fn mhc_launches(k: &Mhc, step: &Step) -> Vec<Launch> {
    let r = k.rows;
    let (n_rd, extra, blocks): (usize, Vec<Arg>, usize) = match &k.kind {
        MhcKind::Sinkhorn(it, eps, st, of) => (
            1,
            vec![
                Arg::count(r),
                Arg::count(*it),
                Arg::value(eps),
                Arg::count(*st),
                Arg::count(*of),
            ],
            r.div_ceil(8).max(1),
        ),
        MhcKind::PostMix(dim, sc, fu, it, se, st, of) => (
            4,
            vec![
                Arg::count(r),
                Arg::count(*dim),
                Arg::value(sc),
                Arg::count(usize::from(*fu)),
                Arg::count(*it),
                Arg::value(se),
                Arg::count(*st),
                Arg::count(*of),
            ],
            post_grid(r, *dim, k.bf16).1,
        ),
        MhcKind::ScaleBias => (3, vec![Arg::count(r)], (r * 24).max(1).div_ceil(256)),
        MhcKind::PreMix(dim, hc, Some(ne), st) => (
            3,
            vec![
                Arg::count(r),
                Arg::count(*dim),
                Arg::value(hc),
                Arg::value(ne),
                Arg::count(*st),
            ],
            r.max(1),
        ),
        MhcKind::PreMix(dim, hc, None, st) => (
            2,
            vec![
                Arg::count(r),
                Arg::count(*dim),
                Arg::value(hc),
                Arg::count(*st),
            ],
            (r * (dim / 4)).div_ceil(256).max(1),
        ),
    };
    let mut args: Vec<Arg> = (0..n_rd).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.extend(extra);
    args.push(Arg::count(usize::from(k.bf16)));
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), k.threads()),
    }]
}

fn match_sinkhorn(tree: &Tree, at: T) -> Option<(T, usize, usize, f32, usize, usize)> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::UnitSum) || rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let (mut cur, mut steps) = (at, 0usize);
    while tree.node(cur).term == Term::Stage(Stage::UnitSum) {
        if cur != at && tree.root(cur) {
            return None;
        }
        steps += 1;
        let perm = tree.node(cur).args[0];
        let Term::Op(Op::View(View::Permute(order))) = &tree.node(perm).term else {
            return None;
        };
        if tree.root(perm) || !is_swap_last2(order, rank) {
            return None;
        }
        cur = tree.node(perm).args[0];
    }
    if steps == 0 || steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let raw = strip_reshapes(tree, tree.node(sm).args[0]);
    let rows: usize = end.shape[..rank - 2].iter().product();
    let (src, stride, off) =
        peel_scaled_slice(tree, raw, rows, 8, 16).map_or((raw, 16, 0), |s| (s, 24, 8));
    Some((src, rows, steps.div_ceil(2), eps, stride, off))
}

fn propose_sinkhorn(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let out_b = form_bf16(writable(tree.node(at).form))?;
    let (src, rows, iters, eps, stride, off) = match_sinkhorn(tree, at)?;
    let mask = bf16_mask(&[form_bf16(tree.node(src).form)?, out_b]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).sinkhorn_min_blocks();
    let kind = MhcKind::Sinkhorn(iters, eps, stride, off);
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, mask, port, kind, mb),
        [src],
        rows * 16,
    )])
}

fn match_mixed(tree: &Tree, t: T, rows: usize, dim: usize, rank: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if tree.root(t) || n.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (comb_t, h_t) = (n.args[0], n.args[1]);
    let cs = &tree.node(comb_t).shape;
    if cs.len() != rank
        || cs[rank - 2..] != [4, 4]
        || cs[..rank - 2].iter().product::<usize>() != rows
    {
        return None;
    }
    let Term::Op(Op::View(View::Permute(order))) = &tree.node(h_t).term else {
        return None;
    };
    if tree.root(h_t) || !is_swap_last2(order, rank) {
        return None;
    }
    let hyper = tree.node(h_t).args[0];
    let hs = &tree.node(hyper).shape;
    (hs.len() == rank
        && hs[rank - 2..] == [4, dim]
        && hs[..rank - 2].iter().product::<usize>() == rows)
        .then_some((hyper, comb_t))
}

fn match_scaled_y(tree: &Tree, t: T, rows: usize, dim: usize, rank: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if tree.root(t) || n.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let peel_exp = |id: T, want: usize| match tree.node(id).term {
        Term::Op(Op::View(View::Expand { axis, .. }))
            if !tree.root(id) && axis as usize == want =>
        {
            Some(strip_reshapes(tree, tree.node(id).args[0]))
        }
        _ => None,
    };
    let try_pair = |yc: T, pc: T| -> Option<(T, T)> {
        let (y, p) = (peel_exp(yc, rank - 2)?, peel_exp(pc, rank - 1)?);
        (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
    };
    try_pair(n.args[0], n.args[1]).or_else(|| try_pair(n.args[1], n.args[0]))
}

fn peel_post(tree: &Tree, post: T, rows: usize) -> Option<(T, f32)> {
    if tree.root(post) {
        return None;
    }
    let Term::Stage(Stage::Scale(scale)) = tree.node(post).term else {
        return None;
    };
    let sl = tree.inner(
        tree.node(post).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    Some((peel_scaled_slice(tree, sl, rows, 4, 4)?, scale))
}

fn propose_post_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let pair = |mt, st| {
        Some((
            match_mixed(tree, mt, rows, dim, rank)?,
            match_scaled_y(tree, st, rows, dim, rank)?,
        ))
    };
    let ((hyper, comb_t), (y, raw_post)) =
        pair(end.args[0], end.args[1]).or_else(|| pair(end.args[1], end.args[0]))?;
    let (post, scale, fused) =
        peel_post(tree, raw_post, rows).map_or((raw_post, 0.0, false), |(s, sc)| (s, sc, true));
    let (comb_in, sh_it, sh_eps, sh_st, sh_off) = if !tree.root(comb_t)
        && let Some((src, r2, it, eps, st, of)) = match_sinkhorn(tree, comb_t)
        && r2 == rows
    {
        (src, it, eps, st, of)
    } else {
        (comb_t, 0, 0.0, 16, 0)
    };
    let mask = bf16_mask(&[
        form_bf16(tree.node(hyper).form)?,
        form_bf16(tree.node(y).form)?,
        form_bf16(tree.node(post).form)?,
        form_bf16(tree.node(comb_in).form)?,
        form_bf16(writable(end.form))?,
    ]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    let kind = MhcKind::PostMix(dim, scale, fused, sh_it, sh_eps, sh_st, sh_off);
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, mask, port, kind, mb),
        [hyper, y, post, comb_in],
        rows * 4 * dim,
    )])
}

/// Matches fused `hyper.mix` with sigmoid weights.
fn match_pre_mix(tree: &Tree, at: T) -> Option<(T, T, usize, usize, f32, usize)> {
    let n = tree.node(at);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let (hyper, pre) = (n.args[0], n.args[1]);
    let hs = &tree.node(hyper).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let (dim, rows): (usize, usize) = (hs[rank - 1], hs[..rank - 2].iter().product());
    if dim == 0 || !dim.is_multiple_of(4) || rows == 0 || tree.root(pre) {
        return None;
    }
    let Term::Stage(Stage::Shift(hc_eps)) = tree.node(pre).term else {
        return None;
    };
    let sl = tree.inner(
        tree.node(pre).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    let (scaled, stride) = peel_scaled_slice(tree, sl, rows, 0, 4).map_or_else(
        || (tree.elements(sl) == rows * 4).then_some((sl, 4)),
        |s| Some((s, 24)),
    )?;
    Some((hyper, scaled, rows, dim, hc_eps, stride))
}

fn propose_pre_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let (mix_t, norm) = match end.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if tree.root(end.args[0]) {
                return None;
            }
            (
                end.args[0],
                Some((strip_broadcast_views(tree, end.args[1]), eps)),
            )
        }
        _ => (at, None),
    };
    let (hyper, scaled, rows, dim, hc_eps, stride) = match_pre_mix(tree, mix_t)?;
    let (g_b, norm_eps) = match norm {
        Some((g, eps)) => (tree.node(g).shape == [dim])
            .then(|| (form_bf16(tree.node(g).form), Some(eps)))
            .and_then(|(b, e)| Some((b?, e)))?,
        None => (false, None),
    };
    let mask = bf16_mask(&[
        form_bf16(tree.node(hyper).form)?,
        form_bf16(tree.node(scaled).form)?,
        g_b,
        form_bf16(writable(end.form))?,
    ]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    let k = Mhc::tuned(
        tree,
        rows,
        mask,
        port,
        MhcKind::PreMix(dim, hc_eps, norm_eps, stride),
        mb,
    );
    let draft = match norm {
        Some((g, _)) => Draft::new(k, [hyper, scaled, g], rows * dim),
        None => Draft::new(k, [hyper, scaled], rows * dim),
    };
    Some(vec![draft])
}

fn strip_broadcast_views(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn match_scale_slice(tree: &Tree, t: T, want_start: u64, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    if !matches!(n.term, Term::Op(Op::View(View::Expand { axis: 0, .. }))) || n.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(n.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if *start != tessera_graph::DimExpr::Const(want_start)
        || sl.shape != [1]
        || tree.node(sc).shape != [3]
    {
        return None;
    }
    let inner = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(inner).shape == [3]).then_some(inner)
}

fn match_hc_scales(tree: &Tree, t: T) -> Option<T> {
    let n2 = tree.node(strip_broadcast_views(tree, t));
    if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
        return None;
    }
    let n1 = tree.node(n2.args[0]);
    if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
        return None;
    }
    let (s0, s1, s2) = (
        match_scale_slice(tree, n1.args[0], 0, 4)?,
        match_scale_slice(tree, n1.args[1], 1, 4)?,
        match_scale_slice(tree, n2.args[1], 2, 16)?,
    );
    (s0 == s1 && s1 == s2).then_some(s0)
}

fn propose_scale_bias(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let try_pair = |mul_t: T, bias_t: T| -> Option<(T, T, T)> {
        let (base, mn) = (strip_broadcast_views(tree, bias_t), tree.node(mul_t));
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let (ma, mb) = (mn.args[0], mn.args[1]);
        let (proj, scale) = match_hc_scales(tree, mb)
            .map(|s| (ma, s))
            .or_else(|| match_hc_scales(tree, ma).map(|s| (mb, s)))?;
        (tree.elements(proj) == rows * 24).then_some((proj, scale, base))
    };
    let (proj, scale, base) =
        try_pair(end.args[0], end.args[1]).or_else(|| try_pair(end.args[1], end.args[0]))?;
    let mask = bf16_mask(&[
        form_bf16(tree.node(proj).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(end.form))?,
    ]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, mask, port, MhcKind::ScaleBias, mb),
        [proj, scale, base],
        rows * 24,
    )])
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_sinkhorn(tree, at, port)
        .or_else(|| propose_post_mix(tree, at, port))
        .or_else(|| propose_scale_bias(tree, at, port))
        .or_else(|| propose_pre_mix(tree, at, port))
        .map(Ok)
}

kernel_file! {
    file = "mhc.cu",
    rule = "cuda_mhc",
    check = check,
    concrete {
        sinkhorn_threads: MHC_SINKHORN_THREADS = 128;
        mix_threads: MHC_MIX_THREADS = 256;
        post_threads: MHC_POST_THREADS = 64;
        pre_threads: MHC_PRE_THREADS = 512;
    }
}
