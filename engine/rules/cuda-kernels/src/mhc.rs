//! Fused 4-stream mHC Sinkhorn and mix kernels.

use crate::kit::{form_bf16, kernel_file, plan_target, strip_reshapes, with_cuda_define};
use base::Tune;
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order, Stage, View};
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

fn form_matches(is_bf16: bool, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(is_bf16)
}

fn is_swap_last2(order: &[u32], rank: usize) -> bool {
    if order.len() != rank || rank < 2 {
        return false;
    }
    for (i, &ax) in order.iter().enumerate().take(rank - 2) {
        if ax as usize != i {
            return false;
        }
    }
    order[rank - 2] as usize == rank - 1 && order[rank - 1] as usize == rank - 2
}

#[derive(Clone, Copy, Debug)]
enum MhcKind {
    Sinkhorn {
        rows: usize,
        iters: usize,
        eps: f32,
        bf16: [bool; 2],
    },
    PostMix {
        rows: usize,
        dim: usize,
        bf16: [bool; 5],
    },
    ScaleBias {
        rows: usize,
        bf16: [bool; 4],
    },
}

/// Fused 4-stream mHC Sinkhorn, post-mix, or scale-bias kernel.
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
)]
struct Mhc {
    kind: MhcKind,
    port: &'static base::Port,
    tune: Tune,
    min_blocks: Option<usize>,
}

fn mhc_source(k: &Mhc) -> Source {
    let base = k.port.source(k.tune, Mhc::ENTRIES[k.kind_idx()]);
    let Some(mb) = k.min_blocks else {
        return base;
    };
    let def = match k.kind {
        MhcKind::Sinkhorn { .. } => "MHC_SINKHORN_MIN_BLOCKS",
        MhcKind::PostMix { .. } | MhcKind::ScaleBias { .. } => "MHC_MIX_MIN_BLOCKS",
    };
    with_cuda_define(base, def, mb)
}

impl Mhc {
    const NAMES: [&'static str; 3] = [
        "cuda_mhc_sinkhorn",
        "cuda_mhc_post_mix",
        "cuda_mhc_scale_bias",
    ];
    const ENTRIES: [&'static str; 3] = [
        "tessera_mhc_sinkhorn",
        "tessera_mhc_post_mix",
        "tessera_mhc_scale_bias",
    ];
    fn kind_idx(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { .. } => 0,
            MhcKind::PostMix { .. } => 1,
            MhcKind::ScaleBias { .. } => 2,
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.kind {
            MhcKind::Sinkhorn { rows, iters, .. } => [rows, iters],
            MhcKind::PostMix { rows, dim, .. } => [rows, dim],
            MhcKind::ScaleBias { rows, .. } => [rows, 24],
        }
    }

    fn work(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { rows, iters, .. } => rows * 16 * iters,
            MhcKind::PostMix { rows, dim, .. } => rows * 4 * dim,
            MhcKind::ScaleBias { rows, .. } => rows * 24 * 2,
        }
    }

    fn threads(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn { .. } => 128,
            MhcKind::PostMix { .. } | MhcKind::ScaleBias { .. } => 256,
        }
    }

    fn key(&self) -> u64 {
        let t = (self.tune, self.min_blocks);
        match self.kind {
            MhcKind::Sinkhorn {
                rows, iters, bf16, ..
            } => load_key((0u8, rows, iters, bf16, t)),
            MhcKind::PostMix { rows, dim, bf16 } => load_key((1u8, rows, dim, bf16, t)),
            MhcKind::ScaleBias { rows, bf16 } => load_key((2u8, rows, bf16, t)),
        }
    }
    fn tuned(
        tree: &Tree,
        rows: usize,
        port: &'static base::Port,
        kind: MhcKind,
        min_blocks: Option<usize>,
    ) -> Self {
        let tune = port.tune(&tree.knobs, &plan_target(tree, rows));
        Self {
            kind,
            port,
            tune,
            min_blocks,
        }
    }
}

fn mhc_accepts(k: &Mhc, input: usize, form: &dyn Stored) -> bool {
    let flag = match k.kind {
        MhcKind::Sinkhorn { bf16, .. } => (input == 0).then(|| bf16[0]),
        MhcKind::PostMix { bf16, .. } => (input < 4).then(|| bf16[input]),
        MhcKind::ScaleBias { bf16, .. } => (input < 3).then(|| bf16[input]),
    };
    flag.is_some_and(|b| form_matches(b, form))
}

fn mhc_emits(k: &Mhc, form: &dyn Stored) -> bool {
    let out_bf16 = match k.kind {
        MhcKind::Sinkhorn { bf16, .. } => bf16[1],
        MhcKind::PostMix { bf16, .. } => bf16[4],
        MhcKind::ScaleBias { bf16, .. } => bf16[3],
    };
    form_matches(out_bf16, form)
}

fn mhc_load(k: &Mhc, _: usize) -> Option<Load> {
    let b = |bf16: bool| if bf16 { 2.0 } else { 4.0 };
    let mut trip = Ops::default();
    let (threads, group, trips, reads, written, flight) = match k.kind {
        MhcKind::Sinkhorn {
            rows, iters, bf16, ..
        } => {
            (trip.float, trip.special) = (8.0, 2.0);
            let e = (rows * 16) as f64;
            (
                rows.div_ceil(8) * 128,
                128,
                iters as f64,
                e * b(bf16[0]),
                e * b(bf16[1]),
                16.0,
            )
        }
        MhcKind::PostMix { rows, dim, bf16 } => {
            (trip.loads, trip.stores, trip.float, trip.width) = (2.0, 1.0, 20.0, 4.0);
            let rd = (rows * 4 * dim) as f64 * b(bf16[0]) + (rows * dim) as f64 * b(bf16[1]);
            let thr = (rows * (dim / 4)).div_ceil(256) * 256;
            (
                thr,
                256,
                4.0,
                rd,
                (rows * 4 * dim) as f64 * b(bf16[4]),
                32.0,
            )
        }
        MhcKind::ScaleBias { rows, .. } => {
            trip.float = 2.0;
            let total = (rows * 24).max(1);
            let bytes = (total * 2) as f64;
            (total.div_ceil(256) * 256, 256, 1.0, bytes, bytes, 8.0)
        }
    };
    Some(Load {
        threads,
        group,
        trips,
        trip,
        reads: vec![reads],
        written,
        flight,
        ..Load::default()
    })
}

fn mhc_launches(k: &Mhc, step: &Step) -> Vec<Launch> {
    let (n_rd, extra, flags, blocks, threads): (usize, Vec<Arg>, &[bool], usize, usize) =
        match &k.kind {
            MhcKind::Sinkhorn {
                rows,
                iters,
                eps,
                bf16,
            } => (
                1,
                vec![Arg::count(*rows), Arg::count(*iters), Arg::value(eps)],
                bf16,
                rows.div_ceil(8).max(1),
                128,
            ),
            MhcKind::PostMix { rows, dim, bf16 } => (
                4,
                vec![Arg::count(*rows), Arg::count(*dim)],
                bf16,
                (rows * (dim / 4)).div_ceil(256).max(1),
                256,
            ),
            MhcKind::ScaleBias { rows, bf16 } => (
                3,
                vec![Arg::count(*rows)],
                bf16,
                (rows * 24).max(1).div_ceil(256),
                256,
            ),
        };
    let mut args: Vec<Arg> = (0..n_rd).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.extend(extra);
    args.extend(flags.iter().map(|&b| Arg::count(usize::from(b))));
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn propose_sinkhorn(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::UnitSum) || rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let out_bf16 = form_bf16(writable(end.form))?;

    // Walk backwards through alternating UnitSum <- Permute(swap last 2).
    let (mut cur, mut unit_steps) = (at, 0usize);
    while tree.node(cur).term == Term::Stage(Stage::UnitSum) {
        if cur != at && tree.root(cur) {
            return None;
        }
        unit_steps += 1;
        let perm = tree.node(cur).args[0];
        let pn = tree.node(perm);
        let Term::Op(Op::View(View::Permute(order))) = &pn.term else {
            return None;
        };
        if tree.root(perm) || !is_swap_last2(order, rank) {
            return None;
        }
        cur = pn.args[0];
    }
    if unit_steps == 0 || unit_steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let iters = unit_steps.div_ceil(2);
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let src = strip_reshapes(tree, tree.node(sm).args[0]);
    let in_bf16 = form_bf16(tree.node(src).form)?;
    let rows: usize = end.shape[..rank - 2].iter().product();
    let min_blocks = MhcTune::at(&tree.knobs, plan_target(tree, rows)).sinkhorn_min_blocks();
    let kind = MhcKind::Sinkhorn {
        rows,
        iters,
        eps,
        bf16: [in_bf16, out_bf16],
    };
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, port, kind, min_blocks),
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
    let hn = tree.node(h_t);
    let Term::Op(Op::View(View::Permute(order))) = &hn.term else {
        return None;
    };
    if tree.root(h_t) || !is_swap_last2(order, rank) {
        return None;
    }
    let hyper = hn.args[0];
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
    let peel_exp = |id: T, want_axis: usize| -> Option<T> {
        let en = tree.node(id);
        match en.term {
            Term::Op(Op::View(View::Expand { axis, .. }))
                if !tree.root(id) && axis as usize == want_axis =>
            {
                Some(strip_reshapes(tree, en.args[0]))
            }
            _ => None,
        }
    };
    let (a, b) = (n.args[0], n.args[1]);
    let try_pair = |y_cand: T, p_cand: T| -> Option<(T, T)> {
        let (y, p) = (peel_exp(y_cand, rank - 2)?, peel_exp(p_cand, rank - 1)?);
        (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
    };
    try_pair(a, b).or_else(|| try_pair(b, a))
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
    let (a, b) = (end.args[0], end.args[1]);
    let pair = |m_t, s_t| {
        Some((
            match_mixed(tree, m_t, rows, dim, rank)?,
            match_scaled_y(tree, s_t, rows, dim, rank)?,
        ))
    };
    let ((hyper, comb_t), (y, post)) = pair(a, b).or_else(|| pair(b, a))?;
    let bf16 = [
        form_bf16(tree.node(hyper).form)?,
        form_bf16(tree.node(y).form)?,
        form_bf16(tree.node(post).form)?,
        form_bf16(tree.node(comb_t).form)?,
        form_bf16(writable(end.form))?,
    ];
    let min_blocks = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    let kind = MhcKind::PostMix { rows, dim, bf16 };
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, port, kind, min_blocks),
        [hyper, y, post, comb_t],
        rows * 4 * dim,
    )])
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
    let (n1, comb_s) = (tree.node(n2.args[0]), n2.args[1]);
    if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
        return None;
    }
    let s0 = match_scale_slice(tree, n1.args[0], 0, 4)?;
    let s1 = match_scale_slice(tree, n1.args[1], 1, 4)?;
    let s2 = match_scale_slice(tree, comb_s, 2, 16)?;
    (s0 == s1 && s1 == s2).then_some(s0)
}

fn propose_scale_bias(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let (a, b) = (end.args[0], end.args[1]);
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
    let (proj, scale, base) = try_pair(a, b).or_else(|| try_pair(b, a))?;
    let bf16 = [
        form_bf16(tree.node(proj).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(end.form))?,
    ];
    let min_blocks = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    let kernel = Mhc::tuned(
        tree,
        rows,
        port,
        MhcKind::ScaleBias { rows, bf16 },
        min_blocks,
    );
    Some(vec![Draft::new(kernel, [proj, scale, base], rows * 24)])
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_sinkhorn(tree, at, port)
        .or_else(|| propose_post_mix(tree, at, port))
        .or_else(|| propose_scale_bias(tree, at, port))
        .map(Ok)
}

kernel_file! {
    file = "mhc.cu",
    rule = "cuda_mhc",
    check = check,
    concrete {
        sinkhorn_threads: MHC_SINKHORN_THREADS = 128;
        mix_threads: MHC_MIX_THREADS = 256;
    }
}
