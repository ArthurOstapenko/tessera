//! The small graph over two ranks matches one rank.

use super::{Spec, host, runs};
use tessera_graph::{
    DType, Dim, Entry, EntryKind, Graph, Node, NodeId, Numerics, Op, Output, Parts, PathSeg,
    Placement, Port, Role, Row, Stage, View as GraphView, Weight as GraphWeight, infer, verify,
};
use tessera_graph_passes::{MoeShard, Sharded, own_rows, shard, shard_mode, shard_with};
use tessera_interp::{Tensor, run, run_parts, run_ranks};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Device, Link, Pins, Platform, Settings, View, Weight, lower};
use tessera_run_rank::Loopback;
use tessera_testkit::{Noise, fill, max_abs_diff, weights, weights_with};
use tessera_trace::DimName::{Context, Hidden, Rows, Seqs, Vocab};
use tessera_trace::{DimName, TensorType};

const SIZES: [(DimName, u64); 2] = [(Seqs, 1), (Context, 8)];
const RANKS: usize = 2;

/// Two GPU zones, linked both ways.
pub fn pair() -> Cluster {
    Cluster::two("a", "b")
}

/// `n` GPU zones, each linked to every other.
fn mesh(n: usize) -> Cluster {
    let mut cluster = pair();
    let link = cluster.links[0];
    for to in 2..n {
        let zone = cluster.zones[0].clone();
        cluster.add(zone);
        for from in 0..to {
            cluster.links.push(Link { from, to, ..link });
            let (from, to) = (to, from);
            cluster.links.push(Link { from, to, ..link });
        }
    }
    cluster
}

/// Within a thousandth of the largest value.
fn close(label: &str, got: &Tensor, want: &Tensor) {
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let off = max_abs_diff(got, want) / scale;
    assert!(off < 1e-3, "{label}: off {off:e}");
}

/// Sharded, the interpreter and the plans over two ranks agree.
pub fn shards(spec: &Spec) {
    let Some(small) = spec.small else { return };
    let g = small();
    let sharded = shard(&g, &Parts::even(RANKS))
        .unwrap()
        .graph
        .wired(tessera_graph::DType::F32);
    let mut noise = Noise(5);
    let mut draw = |ty: &TensorType| fill(&g, ty, &SIZES, &mut noise).unwrap();
    // As bf16, so each rank can load its part packed.
    let half = |t: Tensor| Tensor::f32(t.shape.clone(), BF16_FORM.roundtrip(t.floats().unwrap()));
    let weights: Vec<Tensor> = g.weights.iter().map(|w| half(draw(&w.ty))).collect();
    let inputs: Vec<Tensor> = g.entries[0].inputs.iter().map(|p| draw(&p.ty)).collect();
    // Each rank holds its own matrices of every set.
    for w in sharded.weights.iter().filter(|w| w.ty.rank() == 3) {
        assert_eq!(w.ty.placement, Placement::split(0), "{:?}", w.path);
    }
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let two = run_ranks(&sharded, &weights, 0, &inputs, RANKS).unwrap();
    close(&format!("{} interpreted", spec.name), &two[0], &want[0]);
    let host = host();
    let device = Device::guess(&host).zoned(pair()).ranked(vec![0, 1]);
    let plans = [0, 1].map(|r| lower(&sharded, 0, &SIZES, &device.clone().as_rank(r)).unwrap());
    let plan = &plans[0];
    let split = (sharded.weights.iter()).any(|w| w.ty.placement != Placement::Replicated);
    let sums = (plan.steps.iter()).filter(|s| s.kernel.name() == "all_reduce");
    assert_eq!(
        sums.count() > 0,
        split,
        "{}: sums without splits",
        spec.name
    );
    for settings in runs() {
        let mut ranks = Loopback::open(&plans, &settings).unwrap();
        for (at, w) in weights.iter().enumerate() {
            let bytes = BF16_FORM.pack(w.floats().unwrap());
            let at = at as u32;
            // Sets load as each rank's rows, cut before the runner.
            if sharded.weights[at as usize].ty.rank() != 3 {
                ranks
                    .load_weight(at, &Weight::Packed(BF16_FORM, bytes))
                    .unwrap();
                continue;
            }
            for (r, plan) in plans.iter().enumerate() {
                let (first, count) = plan.rows(at).expect("a set splits by matrix");
                let stride = bytes.len() / w.view().shape()[0];
                let cut = bytes[first * stride..(first + count) * stride].to_vec();
                let cut = Weight::Packed(BF16_FORM, cut);
                ranks.rank_mut(r).load_weight(at, &cut).unwrap();
            }
        }
        let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = ranks.run(&feeds).unwrap();
        let label = format!("{} on {}", spec.name, ranks.rank(0).device());
        close(&label, &got[0], &want[0]);
    }
}

/// One launch of `n` rows in slot zero.
fn launch(n: usize) -> [Tensor; 3] {
    let column = |of: fn(u32) -> u32| Tensor::u32(vec![n], (0..n as u32).map(of).collect());
    [column(|p| p * 7 % 32), column(|p| p), column(|_| 0)]
}

/// Lowers `g` across `parts`, runs loopback, and checks `want`.
fn check_plans(
    label: &str,
    g: &Graph,
    parts: &Parts,
    weights: &[Tensor],
    inputs: &[Tensor],
    want: &Tensor,
) {
    let ranks: Vec<u32> = (0..parts.ranks() as u32).collect();
    let host = host();
    let device = Device::guess(&host)
        .zoned(mesh(ranks.len()))
        .ranked(ranks.clone())
        .uneven(parts.0.clone());
    let sizes = [(Seqs, 1), (Rows, inputs[0].shape[0] as u64), (Context, 8)];
    let plans: Vec<_> = ranks
        .iter()
        .map(|r| lower(g, 0, &sizes, &device.clone().as_rank(*r)).unwrap())
        .collect();
    for settings in runs() {
        let mut loop_ranks = Loopback::open(&plans, &settings).unwrap();
        for (at, w) in weights.iter().enumerate() {
            loop_ranks.load(at as u32, w.view()).unwrap();
        }
        let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = loop_ranks.run(&feeds).unwrap();
        close(
            &format!("{label} on {}", loop_ranks.rank(0).device()),
            &got[1],
            want,
        );
    }
}

/// A step graph over `parts` matches one rank's logits.
pub fn step_ranks(g: &Graph, parts: &Parts) -> Sharded {
    step_ranks_moe(g, parts, MoeShard::Ep)
}

/// As `step_ranks`, choosing how routed experts split.
pub fn step_ranks_moe(g: &Graph, parts: &Parts, moe: MoeShard) -> Sharded {
    let mut sharded = shard_mode(g, parts, &|_, _, _, _| true, moe).unwrap();
    sharded.graph = sharded.graph.wired(tessera_graph::DType::F32);
    let mut noise = Noise(7);
    let sizes = [(Seqs, 1), (Context, 8)];
    let mut draw = |ty: &TensorType| fill(g, ty, &sizes, &mut noise).unwrap();
    let weights: Vec<Tensor> = g.weights.iter().map(|w| draw(&w.ty)).collect();
    let n = 6;
    let inputs = launch(n);
    let want = run(g, &weights, 0, &inputs).unwrap();
    let got = run_parts(&sharded.graph, &weights, 0, &inputs, parts).unwrap();
    close("step interpreted", &got[1], &want[1]);
    // Owned rows sum in the same order, so nothing changes.
    let owned = own_rows(&sharded.graph).unwrap();
    let own = run_parts(&owned, &weights, 0, &inputs, parts).unwrap();
    assert!(own == got, "owned rows differ");
    check_plans("step", &sharded.graph, parts, &weights, &inputs, &want[1]);
    check_plans("owned", &owned, parts, &weights, &inputs, &want[1]);
    sharded
}

/// Checks K-sharding of an axis-0-sliced unembed head on TP=2.
pub fn sliced_k_head(target: &Graph, hid: usize) {
    verify(target).unwrap();
    let tws = weights(target, &mut Noise(23));
    let h_in = Tensor::f32(
        vec![2, hid],
        (0..2 * hid)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect(),
    );
    let unembed = run(target, &tws, 1, std::slice::from_ref(&h_in)).unwrap();
    let parts2 = Parts::even(2);
    let sh_k = shard_with(target, &parts2, &|_, _, _, _| true, MoeShard::Ep, 1).unwrap();
    verify(&sh_k.graph).unwrap();
    let hw = sh_k
        .graph
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "head");
    assert_eq!(hw.unwrap().ty.placement, Placement::split(1));
    let got_k = run_parts(&sh_k.graph, &tws, 1, std::slice::from_ref(&h_in), &parts2).unwrap();
    assert_eq!(got_k[0], unembed[0]);
    assert!(max_abs_diff(got_k[1].floats().unwrap(), unembed[1].floats().unwrap()) < 2e-2);
    let i4 = named("int4_g32").unwrap();
    let pins = Pins::default().activations(BF16_FORM).pin("head", i4);
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .zoned(Cluster::two("gpu0", "gpu1"))
        .ranked(vec![0, 1])
        .as_rank(1)
        .pinned(pins);
    let wired = sh_k.graph.wired(DType::Fp8);
    let ar_bf16 = |n: &Node| {
        n.op == Op::Row(Row(vec![Stage::AllReduce]))
            && n.numerics == Some(Numerics::pinned(DType::Bf16))
    };
    assert_eq!(wired.nodes.iter().filter(|n| ar_bf16(n)).count(), 2);
    let draft = DimName::named("DraftVocab");
    let d0 = [(Rows, 3), (Context, 4), (Seqs, 1), (draft, 16)];
    let p0 = lower(&wired, 0, &d0, &dev).unwrap();
    let p1 = lower(&wired, 1, &[(Rows, 1), (draft, 16)], &dev).unwrap();
    let has_head = |p: &tessera_lower::Plan| {
        p.steps.iter().any(|s| {
            s.kernel.name().contains("int4") && s.kernel.sizes().last() == Some(&(hid / 2))
        }) && p.steps.iter().any(|s| {
            s.kernel.name() == "all_reduce"
                && s.kernel.wire() == Some(DType::Bf16)
                && s.reads[0].form.name() == "f32"
                && s.write.form.name() == "f32"
                && s.covers.iter().any(|&id| ar_bf16(wired.node(id)))
        })
    };
    assert!(has_head(&p0) && has_head(&p1));
    let owned = own_rows(&wired).unwrap();
    let rs_bf16 = |n: &Node| {
        n.op == Op::Row(Row(vec![Stage::ReduceScatter]))
            && n.numerics == Some(Numerics::pinned(DType::Bf16))
    };
    assert_eq!(owned.nodes.iter().filter(|n| rs_bf16(n)).count(), 2);
    let d_own = [(Rows, 4), (Context, 4), (Seqs, 1), (draft, 16)];
    let po = lower(&owned, 0, &d_own, &dev).unwrap();
    assert!(po.steps.iter().any(|s| {
        s.kernel.name() == "reduce_scatter"
            && s.kernel.wire() == Some(DType::Bf16)
            && s.reads[0].form.name() == "bf16"
            && s.write.form.name() == "bf16"
            && s.covers.iter().any(|&id| rs_bf16(owned.node(id)))
    }));
    let logits_out = owned.entries[0]
        .outputs
        .iter()
        .find(|o| o.role == Role::Logits)
        .unwrap()
        .node;
    assert_eq!(
        owned.node(logits_out).numerics.and_then(|n| n.wire),
        Some(DType::Bf16)
    );
    assert!(po.steps.iter().any(|s| {
        s.kernel.name() == "gather_rows"
            && s.kernel.wire() == Some(DType::Bf16)
            && s.reads[0].form.name() == "f32"
            && s.write.form.name() == "f32"
            && s.covers.contains(&logits_out)
    }));
}

/// Checks synthetic `shard_sliced_k` axis and size guards.
pub fn sliced_k_rules() {
    let sh = |ax: Option<u32>, mg| {
        let d = [(Rows, 8), (Hidden, 4), (Vocab, 16)].map(|(n, v)| Dim::fixed(n, v));
        let ty = TensorType::new([Vocab, Hidden], DType::F32);
        let mut g = Graph::new(d.into());
        g.weights = vec![GraphWeight { path: vec![], ty }];
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![Port {
                role: Role::Logits,
                ty: TensorType::new([Rows, Hidden], DType::F32),
            }],
            outputs: vec![],
        });
        let push = |g: &mut Graph, op: Op, args: &[NodeId]| {
            let tys: Vec<&TensorType> = args.iter().map(|a| &g.node(*a).ty).collect();
            let ty = infer(g, &op, &tys).unwrap();
            let numerics = op.reduces().then(Numerics::default);
            g.nodes.push(Node {
                op,
                args: args.to_vec(),
                ty,
                numerics,
            });
            NodeId(g.nodes.len() as u32 - 1)
        };
        push(&mut g, Op::Input { entry: 0, port: 0 }, &[]);
        push(&mut g, Op::Weight(0), &[]);
        let y = push(&mut g, Op::Matmul, &[NodeId(0), NodeId(1)]);
        if let Some(axis) = ax {
            let (start, len) = (0u64.into(), (8u64 >> axis).into());
            let op = Op::View(GraphView::Slice { axis, start, len });
            let s = push(&mut g, op, &[NodeId(1)]);
            push(&mut g, Op::Matmul, &[NodeId(0), s]);
        }
        g.entries[0].outputs.push(Output {
            role: Role::Logits,
            node: y,
        });
        let p = Parts::even(2);
        shard_with(&g, &p, &|_, _, _, _| true, MoeShard::Ep, mg)
            .unwrap()
            .graph
    };
    let (s, a) = (sh(Some(0), 1), Op::Row(Row(vec![Stage::AllReduce])));
    let p = Some(Numerics::pinned(DType::Bf16));
    assert_eq!(s.weights[0].ty.placement, Placement::split(1));
    let ok = |n: &&Node| n.op == a && n.numerics == p;
    assert_eq!(s.nodes.iter().filter(ok).count(), 2);
    let pl = |ax, mg| sh(ax, mg).weights[0].ty.placement;
    let (r, s0) = (Placement::Replicated, Placement::split(0));
    assert_eq!([pl(None, 1), pl(Some(1), 1), pl(Some(0), 999)], [s0, r, r]);
}

/// Verifies Flash TP=2 SP BF16 indexer score lowering.
pub fn check_indexer_bf16(sh: &Graph, ow: &Graph) {
    use tessera_lower::{Backend::Cuda, Cache, Compute, Plan, Recipe, Source, Step};
    use tessera_lower::{ZoneKind::Gpu, form::FP8_FORM};

    let pins = Pins::all(BF16_FORM).kept(FP8_FORM);
    let tune = |mut d: Device, k: &str| {
        d.knobs.parse(k).unwrap();
        d
    };
    let mk = |a| {
        let recipe = Recipe {
            pins: pins.clone(),
            compute: Compute::Bf16,
            ..Recipe::default()
        };
        let plat = Platform::preset("cuda", a).expect("device preset");
        let d = Device::guess(&Settings::default()).on(plat).with(&recipe);
        d.zoned(Cluster::mesh(2, Gpu)).ranked(vec![0, 1]).as_rank(0)
    };
    let (dev, sm120) = (mk("sm_121"), mk("sm_120"));
    assert!(
        dev.knobs
            .clone()
            .parse("fast_indexer:bf16_scores=2")
            .is_err()
    );
    let low = |g, r, d: &Device| {
        let sz = [(Seqs, 1), (Rows, r), (Context, 131_072)];
        Cache::default()
            .upto(g, 0, &sz, &[Context], d)
            .unwrap()
            .0
            .clone()
    };
    let src = |s: &Step| match s.kernel.source() {
        Source::Fixed { text, .. } => text[Cuda],
        Source::Made(_) => "",
    };
    let all_f = |p: &Plan, r, wr, f| {
        p.steps.iter().all(|s| {
            let sl = if wr { s.write } else { s.reads[0] };
            s.rule != r || sl.form.name() == f
        })
    };
    let chk = |p: &Plan, bf, tk: &str| {
        let (wf, mut n, mut bytes) = (if bf { "bf16" } else { "f32" }, (0, 0), 0);
        for s in &p.steps {
            if s.rule == "fast_indexer" {
                n.0 += 1;
                bytes = s.write.form.bytes(s.write.len);
                let t = src(s);
                assert_eq!(
                    (s.write.form.name(), t.contains("#define Y_BF16 1")),
                    (wf, bf)
                );
                assert!(t.contains("#define IDX_SKIP_TAIL 1"));
            } else if s.rule == "fast_top_k" {
                n.1 += 1;
                assert_eq!(
                    (s.reads[0].form.name(), s.kernel.source().entry()),
                    (wf, tk)
                );
                assert_eq!(src(s).contains("#define TOPK_BF16 1"), bf);
            }
        }
        assert_eq!(n, (12, 12));
        bytes
    };
    for (g, r) in [(sh, 1), (ow, 16)] {
        let p = low(g, r, &dev);
        assert!(all_f(&p, "fast_indexer", true, "f32") && all_f(&p, "fast_top_k", false, "f32"));
    }
    let pf = low(ow, 2048, &dev);
    let q8 = pf
        .steps
        .iter()
        .filter(|s| s.kernel.source().entry() == "tessera_indexer_qt8_mx8");
    assert_eq!(q8.count(), 12);
    let b_on = chk(&pf, true, "tessera_topk_bf16_row_full");
    let off = tune(dev.clone(), "fast_indexer:bf16_scores=0");
    let b_off = chk(&low(ow, 2048, &off), false, "tessera_topk_row_full");
    assert_eq!((b_on, b_on * 2), (2048 * 131_072 * 2, b_off));
    chk(&low(ow, 2048, &sm120), true, "tessera_topk_bf16_row");
    let s_off = tune(sm120, "fast_indexer:bf16_scores=0");
    chk(&low(ow, 2048, &s_off), false, "tessera_topk_row");
    let no_tk = tune(dev.clone(), "fast_top_k:min_width=262144");
    // Other top-k rules scan the whole row.
    for p in [low(sh, 1, &no_tk), low(ow, 2048, &no_tk)] {
        assert!(all_f(&p, "fast_indexer", true, "f32"));
        let ix = p.steps.iter().filter(|s| s.rule == "fast_indexer");
        let tails: Vec<bool> = ix
            .map(|s| src(s).contains("#define IDX_SKIP_TAIL 1"))
            .collect();
        assert_eq!(tails, [false; 12]);
    }
    assert!(all_f(
        &low(ow, 2048, &dev.without("fast_indexer")),
        "fast_top_k",
        false,
        "f32"
    ));
}

/// Deterministic draft weights with RoPE tables substituted.
pub fn draft_weights(g: &Graph, rope: &[Vec<f32>; 2]) -> Vec<Tensor> {
    let mut ws = weights_with(g, &mut Noise(42), |w| {
        let name = PathSeg::dotted(&w.path);
        match name.as_str() {
            "confidence_head.bias" => (0.0, 0.0),
            _ if name.ends_with("_norm") || name == "norm" => (1.0, 0.0),
            _ if name.ends_with(".scale") => (0.1, 0.0),
            _ => (0.0, 0.25),
        }
    });
    for (w, t) in g.weights.iter().zip(&mut ws) {
        match PathSeg::dotted(&w.path).as_str() {
            "plain_cos" => *t = Tensor::f32(t.shape.clone(), rope[0].clone()),
            "plain_sin" => *t = Tensor::f32(t.shape.clone(), rope[1].clone()),
            _ => {}
        }
    }
    ws
}

/// Checks draft token picks, confidences, and logits against `want`.
pub fn check_draft_out(want: &[Tensor], got: &[Tensor], tol: f32, tag: &str) {
    assert_eq!(
        want[0].indices().unwrap(),
        got[0].indices().unwrap(),
        "{tag}"
    );
    for (idx, label) in [(1, "conf"), (2, "logits")] {
        let diff = max_abs_diff(want[idx].floats().unwrap(), got[idx].floats().unwrap());
        assert!(diff < tol, "{tag} {label}={diff}");
    }
}

/// Shapes and constants for shifted-shortlist draft parity checks.
pub struct DraftShiftSpec {
    pub vocab: usize,
    pub tap_width: usize,
    pub noise_token: u32,
    pub rope: [Vec<f32>; 2],
}

fn shift_inputs(spec: &DraftShiftSpec, blk: usize, with_ctx: bool) -> Vec<Tensor> {
    let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let (picks, ctx) = (2usize, if with_ctx { 2 } else { 0 });
    let mut toks = vec![spec.noise_token; picks * blk];
    (toks[0], toks[blk]) = (5, 11);
    let (mut bp, mut bs, mut kp, mut ks) = (vec![], vec![], vec![], vec![]);
    for s in 0..picks as u32 {
        kp.extend(0..ctx as u32);
        ks.extend(vec![s; ctx]);
        bp.extend(ctx as u32..(ctx + blk) as u32);
        bs.extend(vec![s; blk]);
    }
    kp.extend(&bp);
    ks.extend(&bs);
    let mut x = vec![
        u(toks),
        u(bp),
        u(bs),
        u(vec![(ctx + blk - 1) as u32; picks * blk]),
    ];
    if with_ctx {
        let vals = (0..picks * ctx * spec.tap_width)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.05)
            .collect();
        x.push(Tensor::f32(vec![picks * ctx, spec.tap_width], vals));
    }
    x.extend([u(kp), u(ks)]);
    x
}

/// Checks shifted-shortlist draft parity across zero and nonzero biases.
pub fn check_draft_shift(
    spec: &DraftShiftSpec,
    base: &Graph,
    shifted: &Graph,
    sharded: &Graph,
    parts: &Parts,
) {
    let mut ws1 = draft_weights(shifted, &spec.rope);
    let w0: Vec<_> = base
        .weights
        .iter()
        .map(|w| {
            let i = shifted
                .weights
                .iter()
                .position(|x| x.path == w.path)
                .unwrap();
            ws1[i].clone()
        })
        .collect();
    let bias_ids: Vec<_> = (0..shifted.weights.len())
        .filter(|&i| {
            matches!(
                PathSeg::dotted(&shifted.weights[i].path).as_str(),
                "markov_head.w2_bias" | "markov_head.w2_bias_rep"
            )
        })
        .collect();
    let mut changed = false;
    for k in 0..2 {
        let bias: Vec<f32> = (0..spec.vocab)
            .map(|i| {
                if k == 0 {
                    0.0
                } else if i % 2 == 0 {
                    5.0
                } else {
                    -5.0
                }
            })
            .collect();
        for &i in &bias_ids {
            ws1[i] = Tensor::f32(ws1[i].shape.clone(), bias.clone());
        }
        for (e, blk, ctx) in [(0, 3, true), (1, 3, false), (3, 5, true), (4, 5, false)] {
            let x = shift_inputs(spec, blk, ctx);
            let a = run(base, &w0, e, &x).unwrap();
            let b = run(shifted, &ws1, e, &x).unwrap();
            if k == 0 {
                check_draft_out(&a, &b, 1e-5, "base");
            }
            let tp = run_parts(sharded, &ws1, e, &x, parts).unwrap();
            check_draft_out(&b, &tp, 1e-4, "tp2");
            if k == 1 && a[0].indices().unwrap() == b[0].indices().unwrap() {
                let d = max_abs_diff(a[2].floats().unwrap(), b[2].floats().unwrap());
                assert!(d < 1e-4, "logits diff={d}");
            } else if k == 1 {
                changed = true;
            }
        }
    }
    assert!(changed, "nonzero shift bias must alter screening");
}
