//! TP=2 sharding and numerical parity tests for Hy4-flash.

use tessera_graph::{Graph, NodeId, Op, Parts, PathSeg, Placement, Stage};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Tensor, run, run_parts};
use tessera_models_moe::hy4::{Config, PlainLatent, RotatedLatent, program, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn live_all_reduces(g: &Graph) -> usize {
    let mut live = vec![false; g.nodes.len()];
    let mut stack: Vec<NodeId> = g.entries[0].outputs.iter().map(|o| o.node).collect();
    while let Some(id) = stack.pop() {
        if !std::mem::replace(&mut live[id.0 as usize], true) {
            stack.extend(g.node(id).args.iter().copied());
        }
    }
    g.nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| live[*i] && matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::AllReduce)))
        .count()
}

/// Counts the split weights whose path has `a` and `b`.
fn split(g: &Graph, a: &str, b: &str) -> usize {
    let mut n = 0;
    for w in &g.weights {
        let p = PathSeg::dotted(&w.path);
        if w.ty.placement != Placement::Replicated && p.contains(a) && p.contains(b) {
            n += 1;
        }
    }
    n
}

fn shard_matches(g: &Graph, seed: u64, ins: &[Tensor], ranks: usize, tol: f32) {
    let w = weights(g, &mut Noise(seed));
    let want = run(g, &w, 0, ins).unwrap();
    let parts = Parts::even(ranks);
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(g, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &w, 0, ins, &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < tol, "seed={seed} {mode:?} diff={diff:.3e}");
    }
}

#[test]
fn hy4_tp2_shard_counts() {
    let g = stepper::<RotatedLatent>(&Config::hy4_flash(1, 2048));
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        let n = |a, b| split(&sh.graph, a, b);
        let got = [n("dsa.", ".o"), n("swa.", ".o"), n("dense.", "")];
        assert_eq!(got, [12, 30, 3], "{name}");
        assert_eq!(live_all_reduces(&sh.graph), 84, "{name}");
    }
}

#[test]
fn hy4_tp2_parity() {
    let g = program::<PlainLatent>(&Config::hy4_small());
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    shard_matches(&g, 4242, &[toks, pos], 2, 1e-4);
}

#[test]
fn swa_skips_index() {
    let mut c = Config::hy4_small();
    c.index = Config::hy4_full_small().index;
    let s = stepper::<PlainLatent>(&c);
    let has = |p: &str| s.weights.iter().any(|w| PathSeg::dotted(&w.path) == p);
    assert!(has("indexers.0.wq") && !has("indexers.1.wq") && s.kept.len() == 3);
    program::<PlainLatent>(&c);
}

#[test]
fn hy4_full_tp4_sharding() {
    let g = stepper::<RotatedLatent>(&Config::hy4_full(1, 2048));
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, mode).unwrap();
        assert_eq!(split(&sh.graph, "dsa.", ".o"), 78, "{name}");
        assert_eq!(split(&sh.graph, "dense.", ""), 3, "{name}");
        assert_eq!(live_all_reduces(&sh.graph), 156, "{name}");
    }
    let small = program::<PlainLatent>(&Config::hy4_full_small());
    let toks = Tensor::u32(vec![1, 8], vec![1, 4, 2, 7, 5, 3, 6, 2]);
    let ins = [toks, Tensor::u32(vec![1, 8], (0..8).collect())];
    shard_matches(&small, 774, &ins, 4, 1e-4);
    let mut rot_cfg = Config::hy4_full_small();
    rot_cfg.stack.hidden = 128;
    rot_cfg.stack.ffn = 128;
    rot_cfg.routed_hidden = 128;
    rot_cfg.dense_ffn = 128;
    shard_matches(&program::<RotatedLatent>(&rot_cfg), 775, &ins, 4, 1e-3);
}

#[test]
fn kimi_k31_ep_scales() {
    use tessera_graph::{EpPart, Outer};
    use tessera_models_moe::kimi_k31::{self, RotatedMoe};
    let toks = Tensor::u32(vec![1, 4], vec![1, 4, 2, 7]);
    let pos = Tensor::u32(vec![1, 4], vec![0, 1, 2, 3]);
    let place = |g: &Graph, path: &str| {
        g.weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .unwrap()
            .ty
            .placement
    };
    let ep14 = Placement::Split {
        axis: 0,
        groups: 14,
    };
    for (experts, ranks, moe, want_p) in [
        (8u64, 2usize, MoeShard::Ep, Placement::split(0)),
        (14, 6, MoeShard::Ep, ep14),
        (14, 6, MoeShard::EpBal(1), Placement::Overlap { extra: 1 }),
    ] {
        let mut cfg = kimi_k31::Config::kimi_k31_small();
        cfg.experts = experts;
        let g = kimi_k31::program::<RotatedMoe>(&cfg);
        let w = weights(&g, &mut Noise(3100 + experts));
        let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
        let parts = Parts::even(ranks);
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, moe).unwrap();
        assert_eq!(place(&sh.graph, "embed"), Placement::Replicated);
        for s in ["gate_su", "gate_sv", "up_su", "up_sv", "down_su", "down_sv"] {
            assert_eq!(place(&sh.graph, &format!("layers.1.moe.{s}")), want_p);
        }
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "{moe:?} r={ranks} diff={diff:.3e}");
    }
    let mut gcfg = kimi_k31::Config::kimi_k31_small();
    gcfg.stack.ffn = 512;
    let gg = kimi_k31::program::<RotatedMoe>(&gcfg);
    let gw = weights(&gg, &mut Noise(3199));
    let gwant = run(&gg, &gw, 0, &[toks.clone(), pos.clone()]).unwrap();
    let gparts = Parts::even(4);
    let gsh = shard_mode(&gg, &gparts, &|_, _, _, _| true, MoeShard::Grid(2)).unwrap();
    let gp = Placement::Group {
        axis: 1,
        tp: 2,
        outer: Outer::Split,
        groups: 0,
    };
    for s in ["gate_sv", "up_sv", "down_su"] {
        assert_eq!(place(&gsh.graph, &format!("layers.1.moe.{s}")), gp);
    }
    let ep_p = Placement::GroupEp {
        tp: 2,
        kind: EpPart::Split,
    };
    for s in ["gate_su", "up_su", "down_sv"] {
        assert_eq!(place(&gsh.graph, &format!("layers.1.moe.{s}")), ep_p);
    }
    let ggot = run_parts(&gsh.graph, &gw, 0, &[toks, pos], &gparts).unwrap();
    let gdiff = max_abs_diff(ggot[0].floats().unwrap(), gwant[0].floats().unwrap());
    assert!(gdiff < 1e-4, "kimi_k31 grid4 diff={gdiff:.3e}");
}

#[test]
fn int4_kept_headless() {
    use tessera_graph::DimName::*;
    use tessera_lower::{Cache, Compute, Device, Pins, Platform, Recipe, Wants, kept};
    use tessera_rules as _;
    let g = stepper::<PlainLatent>(&Config::hy4_full(4, 1_048_576));
    let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
        .unwrap()
        .graph;
    let plat = Platform::preset("cuda", "sm_121").unwrap();
    let r = Recipe {
        compute: Compute::Bf16,
        pins: Pins::default().kept(tessera_lower::form::named("int4").unwrap()),
        kept: kept::named("paged").unwrap(),
        kept_rows: Some(1_048_576),
        ..Default::default()
    };
    let dev = Device::stored(plat, &Default::default()).unwrap().with(&r);
    let mut cache = Cache::default();
    let sizes = |rows: u64, picks: u64| {
        [
            (Seqs, 4),
            (Rows, rows),
            (Context, rows),
            (Picks, picks),
            (Segments, 1),
        ]
    };
    let p1 = cache.lower(&sh, 0, &sizes(1, 1), &dev).unwrap();
    let s32 = sizes(32, 0);
    let p32 = cache
        .wanting(&sh, 0, Wants::NONE, &s32, &[Context, Segments], &dev)
        .unwrap()
        .0
        .clone();
    assert_eq!(p1.kept.len(), p32.kept.len());
    for (a, b) in p1.kept.iter().zip(p32.kept.iter()) {
        assert_eq!(
            (a.0, a.1.offset, a.1.form.name()),
            (b.0, b.1.offset, b.1.form.name())
        );
    }
    assert_eq!(
        p1.buffers[p1.kept[0].1.buffer as usize],
        p32.buffers[p32.kept[0].1.buffer as usize]
    );
}

#[test]
fn pcg64_multipliers_match_hy4() {
    use tessera_models_moe::hy4::pcg64_odd_multipliers;
    let rows = [
        [81_853_575_799_317, 39_690_085_502_883, 24_229_915_018_165],
        [19_457_948_045_719, 44_729_556_510_419, 84_779_352_922_315],
        [72_974_230_057_307, 21_530_602_121_221, 55_998_057_243_097],
        [29_128_509_562_787, 16_745_155_128_523, 22_474_588_302_733],
    ];
    for (id, want) in [2, 12, 22, 32].into_iter().zip(rows) {
        assert_eq!(pcg64_odd_multipliers(10_007 * id, 3, 92_620), want);
    }
}

#[test]
fn hy4_owned_group_index() {
    use tessera_graph::{DType, DimName::*};
    use tessera_lower::{Cluster, Device, Extent, Platform, T, Tree, Wants, ZoneKind, lower};
    use tessera_rules as _;
    let mut cfg = Config::hy4_small_sparse();
    cfg.multimodal = false;
    let (g, parts) = (stepper::<PlainLatent>(&cfg), Parts::even(2));
    let sh = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).unwrap();
    let ow = tessera_graph_passes::own_rows_attn(&sh.graph.wired(DType::F32)).unwrap();
    let (own, rep) = (Placement::Owned { axis: 0 }, Placement::Replicated);
    let mut seen = false;
    for n in &ow.nodes {
        if matches!(n.op, Op::GroupIndex(c) if c.raw_state.is_some()) {
            seen = true;
            let p = |i: usize| ow.node(n.args[i]).ty.placement;
            assert_eq!([n.ty.placement, p(0), p(1)], [own, own, own]);
            assert_eq!([p(2), p(3)], [rep, rep]);
        }
    }
    assert!(seen);
    let (w, u) = (weights(&g, &mut Noise(5301)), |v| Tensor::u32(vec![12], v));
    let ins = [
        u((0..12).map(|x| x % 8).collect()),
        u((0..12).collect()),
        u(vec![0; 12]),
    ];
    let want = run(&g, &w, 0, &ins).unwrap();
    let got = run_parts(&ow, &w, 0, &ins, &parts).unwrap();
    assert_eq!(got[0].indices().unwrap(), want[0].indices().unwrap());
    assert!(max_abs_diff(got[1].floats().unwrap(), want[1].floats().unwrap()) < 1e-4);
    let plat = Platform::preset("cuda", "sm_120").unwrap();
    let sz = [(Seqs, 2), (Rows, 12), (Context, 16)];
    let base = Device::stored(plat, &Default::default()).unwrap();
    let base = base.zoned(Cluster::mesh(2, ZoneKind::Gpu));
    for r in 0..2u32 {
        let dev = base.clone().ranked(vec![0, 1]).as_rank(r);
        let tr = Tree::upto(&ow, 0, Wants::ALL, &sz, &[], &dev.pins, dev.kept, &parts, r).unwrap();
        let s: tessera_lower::sites::GroupIndex =
            (0..tr.len()).find_map(|i| tr.site(T(i as u32))).unwrap();
        assert_eq!(
            (s.rows, s.pool_rows, s.pick_ids.is_some()),
            (Extent::Fixed(6), Extent::Fixed(12), true)
        );
        let st = lower(&ow, 0, &sz, &dev).unwrap().steps;
        let ok = |k, ax, v| {
            st.iter()
                .any(|x| x.kernel.name().contains(k) && x.kernel.sizes()[ax] == v)
        };
        assert!(ok("group_pool", 1, 12) && (ok("group_index", 0, 6) || ok("group_pick", 0, 6)));
    }
}
