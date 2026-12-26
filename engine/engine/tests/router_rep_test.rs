//! Multi-rank `ranks:own_router_rows` lowering, switching, and 0-ULP parity.

use tessera_engine::testing::{host_settings, loopback_links, open_on, row};
use tessera_engine_comm::Sockets;
use tessera_engine_forward::probe::Launch::{Decode, Prefill};
use tessera_engine_forward::probe::{Lowered, Picked::Owned};
use tessera_graph::{DType, DimName, Graph, Op, Parts, PathSeg, Stage, trim};
use tessera_graph_passes::{
    DEFAULT_MIN_GATHER_ELEMS as MIN_G, MoeShard, OwnOpts, has_owned_router, own_rows_opts,
    shard_with,
};
use tessera_interp::{Tensor, run, run_parts};
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::GatherRows;
use tessera_lower::{Cluster, Device, Pins, Recipe, Settings, ZoneKind, lower};
use tessera_models::ds41::{Config, Moe, NonBosGuard, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn count_gr(g: &Graph, k: u64) -> [usize; 3] {
    let mut c = [0; 3];
    for n in &g.nodes {
        if !matches!(&n.op, Op::Row(r) if r.0.contains(&Stage::GatherRows)) {
            continue;
        }
        c[0] += 1;
        let last = n.ty.shape.0.last();
        if n.ty.rank() == 2 && last.and_then(|d| d.value(&g.dims, &|_| None)) == Some(k) {
            c[usize::from(n.ty.dtype != DType::U32) + 1] += 1;
        }
    }
    c
}

fn tp4(g: &Graph, dt: DType) -> Graph {
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let sh = shard_with(g, &Parts::even(4), &any, MoeShard::Tp, MIN_G);
    sh.unwrap().graph.wired(dt)
}

fn own_rep(sh: &Graph, opts: OwnOpts) -> (Graph, Graph) {
    let own_router = false;
    let rep = own_rows_opts(sh, OwnOpts { own_router, ..opts }).unwrap();
    (own_rows_opts(sh, opts).unwrap(), rep)
}

fn router_rows(n: u64) -> Recipe {
    let mut r = Recipe::default();
    r.shape.set("ranks:own_router_rows", n).unwrap();
    r
}

#[test]
fn tp4_router_rep() {
    let mut cfg = Config::ds41_flash(16, 1_048_576);
    (cfg.non_bos_guard, cfg.multimodal) = (Some(NonBosGuard::ds41_1214(0)), true);
    let fl = stepper::<Moe>(&cfg);
    let fl_trim = trim(&fl, 0).unwrap();
    let layers = cfg.stack.layers as usize;
    for (g, n) in [(&fl, layers), (&fl_trim, layers - 1)] {
        let sh = tp4(g, DType::Fp8);
        for opts in [OwnOpts::attn(0, false), OwnOpts::attn(16_000_000, false)] {
            let (ow, rep) = own_rep(&sh, opts);
            assert!(has_owned_router(&ow) && !has_owned_router(&rep));
            assert!(
                rep.weights
                    .iter()
                    .zip(&ow.weights)
                    .all(|(a, b)| a.ty.placement == b.ty.placement)
            );
            let ([tb, ib, gb], [ta, ia, ga]) =
                (count_gr(&ow, cfg.top_k), count_gr(&rep, cfg.top_k));
            assert_eq!((ib, gb, ia, ga, tb - ta), (n, n, 0, 0, 2 * n));
        }
    }
}

fn gr_steps(l: &Lowered) -> usize {
    l.plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == GatherRows::NAME)
        .count()
}

#[test]
fn tp4_router_parity() {
    let parts = Parts::even(4);
    let mut sm = Config::ds41_small();
    sm.stack.ffn = 1024;
    sm.non_bos_guard = Some(NonBosGuard {
        bos_token: 3,
        layers: vec![(1, vec![2, 5]), (3, vec![0])],
    });
    let stp = stepper::<Moe>(&sm);
    let (ow, rep) = own_rep(&tp4(&stp, DType::F32), OwnOpts::attn(0, false));
    let sizes = [
        (DimName::Seqs, 2),
        (DimName::Context, 16),
        (DimName::Rows, 8),
    ];
    let dev0 = Device::guess(&Settings::default())
        .pinned(Pins::all(F32_FORM))
        .zoned(Cluster::mesh(4, ZoneKind::Cpu))
        .ranked(vec![0, 1, 2, 3]);
    let gr = |g, r| {
        lower(g, 0, &sizes, &dev0.clone().as_rank(r))
            .unwrap()
            .steps
            .iter()
            .filter(|s| s.kernel.name() == GatherRows::NAME)
            .count()
    };
    for r in 0..4u32 {
        assert_eq!(gr(&ow, r) - gr(&rep, r), 2 * sm.stack.layers as usize);
    }

    // Exact 0-ULP parity between replicated and owned routers.
    let mut ws = weights(&stp, &mut Noise(7));
    for (w, t) in stp.weights.iter().zip(&mut ws) {
        if PathSeg::dotted(&w.path).ends_with(".scale") {
            *t = Tensor::f32(t.shape.clone(), vec![0.1f32; t.len()]);
        }
    }
    let ins = [
        Tensor::u32(vec![8], vec![3, 11, 27, 5, 42, 19, 8, 13]),
        Tensor::u32(vec![8], vec![0, 1, 2, 3, 4, 5, 6, 7]),
        Tensor::u32(vec![8], vec![0; 8]),
    ];
    let out1 = |r: Result<Vec<Tensor>, _>| r.unwrap()[1].floats().unwrap().to_vec();
    let want = out1(run(&stp, &ws, 0, &ins));
    let got_ow = out1(run_parts(&ow, &ws, 0, &ins, &parts));
    let got_rep = out1(run_parts(&rep, &ws, 0, &ins, &parts));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&got_rep), bits(&got_ow));
    assert!(max_abs_diff(&got_rep, &want) < 1e-4);
}

#[test]
fn ds41_router_switch() {
    let mut cfg = Config::ds41_small();
    cfg.stack.ffn = 512;
    let layers = cfg.stack.layers as usize;
    let g = stepper::<Moe>(&cfg);
    let open = |g: tessera_graph::Graph, links: Option<[Sockets; 2]>, on| {
        let mut recipe = Recipe::default();
        if on {
            recipe.shape.parse("ranks:own_rows=4").unwrap();
            recipe.shape.parse("ranks:own_router_rows=8").unwrap();
            recipe.shape.parse("ranks:split_rows=0").unwrap();
        }
        open_on(g, links, (16, &recipe, &host_settings()), (11, true))
    };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let g1 = g.clone();
    let follower = std::thread::spawn(move || open(g1, Some([s1, c1]), true).follow().unwrap());
    let (mut lead, mut alone) = (open(g.clone(), Some([s0, c0]), true), open(g, None, false));

    // Trimmed final YOCO layer runs on Picks, not Rows.
    let drop = 2 * (layers - 1);
    let probe = lead.probe();
    let ex = |r: &Recipe, l| probe.explain(r, l).unwrap();
    let pick = |l: &Lowered| (l.picked, l.rep_router);
    let cut8 = |l| ex(&router_rows(8), l);
    let (d4, p8) = (cut8(Decode(4)), cut8(Prefill(8)));
    assert_eq!([pick(&d4), pick(&p8)], [(Owned, true), (Owned, false)]);
    assert_eq!(gr_steps(&p8) - gr_steps(&d4), drop);
    assert!(!std::ptr::eq(probe.graph_of(&d4), probe.graph_of(&p8)));

    // Default `ranks:own_router_rows=1024` and 0 replicate below 1024.
    for r in [Recipe::default(), router_rows(0)] {
        let p = ex(&r, Prefill(8));
        assert_eq!(
            (pick(&p), gr_steps(&p8) - gr_steps(&p)),
            ((Owned, true), drop)
        );
    }
    let own = ex(&router_rows(1), Decode(4));
    assert_eq!(
        (pick(&own), gr_steps(&own) - gr_steps(&d4)),
        ((Owned, false), drop)
    );

    // Live 2-rank parity on replicated (M=4) and owned (M=8) routers.
    let rows4: Vec<_> = (0..4u32).map(|p| row(0, (p * 5 + 3) % 32, p)).collect();
    let rows8: Vec<_> = (0..8u32).map(|p| row(1, (p * 7 + 1) % 32, p)).collect();
    for rows in [&rows4[..], &rows8[..]] {
        let (got, want) = (lead.last_logits(rows), alone.last_logits(rows));
        let (got, want) = (got.unwrap().0, want.unwrap().0);
        let sq = |f: &dyn Fn(usize) -> f32| (0..want.len()).map(|i| f(i).powi(2)).sum::<f32>();
        let rel = (sq(&|i| got[i] - want[i]) / sq(&|i| want[i])).sqrt();
        assert!(rel < 1e-4, "rows={} rel diff {rel}", rows.len());
    }
    assert_eq!(
        lead.step(&[row(0, 9, 4)]).unwrap(),
        alone.step(&[row(0, 9, 4)]).unwrap()
    );
    lead.dismiss().unwrap();
    follower.join().unwrap();
}
