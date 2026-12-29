//! Ling (`bailing_hybrid`) parity suite.

use tessera_graph::{Op, Parts, PathSeg, Placement, verify};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Store, Tensor as T, run, run_kept};
use tessera_lower::{Compute, Device, Platform, Recipe};
use tessera_models::bailing::{Config, Moe, RotatedMoe, program, stepper};
use tessera_models::bailing_csa::{
    Attention as CsaAttention, Cache, Config as CsaConfig, attention,
};
use tessera_models::shared::port;
use tessera_parity::{Spec, Stepper, stepped, suite};
use tessera_testkit::csa::{assert_close, assert_picks, fixture, reference};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion, Named};
use tessera_trace::DimName::{Context, Heads, Hidden, Rows, Seqs};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model as TraceModel, Role};

stepped!(
    program::<Moe>,
    stepper::<Moe>,
    Config::small(),
    Config::ling32_flash,
    (4, 262_144),
    1024,
    MLA_DRIFT
);

const SPEC: Spec = Spec {
    name: "bailing",
    regions: &[
        (Attention, 72),
        (Mlp, 4),
        (MoeRegion, 68),
        (Layer, 72),
        (Model, 1),
        (Named, 126),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    ..Spec::new(release, 563_946_483_520)
};

suite!("bailing", SPEC);

fn csa_graph(c: &Config, step: bool) -> Graph {
    let mut dims = c.dims();
    dims.push(Dim::bounded(Rows, c.base.stack.max_context));
    let m = TraceModel::new(dims);
    let w: CsaAttention = tessera_trace::declare(&m);
    let gate: Linear = tessera_trace::part(&m, &mut vec![], "gate", &[Hidden.into(), Heads.into()]);
    let out = if step {
        let p = [
            port(Role::Taps, [Rows, Hidden], DType::F32),
            port(Role::Positions, [Rows], DType::U32),
            port(Role::Slots, [Rows], DType::U32),
        ];
        let [x, pos, s] = m.entry(EntryKind::Step, p);
        attention(&m, c, (&w, &gate), &x, &pos, Some((&s, &Cache::new(&m))))
    } else {
        let p = [
            port(Role::Taps, [Seqs, Context, Hidden], DType::F32),
            port(Role::Positions, [Seqs, Context], DType::U32),
        ];
        let [x, pos] = m.entry(EntryKind::Forward, p);
        attention(&m, c, (&w, &gate), &x, &pos, None)
    };
    let mut g = m.finish([(Role::Logits, &out)]);
    let at = g
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::GroupIndex(_)))
        .unwrap();
    g.entries[0].outputs.push(tessera_graph::Output {
        role: Role::Taps,
        node: tessera_graph::NodeId(at as u32),
    });
    g
}

fn check_csa(n: usize) {
    let mut c = Config::small_csa();
    (
        c.base.stack.hidden,
        c.base.stack.head_dim,
        c.base.stack.max_context,
    ) = (8, 4, n as u64);
    (c.base.nope, c.base.rope, c.base.latent, c.base.q_latent) = (4, 4, 4, 8);
    c.index = Some(CsaConfig {
        heads: 2,
        dim: 8,
        ratio: 4,
        budget: 512,
        eps: 1e-6,
    });
    let (fwd, st) = (csa_graph(&c, false), csa_graph(&c, true));
    let (ws, params, x) = fixture(&fwd, n);
    let (want, picked) = reference(&x, &params, n);
    let pos = (0..n as u32).collect();
    let out = run(
        &fwd,
        &ws,
        0,
        &[T::f32(vec![1, n, 8], x.clone()), T::u32(vec![1, n], pos)],
    )
    .unwrap();
    assert_picks(&out[1], &picked, n);
    assert_close(out[0].floats().unwrap(), &want, n);
    let mut store = Store::default();
    for p in 0..n {
        let ins = [
            T::f32(vec![1, 8], x[p * 8..p * 8 + 8].to_vec()),
            T::u32(vec![1], vec![p as u32]),
            T::u32(vec![1], vec![0]),
        ];
        let out = run_kept(&st, &ws, &mut store, 0, &ins).unwrap();
        assert_close(out[0].floats().unwrap(), &want[p * 8..p * 8 + 8], p);
    }
}

fn check_tp4_split() {
    let sh = shard_mode(
        &stepper::<RotatedMoe>(&Config::ling33_flash(4, 4096)),
        &Parts::even(4),
        &|_, _, _, _| true,
        MoeShard::Grid(2),
    )
    .unwrap();
    verify(&sh.graph).unwrap();
    let mut split = 0;
    for w in sh.graph.weights.iter().filter(|w| {
        let p = PathSeg::dotted(&w.path);
        p.ends_with(".w_kc") || p.ends_with(".w_vc")
    }) {
        assert!(
            matches!(w.ty.placement, Placement::Split { axis: 0, .. }),
            "{:?}",
            w.ty.placement
        );
        split += 1;
    }
    let indices = sh
        .graph
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::GroupIndex(_)))
        .inspect(|n| assert_eq!(n.ty.placement, Placement::Replicated))
        .count();
    assert_eq!((split, indices), (18, 9));
    let device = Device::stored(
        Platform::preset("cuda", "sm_121").unwrap(),
        &Default::default(),
    )
    .unwrap()
    .with(&Recipe {
        compute: Compute::Bf16,
        ..Default::default()
    });
    tessera_lower::lower(
        &sh.graph,
        0,
        &[(Seqs, 4), (Rows, 1), (Context, 4096)],
        &device,
    )
    .unwrap();
}

mod ling33_csa_test;
