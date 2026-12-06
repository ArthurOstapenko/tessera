//! Plain-MoE, preset, and release-config lowering tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    DType, Graph, MoeShard, NodeId, Op, Parts, PathSeg, Placement, Row, Stage, own_rows,
    shard_mode, trim, verify,
};
use tessera_interp::{Tensor, run, run_ranks};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Limits, Pins, Platform, ZoneKind, lower};
use tessera_models::kimi_k31::{Config, Mixing, Moe, RotatedMoe, program, stepper};
use tessera_rules as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, weights_with};

#[test]
fn release_and_plain_moe() {
    let small = Config::kimi_k31_small();
    assert!(small.nope + small.rope > small.stack.head_dim);
    assert!(tessera_models::preset::named("kimi_k31").is_ok());
    let g = program::<Moe>(&small);
    let ws = weights_with(&g, &mut Noise(0x4B31), |_| (0.0, 0.08));
    let u = |v| Tensor::u32(vec![1, 4], v);
    let inp = [u(vec![3, 17, 5, 42]), u(vec![0, 1, 2, 3])];
    let out = run(&g, &ws, 0, &inp).unwrap();
    let fr = out[0].floats().unwrap();
    assert!(fr.iter().all(|v| v.is_finite()));
    let c = Config::kimi_k31(1, 4096);
    assert_eq!((c.layers.len(), c.layers[92]), (93, Mixing::Mla));
    assert_eq!(c.layers.iter().filter(|&&k| k == Mixing::Kda).count(), 69);
    let mut cuda = Platform::host(Limits::assumed());
    (cuda.limits.group_bytes, cuda.limits.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    (cuda.backend, cuda.arch) = ("cuda".into(), "sm_120".into());
    let w = [(Seqs, 1), (Context, 8)];
    let d = [(Seqs, 1), (Rows, 1), (Context, 8)];
    let sm = Device::default().on(cuda).with_compute(Compute::Bf16);
    for dev in [Device::guess(&host()), sm.clone()] {
        for g in [program::<Moe>(&c), program::<RotatedMoe>(&c)] {
            lower(&g, 0, &w, &dev).unwrap();
        }
        for g in [stepper::<Moe>(&c), stepper::<RotatedMoe>(&c)] {
            lower(&g, 0, &d, &dev).unwrap();
        }
    }
    // 6-rank EP parity and release MXFP8 K-sharded up_proj.
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    let sums = |gr: &Graph| {
        let used = |i| gr.nodes.iter().any(|n| n.args.contains(&NodeId(i as u32)));
        (0..gr.nodes.len())
            .filter(|&i| gr.nodes[i].op == ar && used(i))
            .count()
    };
    let (up, p6) = (PathSeg::Field("up_proj".into()), Parts::even(6));
    let ups = |gr: &Graph| -> Vec<_> {
        let f = |w: &tessera_graph::Weight| (w.path.last() == Some(&up)).then_some(w.ty.placement);
        gr.weights.iter().filter_map(f).collect()
    };
    let sh = shard_mode(&g, &p6, &|_, _, _, _| true, MoeShard::Ep).unwrap();
    let sh = sh.graph.wired(DType::F32);
    verify(&sh).unwrap();
    assert_eq!(sums(&sh), 7);
    let split = |groups| Placement::Split { axis: 1, groups };
    assert_eq!(ups(&sh), vec![split(128); 3]);
    let o6 = run_ranks(&sh, &ws, 0, &inp, 6).unwrap();
    let f6 = o6[0].floats().unwrap();
    assert!(f6.iter().zip(fr).all(|(a, b)| (a - b).abs() < 1e-4));
    let step = stepper::<Moe>(&c);
    let ks = "*embed* *head* *router* *norm* *bias* *a_log* *conv* *res.proj*";
    let mx = named("mxfp8").unwrap();
    let pins = ks
        .split_whitespace()
        .fold(Pins::all(mx), |p, k| p.pin(k, BF16_FORM));
    let rel = shard_mode(&step, &p6, &pins.shares(&step), MoeShard::Ep).unwrap();
    let rel = rel.graph.wired(DType::Fp8);
    verify(&rel).unwrap();
    assert_eq!((sums(&rel), ups(&rel)), (278, vec![split(112); 92]));
    let exp = Some(vec![576, 608, 608, 576, 608, 608]);
    assert_eq!(p6.split_counts(3584, 112), exp);
    own_rows(&trim(&rel, 0).unwrap()).unwrap();
    let d6 = sm
        .pinned(pins)
        .zoned(Cluster::mesh(6, ZoneKind::Gpu))
        .ranked((0..6).collect());
    for rows in [1, 8, 32] {
        let ds = [(Seqs, 1), (Rows, rows), (Context, 32)];
        // Ranks 0 and 5 cover both split widths.
        for r in [0, 5] {
            let p = lower(&rel, 0, &ds, &d6.clone().as_rank(r)).unwrap();
            let n = |k| p.steps.iter().filter(|s| s.kernel.name() == k).count();
            let got = (n("shared_situ_cuda_mxfp8"), n("shared_down_add_cuda_mxfp8"));
            assert_eq!(
                got,
                (usize::from(rows <= 8) * 93, usize::from(rows == 1) * 92)
            );
        }
    }
}
