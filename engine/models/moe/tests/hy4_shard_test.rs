//! TP=2 sharding and numerical parity tests for Hy4-flash.

use tessera_graph::{Graph, MoeShard, NodeId, Op, Parts, PathSeg, Placement, Stage, shard_mode};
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

#[test]
fn hy4_tp2_shard_counts() {
    let g = stepper::<RotatedLatent>(&Config::hy4_flash(1, 2048));
    for (name, mode) in [("EP", MoeShard::Ep), ("TP", MoeShard::Tp)] {
        let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, mode).unwrap();
        let split = |f: &dyn Fn(&str) -> bool| {
            sh.graph
                .weights
                .iter()
                .filter(|w| w.ty.placement != Placement::Replicated && f(&PathSeg::dotted(&w.path)))
                .count()
        };
        assert_eq!(
            split(&|p| p.contains("dsa.") && p.contains(".o")),
            12,
            "{name}"
        );
        assert_eq!(
            split(&|p| p.contains("swa.") && p.contains(".o")),
            30,
            "{name}"
        );
        assert_eq!(split(&|p| p.contains("dense.")), 3, "{name}");
        assert_eq!(live_all_reduces(&sh.graph), 84, "{name}");
    }
}

#[test]
fn hy4_tp2_parity() {
    let g = program::<PlainLatent>(&Config::hy4_small());
    let w = weights(&g, &mut Noise(4242));
    let toks = Tensor::u32(vec![1, 6], vec![1, 4, 2, 7, 5, 3]);
    let pos = Tensor::u32(vec![1, 6], vec![0, 1, 2, 3, 4, 5]);
    let want = run(&g, &w, 0, &[toks.clone(), pos.clone()]).unwrap();
    let parts = Parts::even(2);
    for mode in [MoeShard::Ep, MoeShard::Tp] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        let got = run_parts(&sh.graph, &w, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "{mode:?} diff={diff:.3e}");
    }
}
