use super::{Runner, replay_test::*};
use crate::tiny_test::{TinyDevice, make_plan, step_of};
use tessera_engine_settings::Settings;
use tessera_lower::kernels::{AllGather, GatherRows, Map, MapStage, ReduceScatter};
use tessera_lower::{KernelRef, Slot, Step, form::F32_FORM};
use tessera_mem::DType;
use tessera_steps::hazard::COMM_LANE as C;

const W: DType = DType::F32;

fn ol(s: &'static str) -> KernelRef {
    KernelRef::new(OneLaunch(s))
}
fn gr(len: usize) -> KernelRef {
    let k = GatherRows {
        start: 0,
        len,
        wire: W,
        bf16: false,
    };
    KernelRef::new(k)
}
fn rs(total: usize) -> KernelRef {
    let k = ReduceScatter {
        start: 0,
        total,
        wire: W,
        bf16: false,
    };
    KernelRef::new(k)
}
fn st(lane: u8, k: KernelRef, r: &[(u32, usize)], w: (u32, usize)) -> Step {
    let f = |(b, n)| Slot::floats(b, n);
    step_of(lane, k, r.iter().copied().map(f).collect(), f(w))
}
fn mk(n: usize, sz: usize, ranks: u32, steps: Vec<Step>) -> Runner<TinyDevice> {
    let mut p = make_plan(vec![sz; n], steps);
    p.ranks = ranks;
    Runner::new(p, &Settings::default()).unwrap()
}
fn lane0_only(ctx: &'static TinyDevice) -> bool {
    let ev = &ctx.state().events;
    ev.iter().all(|x| !x.starts_with("la") || x.ends_with(":0"))
}

#[test]
fn split_collective_overlap() {
    let (_guard, ctx) = lanes_ctx();
    let s1 = vec![
        st(0, ol("prep"), &[(0, 128)], (1, 128)),
        st(C, gr(128), &[(1, 128)], (2, 256)),
        st(0, ol("route"), &[(0, 128)], (3, 16)),
        st(C, gr(16), &[(3, 16)], (4, 32)),
        st(0, ol("sh"), &[(2, 256)], (7, 16)),
        st(0, ol("join"), &[(4, 32), (7, 16)], (8, 16)),
    ];
    let r = mk(9, 1024, 1, s1);
    let mut sum = SplitMockSum::new(ctx);
    let l0 = |k| (k, 0u8);
    sum.run(&r, 6);
    assert_eq!(
        sum.kinds(),
        ["gr_send", "gr_wait", "gr_send", "gr_wait"].map(l0)
    );
    let e = &sum.events;
    assert!(e[0].2 == e[1].2 && e[2].2 == e[3].2 && lane0_only(ctx));
    sum.allow_gr_split = false;
    sum.run(&r, 6);
    assert!(sum.events.iter().all(|e| e.0 == "gather_rows" && e.1 == C));
    // RS+add+norm redirect forwards scratch pointer to split GatherRows.
    let (ms, f2) = (vec![MapStage::Add], vec![F32_FORM; 2]);
    let add = KernelRef::new(Map(ms, vec![None], f2, F32_FORM, false));
    let norm = KernelRef::new(NormLaunch("block_norm", 4, 16, 1e-6f32.to_bits()));
    let s2 = vec![
        st(C, rs(128), &[(0, 128)], (1, 64)),
        st(C, add, &[(1, 64), (2, 64)], (3, 64)),
        st(C, norm, &[(3, 64), (4, 16)], (2, 64)),
        st(C, gr(64), &[(2, 64)], (5, 128)),
        st(0, ol("indep"), &[(6, 16)], (7, 16)),
        st(0, ol("use"), &[(5, 128), (7, 16)], (8, 16)),
    ];
    let rr = mk(9, 512, 2, s2);
    (sum.allow_norm, sum.allow_gr_split) = (true, true);
    sum.run(&rr, 6);
    let t = 0x7000_0000;
    let w3 = [("rs_norm", C, t), ("gr_send", 0, t), ("gr_wait", 0, t)];
    assert_eq!(sum.events, w3);
    // AllGather and ReduceScatter split on lane 0, with COMM_LANE fallback.
    let ag = AllGather {
        len: 256,
        rows: 4,
        widths: vec![32, 32],
        wire: W,
        bf16: false,
    };
    let s3 = vec![
        st(0, ol("p"), &[(0, 128)], (1, 128)),
        st(C, KernelRef::new(ag), &[(1, 128)], (2, 256)),
        st(0, ol("ind1"), &[(0, 128)], (3, 256)),
        st(C, rs(256), &[(3, 256)], (4, 128)),
        st(0, ol("ind2"), &[(2, 256)], (5, 128)),
        st(0, ol("join"), &[(4, 128), (5, 128)], (6, 128)),
    ];
    let r1 = mk(7, 1024, 1, s3);
    sum.allow_norm = false;
    sum.run(&r1, 6);
    assert!(sum.kinds() == ["ag_send", "ag_wait", "rs_send", "rs_wait"].map(l0) && lane0_only(ctx));
    sum.allow_gr_split = false;
    sum.run(&r1, 6);
    assert_eq!(sum.kinds(), [("gather_parts", C), ("reduce_scatter", C)]);
    // Trailing lane-0 wait prevents cascade-kill before back-to-back GR1/GR2.
    let s4 = vec![
        st(0, ol("prep"), &[(0, 128)], (1, 128)),
        st(C, gr(128), &[(1, 128)], (2, 256)),
        st(0, ol("route"), &[(0, 128)], (3, 16)),
        st(C, gr(16), &[(3, 16)], (4, 32)),
        st(C, gr(16), &[(3, 16)], (5, 32)),
        st(0, ol("sh"), &[(2, 256)], (6, 16)),
        st(0, ol("join"), &[(4, 32), (5, 32), (6, 16)], (7, 16)),
    ];
    let r2 = mk(8, 1024, 1, s4);
    sum.allow_gr_split = true;
    sum.run(&r2, 7);
    let g5 = [
        l0("gr_send"),
        l0("gr_wait"),
        ("gather_rows", C),
        l0("gr_send"),
        l0("gr_wait"),
    ];
    assert_eq!(sum.kinds(), g5);
    let ev = ctx.state().events.clone();
    assert!(ev.iter().any(|x| x.starts_with("record:0:")));
    assert!(ev.iter().any(|x| x.starts_with("wait:1:")));
}
