//! Lane events that `LaneSync` plans for lowered and placed steps.

use tessera_lower::form::BF16_FORM;
use tessera_lower::kernels::{Batches, Map, Ring, Stage, place};
use tessera_lower::{
    ByBackend, Home, Keeping, Kernel, KernelRef, Launch, Op, Plan, Selected, Slot, Source, Step,
    Val, Value, assign, assign_side,
};
use tessera_run::testing::{all_reduce, kept_info, op, value as val};
use tessera_steps::hazard::{COMM_LANE, LaneSync, overlaps};

fn dummy(lane: u8, reads: Vec<Slot>, write: Slot) -> Step {
    let mut s = Step::new(KernelRef::new(Map::plain(vec![])), "test", reads, write);
    s.lane = lane;
    s
}
fn ar_step(r: Slot, w: Slot) -> Step {
    Step::new(all_reduce(4), "cross", vec![r], w)
}
#[test]
fn ping_pong_events() {
    let [a0, a1, a2, b0, b1, b2] = [0, 1, 2, 3, 4, 5].map(|i| Slot::floats(i, 4));
    let steps = vec![
        dummy(0, vec![a0], a1),
        dummy(1, vec![a1], a2),
        dummy(0, vec![b0], b1),
        dummy(1, vec![b1], b2),
        dummy(0, vec![a2], a0),
    ];
    let s = LaneSync::plan(&steps, false);
    assert!(s.active && s.forks.is_empty() && s.waits[0].is_empty() && s.waits[2].is_empty());
    assert!(s.waits[1] == [s.records[0].unwrap()] && s.waits[3] == [s.records[2].unwrap()]);
    assert!(s.waits[4] == [s.records[1].unwrap()] && s.joins == [s.records[3].unwrap()]);
}
#[test]
fn leading_comm_forks() {
    let steps = [dummy(1, vec![Slot::floats(0, 4)], Slot::floats(1, 4))];
    let s = LaneSync::plan(&steps, false);
    assert!(s.active && s.forks.len() == 1 && s.forks[0].0 == 1);
    assert!(s.joins == [s.records[0].unwrap()]);
}
#[test]
fn collectives_serialize() {
    let ar = |lane, r, w| Step {
        lane,
        ..ar_step(r, w)
    };
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|b| Slot::floats(b, 4));
    let steps = vec![ar(1, s0, s1), ar(0, s2, s3)];
    let s = LaneSync::plan(&steps, false);
    assert!(s.waits[1] == [s.records[0].unwrap()] && s.joins.is_empty());
    let copy = Stage { bytes: 8, batch: 0 }.step(Slot::floats(9, 4), vec![]);
    let steps = vec![ar(1, s0, s1), copy];
    let w = |turns| LaneSync::plan(&steps, turns).waits[1].len();
    assert!((w(false), w(true)) == (0, 1));
}
#[test]
fn split_join_waits() {
    let s = |b| Slot {
        form: BF16_FORM,
        ..Slot::floats(b, 4 * 3584)
    };
    let ordered = [
        dummy(0, vec![s(0)], s(1)),
        Step {
            lane: COMM_LANE,
            ..ar_step(s(1), s(2))
        },
        dummy(0, vec![s(0)], s(3)),
        dummy(0, vec![s(2), s(3)], s(4)),
        Step {
            lane: COMM_LANE,
            ..ar_step(s(4), s(5))
        },
    ];
    let refs: Vec<&Step> = ordered.iter().collect();
    let sync = LaneSync::plan_with(
        &refs,
        &[0, 0, 0, 0, COMM_LANE],
        &[None, None, None, Some(1), None],
        false,
    );
    assert!(sync.records[1].is_none());
    let join_ev = sync.records[3].expect("join records wait event");
    assert!(sync.waits[4].contains(&join_ev));
}
#[test]
fn copies_reuse_ring() {
    let w = |o| {
        let mut s = Slot::floats(9, 1000);
        s.offset = o;
        s
    };
    let t = |i| Slot::floats(i, 4);
    let mk = || {
        let s = vec![
            dummy(0, vec![w(0)], t(0)),
            dummy(0, vec![w(256), t(0)], t(1)),
            dummy(0, vec![w(512), t(1)], t(2)),
        ];
        let (id, steps) = (Plan::fresh(), s);
        Plan {
            id,
            steps,
            ..Plan::default()
        }
    };
    let ws: Vec<_> = (0..3).map(|i| Some((w(i * 256), 64))).collect();
    let (mut p, mut bat, ring) = (mk(), Batches::default(), Ring { parts: 2, slots: 1 });
    place(&mut p, &ws, ring, &mut bat, false, |_| vec![3, 5]);
    let o = p.sequence(0..3);
    let k: Vec<_> = o.iter().map(|(_, s)| s.kernel.staged()).collect();
    let exp = [0, 1, 9, 2, 9, 9, 3, 4].map(|x| (x < 9).then_some(x));
    assert!(k == exp && p.steps.len() == 3 && o[3].1.also == [ws[0].unwrap().0]);
    assert!(bat.list()[2].experts == [3] && bat.list()[2].evicts == Some(0));
    let s = LaneSync::plan(o.iter().map(|(_, x)| *x), false);
    assert!(s.waits[3] == [s.records[2].unwrap()] && s.waits[5] == [s.records[3].unwrap()]);
    place(&mut mk(), &ws, ring, &mut bat, false, |_| vec![3, 5]);
    assert!(bat.list().len() == 5);
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StubCommit {
    name: &'static str,
    keeping: Keeping,
    no_spare: bool,
    side_route: bool,
}
impl Kernel for StubCommit {
    fn name(&self) -> &'static str {
        self.name
    }
    fn source(&self) -> Source {
        let (entry, text) = (self.name, ByBackend::default());
        Source::Fixed { entry, text }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn side_route(&self) -> bool {
        self.side_route
    }
    fn commit(&self) -> Option<KernelRef> {
        self.keeping.twin(|keeping| Self { keeping, ..*self })
    }
    fn no_spare(&self) -> bool {
        self.no_spare
    }
}
fn kept(index: u32, len: usize) -> Value {
    let info = kept_info(1, 1, len as u32, 0);
    let h = Home::Kept {
        index,
        room: len,
        info,
        pool_max_pages: 0,
    };
    val(len, h)
}
fn peek(name: &'static str, no_spare: bool, reads: Vec<Val>, write: Val) -> Op {
    let kernel = KernelRef::new(StubCommit {
        name,
        keeping: Keeping::Peeks,
        no_spare,
        side_route: false,
    });
    Op {
        rule: name,
        ..op(kernel, reads, write)
    }
}
#[test]
fn commit_shared() {
    let check = |values, ops, out| {
        let sel = Selected {
            values,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(out, vec![16])],
            ..Selected::default()
        };
        let plan = assign(&sel, &[0, 1]);
        let c = &plan.steps[plan.commit()];
        assert!((c[0].lane, c[1].lane) == (0, 1));
        let s = LaneSync::plan(c, false);
        assert!(s.active && s.waits[1] == [s.records[0].unwrap()]);
        c.to_vec()
    };
    let (inp, tmp) = (val(16, Home::Input(0)), val(16, Home::Temp));
    let dc = |r, w| peek("delta_commit", true, r, w);
    let d_ops = vec![
        dc(vec![Val(0), Val(1)], Val(2)),
        dc(vec![Val(2), Val(1)], Val(3)),
    ];
    check(vec![inp, kept(0, 64), tmp, tmp], d_ops, Val(3));
    let gp = |r, w| peek("group_pool", false, r, w);
    let g_vs = vec![inp, kept(0, 64), kept(1, 32), kept(2, 32), tmp, tmp];
    let g_ops = vec![
        gp(vec![Val(0), Val(1), Val(2)], Val(4)),
        gp(vec![Val(0), Val(1), Val(3)], Val(5)),
    ];
    let g = check(g_vs, g_ops, Val(5));
    assert!(g[0].also == [g[0].reads[2], g[0].reads[1]]);
    assert!(g[1].also == [g[1].reads[2], g[1].reads[1]]);
    let make = |n: usize| {
        let mut vs = vec![val(64, Home::Input(0))];
        let mut ops = Vec::new();
        for i in 0..n {
            let (k, o) = (Val(vs.len() as u32), Val(vs.len() as u32 + 1));
            vs.extend([kept(i as u32, 64), val(64, Home::Temp)]);
            ops.push(dc(vec![Val(0), k], o));
        }
        let sel = Selected {
            values: vs,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(Val((2 * n) as u32), vec![64])],
            ..Selected::default()
        };
        let order: Vec<usize> = (0..n).collect();
        let p = assign(&sel, &order);
        assert_eq!(
            tessera_steps::assign::scratch_bytes(&sel, &order),
            p.scratch()
        );
        p
    };
    let (p4, p8) = (make(4), make(8));
    assert_eq!(p8.scratch(), p4.scratch());
    let c8 = &p8.steps[p8.commit()];
    for i in 0..4 {
        assert_eq!(c8[i].write.offset, c8[i + 4].write.offset);
        assert!(c8[i].write.offset != p8.outputs[0].slot.offset);
        for j in (i + 1)..4 {
            assert_ne!(c8[i].write.offset, c8[j].write.offset);
        }
    }
    assert!(LaneSync::plan(c8, false).waits.iter().all(Vec::is_empty));
}
/// One MoE layer: norm, router, route, shared, align, MoE, add.
fn moe_layer() -> Selected {
    let vals = |v: &[u32]| -> Vec<Val> { v.iter().map(|&v| Val(v)).collect() };
    let op = |name, side_route, r: &[u32], w, also: &[u32]| Op {
        kernel: KernelRef::new(StubCommit {
            name,
            keeping: Keeping::Stores,
            no_spare: false,
            side_route,
        }),
        also: vals(also),
        ..peek(name, false, vals(r), Val(w))
    };
    // Router input and shared output stay wider than route temporaries.
    let mut values = [vec![val(16, Home::Input(0))], vec![val(16, Home::Temp); 9]].concat();
    (values[2], values[6]) = (val(256, Home::Temp), val(128, Home::Temp));
    Selected {
        values,
        ops: vec![
            op("norm", false, &[0], 1, &[2]),
            op("router", false, &[2], 3, &[]),
            op("ds41_route", true, &[3], 4, &[5]),
            op("shared", false, &[1], 6, &[]),
            op("align", false, &[5], 7, &[]),
            op("moe", false, &[1, 7, 4], 8, &[]),
            op("add", false, &[6, 8], 9, &[]),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(9), vec![16])],
        ..Selected::default()
    }
}
#[test]
fn router_lane_waits() {
    let (s, order) = (moe_layer(), [0, 1, 2, 3, 4, 5, 6]);
    let lanes = |p: &Plan| -> Vec<u8> { p.steps.iter().map(|st| st.lane).collect() };
    let off = assign_side(&s, &order, false);
    let plan = assign_side(&s, &order, true);
    assert!(lanes(&off) == [0; 7] && lanes(&plan) == [0, 3, 3, 0, 0, 0, 0]);
    // Without extension, shared reuses the dead router input slot.
    assert!(overlaps(off.steps[1].reads[0], off.steps[3].write));
    // The shared step keeps clear of the side buffers.
    let (w, st) = (plan.steps[3].write, &plan.steps);
    let side = [st[1].reads[0], st[1].write, st[2].write];
    assert!(side.iter().all(|&r| !overlaps(r, w)));
    // Waits: router on norm, picks reader on route.
    let sync = LaneSync::plan(&plan.steps, false);
    assert_eq!(sync.waits[1], vec![sync.records[0].unwrap()]);
    assert_eq!(sync.waits[3..5], [vec![], vec![sync.records[2].unwrap()]]);
}
