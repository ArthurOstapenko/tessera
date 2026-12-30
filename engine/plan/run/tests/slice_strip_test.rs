//! Sliced-plan liveness and parity tests for L2-stripped `Home::Slice` outputs.

use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Slot, Val, Value, assign, assign_waves, schedule,
    schedule_waves,
};
use tessera_mem::Tensor;
use tessera_run::testing::{host, lockstep, op, slice_parity, value as fval};

fn mop(k: KernelRef, site: &str, reads: Vec<Val>, write: Val, also: Vec<Val>) -> Op {
    let (rule, site) = ("test_map", Some(site.into()));
    Op {
        rule,
        site,
        also,
        ..op(k, reads, write)
    }
}

fn scale(s: f32) -> KernelRef {
    KernelRef::new(Map::plain(vec![MapStage::Scale(s)]))
}

fn add() -> KernelRef {
    KernelRef::new(Map::plain(vec![MapStage::Add]))
}

/// Reads `Val(0)` and writes `out`, with strips `edges` and `inner`.
fn selected(
    values: Vec<Value>,
    ops: Vec<Op>,
    out: u32,
    edges: &[(usize, usize)],
    inner: &[bool],
) -> Selected {
    Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(out), vec![16])],
        strip_edges: edges.to_vec(),
        strip_interior: inner.to_vec(),
        ..Selected::default()
    }
}

/// Eight-element strips of `of`, at 0 then at 8.
fn strips(of: &[u32]) -> Vec<Value> {
    let at = |at| of.iter().map(move |&v| fval(8, Home::Slice(Val(v), at)));
    at(0).chain(at(8)).collect()
}

fn covers(spans: &[(u32, usize, usize)], slot: Slot) -> bool {
    let (lo, hi) = (slot.offset, slot.offset + slot.bytes());
    spans
        .iter()
        .any(|&(b, s, n)| b == slot.buffer && s <= lo && s + n >= hi)
}

fn clobber_plan() -> Plan {
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let ops = vec![
        mop(scale(-9.5), "layer.0.c", vec![Val(0)], Val(1), vec![]),
        mop(scale(-9.5), "layer.1.c", vec![Val(1)], Val(2), vec![]),
    ];
    let sel = selected(vec![inp, temp, temp], ops, 2, &[], &[]);
    assign(&sel, &schedule(&sel))
}

fn check_slice_parity(plan: &Plan, slices: usize) {
    let inp = Tensor::f32(vec![16], (0..16).map(|i| i as f32 * 0.5 + 1.0).collect());
    let alt = Tensor::f32(vec![16], (0..16).map(|i| -100.0 - i as f32).collect());
    let open = |p| lockstep(p, &host()).unwrap();
    slice_parity(open, plan, &clobber_plan(), (&inp, &alt), slices);
}

#[test]
fn sliced_layer_live_parity() {
    // Layer 0 writes `mid` via `Home::Slice` strips.
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let values = [vec![inp, temp], strips(&[0, 1]), vec![temp; 2]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
        mop(scale(2.0), "layer.0.s1", vec![Val(4)], Val(5), vec![]),
        mop(add(), "layer.1.a", vec![Val(1), Val(0)], Val(6), vec![]),
        mop(scale(0.5), "layer.2.b", vec![Val(6)], Val(7), vec![]),
    ];
    let sel = selected(values, ops, 7, &[(0, 1)], &[false, true, false, false]);
    for plan in [
        assign(&sel, &schedule(&sel)),
        assign_waves(&sel, &schedule_waves(&sel)),
    ] {
        let (cut, spans) = &plan.layer_live[0];
        assert!(covers(spans, plan.steps[*cut].reads[0]));
        check_slice_parity(&plan, 2);
    }

    // Sliced `op.also` outputs are tracked too.
    let values = [vec![inp, temp, temp], strips(&[0, 1, 2]), vec![temp]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(3)], Val(4), vec![Val(5)]),
        mop(scale(2.0), "layer.0.s1", vec![Val(6)], Val(7), vec![Val(8)]),
        mop(add(), "layer.1.a", vec![Val(1), Val(2)], Val(9), vec![]),
    ];
    let also_sel = selected(values, ops, 9, &[(0, 1)], &[false, true, false]);
    let aplan = assign(&also_sel, &schedule(&also_sel));
    let (acut, aspans) = &aplan.layer_live[0];
    assert!(covers(aspans, aplan.steps[*acut].reads[0]));
    assert!(covers(aspans, aplan.steps[*acut].reads[1]));
}

#[test]
fn cross_layer_strip_cuts() {
    // Cross-layer strip spans `layer.0` and `layer.1`.
    let (inp, temp) = (fval(16, Home::Input(0)), fval(16, Home::Temp));
    let strip = |v, at| fval(8, Home::Slice(Val(v), at));
    let half = |at| vec![strip(0, at), fval(8, Home::Temp), strip(1, at)];
    let values = [vec![inp, temp], half(0), half(8), vec![temp; 2]].concat();
    let ops = vec![
        mop(scale(2.0), "layer.0.s0", vec![Val(2)], Val(3), vec![]),
        mop(scale(3.0), "layer.1.s0", vec![Val(3)], Val(4), vec![]),
        mop(scale(2.0), "layer.0.s1", vec![Val(5)], Val(6), vec![]),
        mop(scale(3.0), "layer.1.s1", vec![Val(6)], Val(7), vec![]),
        mop(add(), "layer.1.post", vec![Val(1), Val(0)], Val(8), vec![]),
        mop(scale(0.5), "layer.2.end", vec![Val(8)], Val(9), vec![]),
    ];
    let edges = [(0, 1), (1, 2), (2, 3)];
    let inner = [false, true, true, true, false, false];
    let cross = selected(values, ops, 9, &edges, &inner);
    let cplan = assign(&cross, &schedule(&cross));
    let cut_steps: Vec<usize> = cplan.layer_live.iter().map(|&(s, _)| s).collect();
    assert_eq!(cut_steps, vec![4, 5]);
    assert!(covers(&cplan.layer_live[0].1, cplan.steps[4].reads[0]));
    check_slice_parity(&cplan, 2);
}
