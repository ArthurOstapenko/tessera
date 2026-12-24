//! Shape, port, weight, device, and run helpers for DFlash tests.

#![allow(dead_code)]

use tessera_gpukit::platform::Platform;
use tessera_graph::{DType, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor as IT;
use tessera_lower::form::Load;
use tessera_lower::{Compute, Device, Knobs, Pins, Plan, Settings, lower};
use tessera_run::open;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Port, Role, Tensor};

pub fn de(d: &[u64]) -> Vec<DimExpr> {
    d.iter().map(|&x| x.into()).collect()
}
pub fn pt(d: &[u64], dt: DType) -> Port {
    let (role, ty) = (Role::Tokens, TensorType::new(de(d), dt));
    Port { role, ty }
}
pub fn wt(m: &Model, k: &str, d: &[u64]) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(d, DType::F32).ty)
}
pub fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(de(d))
}
pub fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
}
pub fn fv(s: &[usize], scale: f32, n: &mut Noise) -> IT {
    let vs = (0..s.iter().product()).map(|_| n.draw() * scale).collect();
    IT::f32(s.to_vec(), vs)
}
pub fn cdev(arch: &str, pins: Pins) -> Device {
    let d = Device::default().on(Platform::preset("cuda", arch).unwrap());
    d.pinned(pins).with_compute(Compute::Bf16)
}
pub fn lo(g: &Graph, d: &Device) -> Plan {
    lower(g, 0, &[], d).unwrap()
}
pub fn has(p: &Plan, e: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.name() == e)
}
pub fn no_r(p: &Plan, rule: &str) -> bool {
    p.steps.iter().all(|s| s.rule != rule)
}
pub fn check_other_backends(g: &Graph, rule: &str) {
    for (b, a) in [("metal", "applegpu_g15s"), ("rocm", "gfx942")] {
        let d = Device::default().on(Platform::preset(b, a).unwrap());
        assert!(no_r(&lo(g, &d), rule));
    }
}
pub fn knobs(ss: &[&str]) -> Knobs {
    let mut k = Knobs::default();
    ss.iter().for_each(|s| k.parse(s).unwrap());
    k
}
pub fn pins_all(act: &'static dyn Load, out: &'static dyn Load) -> Pins {
    Pins::all(act).activations(act).outputs(out)
}
pub fn run_plan(p: Plan, ws: &[IT], xs: &[IT], s: &Settings) -> IT {
    let mut r = open(p, s).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
    let vs: Vec<_> = xs.iter().map(IT::view).collect();
    r.run(&vs).unwrap().pop().unwrap()
}
pub fn check_gpu(
    (g, d, all): (&Graph, &Device, &[&str]),
    (ws, xs, want): (&[IT], &[IT], &IT),
    (s, tol, check_ref): (&Settings, Option<f32>, bool),
) {
    let u = all.iter().fold(d.clone(), |acc, &e| acc.without(e));
    let (got, base) = (
        run_plan(lo(g, d), ws, xs, s),
        run_plan(lo(g, &u), ws, xs, s),
    );
    if let Some(tol) = tol {
        let (gv, bv) = (got.view().to_f32().unwrap(), base.view().to_f32().unwrap());
        assert!(max_abs_diff(&gv, &bv) <= tol);
    } else {
        let gi = got.indices().unwrap();
        assert_eq!(gi, base.indices().unwrap());
        assert!(!check_ref || gi == want.indices().unwrap());
    }
}
