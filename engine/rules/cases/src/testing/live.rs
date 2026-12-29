//! Live-device runs and knob checks that kernel tests share.

use super::cuda::step_text;
use super::{gpu_runs, tuned};
use std::borrow::Borrow;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{DType, DimName::Rows, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Knobs, Limits, Pins, Plan, Settings, lower};
use tessera_run::open;
use tessera_testkit::{freeze_local_rows, x_pair_of};

/// `gpu_runs`, when `backend` is also the picked backend.
pub fn live_runs(backend: Backend) -> Option<Settings> {
    picked().filter(|&b| b == backend).and_then(gpu_runs)
}
/// `live_runs` for CUDA.
pub fn cuda() -> Option<Settings> {
    live_runs(Backend::Cuda)
}
/// The live CUDA device. Panics when `probe` cannot open.
pub fn live_platform(probe: impl FnOnce(&Settings) -> Plan) -> Option<(Settings, Platform)> {
    let s = cuda()?;
    Some((s.clone(), open(probe(&s), &s).unwrap().platform()))
}
/// Opens `plan`, loads `weights` in order and runs `inputs`.
pub fn exec<T: Borrow<Tensor>>(p: Plan, ws: &[Tensor], xs: &[T], s: &Settings) -> Vec<Tensor> {
    let mut r = open(p, s).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
    r.run(&xs.iter().map(|t| t.borrow().view()).collect::<Vec<_>>())
        .unwrap()
}
/// A tensor of `vals`, rounded to BF16 when `dt` asks.
pub fn typed(shape: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    x_pair_of(shape, vals, dt == DType::Bf16).1
}
/// `p` with BF16 activations and outputs.
pub fn bf16_io(p: Pins) -> Pins {
    p.activations(BF16_FORM).outputs(BF16_FORM)
}
/// Relative-error check. NaN and inf must match.
pub fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{tag}[{i}]: {a}");
        } else if b.is_infinite() {
            assert_eq!(a, b, "{tag}[{i}]");
        } else {
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(a.is_finite() && err <= tol, "{tag}[{i}]: {a} vs {b}");
        }
    }
}
/// A mock GB10 on the host platform.
pub fn gb10_host() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}
/// `g` frozen to `r` rows. `keep` keeps the symbolic dims.
pub fn freeze(g: Graph, r: u64, keep: bool) -> Graph {
    let mut g = freeze_local_rows(g, r);
    if !keep {
        g.dims.clear();
    }
    g
}
/// Asserts that each comma-separated `pfx:spec` fails to parse.
pub fn bad(pfx: &str, specs: &str) {
    let mut k = Knobs::default();
    specs
        .split(',')
        .for_each(|s| assert!(k.parse(&format!("{pfx}:{s}")).is_err(), "{s}"));
}
/// Checks that `kb` applies inside its rows and chip scope.
pub fn scope(
    dev: &Device,
    rule: &str,
    kb: &str,
    w: [Option<&str>; 2],
    rs: [u64; 2],
    gs: [&Graph; 2],
) {
    let ([def_s, ovr], [pr, sr], [gd, ga]) = (w, rs, gs);
    let ovr = ovr.unwrap();
    let chk = |s: &str, w: Option<&str>| match w {
        Some(x) => assert!(s.contains(x), "missing {x}"),
        None => assert!(!s.contains(ovr.rsplit_once(' ').unwrap().0)),
    };
    let sc = |r, c| tuned(dev, &[format!("{kb},rows={r}..{r},chip={c}")]);
    let (dh, ds, dc) = (sc(pr, "sm_121"), sc(sr, "sm_121"), sc(pr, "sm_89"));
    let pd = lower(gd, 0, &[(Rows, pr)], dev).unwrap();
    let po = lower(gd, 0, &[(Rows, pr)], &dh).unwrap();
    assert_eq!(pd.steps[0].rule, rule);
    chk(step_text(&pd.steps[0]), def_s);
    chk(step_text(&po.steps[0]), Some(ovr));
    let k0 = pd.steps[0].kernel.load_key().unwrap();
    assert_ne!(k0, po.steps[0].kernel.load_key().unwrap());
    let run = |g, d, r: &[_], x| chk(step_text(&lower(g, 0, r, d).unwrap().steps[0]), x);
    run(gd, &ds, &[(Rows, pr)], def_s);
    run(gd, &dc, &[(Rows, pr)], def_s);
    run(ga, &ds, &[], Some(ovr));
    run(ga, &dh, &[], def_s);
}
