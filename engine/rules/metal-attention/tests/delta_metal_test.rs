//! Verifies native Metal Gated DeltaNet and causal conv1d kernels.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::DimName::{HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::{Backend, Device, Pick, Pins, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, delta_inputs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Taps, TensorType, Weights};

fn metal_settings() -> Option<tessera_lower::Settings> {
    runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
}

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn ragged_conv_graph(seqs: u64, width: u64, taps: u64, dilation: u64, max_rows: u64) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, max_rows),
    ];
    let m = Model::new(dims);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let [x, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, x_ty),
            port(Role::Slots, id_ty.clone()),
            port(Role::Positions, id_ty),
        ],
    );
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let hist = (taps - 1) * dilation;
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(hist),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let out = x.conv_rows(&w, dilation as u32, &state, [&slots, &pos]);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn delta_metal_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(41);
    for &(dk, dv) in &[(64u64, 64u64), (128, 128)] {
        let (seqs, heads, kv) = (4u64, 4u64, 2u64);
        let g = ragged_delta(seqs, [heads, kv, dk, dv], 32);
        let mut store = Store::default();
        let mut runner: Option<Box<dyn Run>> = None;
        // Prefill multi-slot, then coalesced decode with filler and reset.
        let batches: [(Vec<u32>, Vec<u32>); 3] = [
            (
                (0..12).map(|_| 0).chain((0..10).map(|_| 2)).collect(),
                (0..12).chain(0..10).collect(),
            ),
            (vec![0, 0, 2], vec![12, 12, 10]),
            (vec![0, 2, 2], vec![0, 11, 12]),
        ];
        for (slots, pos) in batches {
            let n = slots.len();
            let inputs = delta_inputs([heads, kv, dk, dv], slots, pos, &mut draws);
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let dev = Device::guess(&settings).favoring("delta_metal");
            let plan = lower(&g, 0, &[(Seqs, seqs), (Rows, n as u64)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "delta_metal_rows")
            );
            let r = match runner.as_mut() {
                Some(r) => {
                    r.replan(&plan).unwrap();
                    r
                }
                None => runner.insert(open(plan, &settings).unwrap()),
            };
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 2e-4, "dk={dk} n={n}: off {off:e}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv_batches(
    settings: &tessera_lower::Settings,
    g: &tessera_trace::Graph,
    w: &Tensor,
    pins: &Pins,
    seqs: u64,
    width: u64,
    batches: Vec<(Vec<u32>, Vec<u32>)>,
    tol: f32,
    tag: &str,
    draws: &mut Noise,
) {
    let mut store = Store::default();
    let mut runner: Option<Box<dyn Run>> = None;
    for (slots, pos) in batches {
        let n = slots.len();
        let x = Tensor::f32(
            vec![n, width as usize],
            (0..n * width as usize).map(|_| draws.draw()).collect(),
        );
        let inputs = [x, Tensor::u32(vec![n], slots), Tensor::u32(vec![n], pos)];
        let want = run_kept(g, std::slice::from_ref(w), &mut store, 0, &inputs).unwrap();
        let dev = Device::guess(settings)
            .favoring("conv_metal")
            .pinned(pins.clone());
        let plan = lower(g, 0, &[(Seqs, seqs), (Rows, n as u64)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == "conv_metal_rows")
        );
        let r = match runner.as_mut() {
            Some(r) => {
                r.replan(&plan).unwrap();
                r
            }
            None => {
                let r = runner.insert(open(plan, settings).unwrap());
                r.load(0, w.view()).unwrap();
                r
            }
        };
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < tol, "{tag} n={n}: off {off:e}");
    }
}

#[test]
fn conv_metal_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(57);
    let forms: [(Option<&'static dyn Load>, f32); 2] = [(None, 1e-4), (Some(BF16_FORM), 2e-2)];
    for &dilation in &[1u64, 2u64] {
        let (seqs, width, taps) = (4u64, 32u64, 4u64);
        let g = ragged_conv_graph(seqs, width, taps, dilation, 32);
        let w = Tensor::f32(
            vec![width as usize, taps as usize],
            (0..(width * taps) as usize).map(|_| draws.draw()).collect(),
        );
        for (w_form, tol) in forms {
            let mut pins = Pins::default();
            if let Some(f) = w_form {
                pins.weights = f;
            }
            let batches = vec![
                (
                    (0..12).map(|_| 0).chain((0..10).map(|_| 2)).collect(),
                    (0..12).chain(0..10).collect(),
                ),
                (vec![0, 0, 2], vec![12, 12, 10]),
                (vec![0, 2, 2], vec![0, 11, 12]),
            ];
            run_conv_batches(
                &settings,
                &g,
                &w,
                &pins,
                seqs,
                width,
                batches,
                tol,
                &format!("dil={dilation}"),
                &mut draws,
            );
        }
    }
    // Single-sequence prefill must stay race-free across chunk continuations.
    let (seqs, width, taps) = (1u64, 256u64, 4u64);
    let g = ragged_conv_graph(seqs, width, taps, 1, 64);
    let w = Tensor::f32(
        vec![width as usize, taps as usize],
        (0..(width * taps) as usize).map(|_| draws.draw()).collect(),
    );
    let batches = vec![
        (vec![0; 40], (0..40).collect()),
        (vec![0, 0], vec![40, 41]),
        (vec![0; 44], (42..86).collect()),
    ];
    run_conv_batches(
        &settings,
        &g,
        &w,
        &Pins::default(),
        seqs,
        width,
        batches,
        1e-4,
        "seqs=1",
        &mut draws,
    );
}

fn sconv_graph(seqs: u64, width: u64, taps: u64, mode: u8) -> Graph {
    let dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Hidden, width),
        Dim::bounded(Rows, 32),
    ];
    let m = Model::new(dims);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = TensorType::new([Rows], DType::U32);
    let (x, h_opt, slots, pos) = if mode == 2 {
        let [x, h, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, x_ty.clone()),
                port(Role::Tokens, x_ty),
                port(Role::Slots, id_ty.clone()),
                port(Role::Positions, id_ty),
            ],
        );
        (x, Some(h), slots, pos)
    } else {
        let [x, slots, pos] = m.entry(
            EntryKind::Step,
            [
                port(Role::Tokens, x_ty),
                port(Role::Slots, id_ty.clone()),
                port(Role::Positions, id_ty),
            ],
        );
        (x, None, slots, pos)
    };
    let mut path = vec![PathSeg::Field("taps".into())];
    let w = Taps::declare(&m, &mut path, &[width.into(), taps.into()]);
    let state = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(taps - 1),
            DimExpr::from(Hidden),
        ],
        DType::F32,
    ));
    let y = x.conv_rows(&w, 1, &state, [&slots, &pos]);
    let s = x.add(&y).scale(0.5);
    let out = match mode {
        1 => s,
        2 => h_opt.unwrap().add(&s),
        4 => y.act(tessera_graph::Act::Silu),
        _ => y.add(&s),
    };
    m.finish([(Role::Logits, &out)])
}

fn m4_conv_device() -> Device {
    let mut p = tessera_lower::Platform {
        backend: "metal".into(),
        arch: "apple9".into(),
        name: "Apple M4 Pro".into(),
        units: 20,
        bandwidth: 273e9,
        ..tessera_lower::Platform::assumed(tessera_lower::Limits::assumed())
    };
    p.limits.msl_bfloat = true;
    Device::guess(&tessera_run_device::testing::host())
        .on(p)
        .favoring("conv_metal")
}

#[test]
fn conv_sconv_modes() {
    let dev = m4_conv_device();
    // Positive checks for fused modes 1, 2, and SiLU (4).
    for mode in [1u8, 2, 4] {
        let g = sconv_graph(2, 32, 4, mode);
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, 8)], &dev).unwrap();
        let convs: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "conv_metal_rows")
            .collect();
        assert_eq!(convs.len(), 1, "mode={mode}: {convs:?}");
        assert_eq!(
            plan.steps.len(),
            1,
            "mode={mode}: expected single fused step"
        );
    }
    // Self-residual must not advance stateful conv twice.
    let g_self = sconv_graph(1, 4, 4, 3);
    let plan_self = lower(&g_self, 0, &[(Seqs, 1), (Rows, 1)], &dev).unwrap();
    let conv_count = plan_self
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "conv_metal_rows")
        .count();
    assert_eq!(conv_count, 1, "self-residual must update conv state once");

    // Continuation parity on host and Metal for self-residual.
    let mut taps = vec![0.0f32; 4 * 4];
    for c in 0..4 {
        taps[c * 4 + 2] = 1.0;
    }
    let w_self = Tensor::f32(vec![4, 4], taps);
    for settings in runs() {
        let mut store = Store::default();
        let mut runner: Option<Box<dyn Run>> = None;
        let step_dev = Device::guess(&settings).favoring("conv_metal");
        let seq = [
            (vec![1.0f32; 4], vec![0u32], vec![0u32]),
            (vec![2.0f32; 4], vec![0u32], vec![1u32]),
            (vec![3.0f32; 4], vec![0u32], vec![2u32]),
            (vec![7.0f32; 4], vec![0u32], vec![3u32]),
        ];
        let mut last = Vec::new();
        for (vals, slots, pos) in seq {
            let inputs = [
                Tensor::f32(vec![1, 4], vals),
                Tensor::u32(vec![1], slots),
                Tensor::u32(vec![1], pos),
            ];
            let want = run_kept(
                &g_self,
                std::slice::from_ref(&w_self),
                &mut store,
                0,
                &inputs,
            )
            .unwrap();
            let p = lower(&g_self, 0, &[(Seqs, 1), (Rows, 1)], &step_dev).unwrap();
            let r = match runner.as_mut() {
                Some(r) => {
                    r.replan(&p).unwrap();
                    r
                }
                None => {
                    let r = runner.insert(open(p, &settings).unwrap());
                    r.load(0, w_self.view()).unwrap();
                    r
                }
            };
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-4, "self-res off {off:e}");
            last = got.floats().unwrap().to_vec();
        }
        assert!(max_abs_diff(&last, &[8.0; 4]) < 1e-4, "got {last:?}");
    }

    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(89);
    for mode in [1u8, 2, 4] {
        let g = sconv_graph(2, 32, 4, mode);
        let w = Tensor::f32(vec![32, 4], (0..32 * 4).map(|_| draws.draw()).collect());
        let mut store = Store::default();
        let mut runner: Option<Box<dyn Run>> = None;
        let step_dev = Device::guess(&settings).favoring("conv_metal");
        for (slots, pos) in [(vec![0; 20], (0..20).collect()), (vec![0, 0], vec![20, 21])] {
            let n = slots.len();
            let x = Tensor::f32(vec![n, 32], (0..n * 32).map(|_| draws.draw()).collect());
            let mut inputs = vec![x];
            if mode == 2 {
                inputs.push(Tensor::f32(
                    vec![n, 32],
                    (0..n * 32).map(|_| draws.draw()).collect(),
                ));
            }
            inputs.push(Tensor::u32(vec![n], slots));
            inputs.push(Tensor::u32(vec![n], pos));
            let want = run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &inputs).unwrap();
            let p = lower(&g, 0, &[(Seqs, 2), (Rows, n as u64)], &step_dev).unwrap();
            assert_eq!(p.steps.len(), 1, "metal mode={mode}");
            let r = match runner.as_mut() {
                Some(r) => {
                    r.replan(&p).unwrap();
                    r
                }
                None => {
                    let r = runner.insert(open(p, &settings).unwrap());
                    r.load(0, w.view()).unwrap();
                    r
                }
            };
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap().remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 1e-4, "metal mode={mode} n={n}: off {off:e}");
        }
    }
}

fn kda_graph(seqs: u64, [h, kh, dk, dv]: [u64; 4]) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let p = |role, ty| Port { role, ty };
    let qk = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
    let x = m.entry(
        EntryKind::Step,
        [
            p(Role::Tokens, qk.clone()),
            p(Role::Tokens, qk),
            p(
                Role::Tokens,
                TensorType::new([Rows, Heads, Hidden], DType::F32),
            ),
            p(
                Role::Tokens,
                TensorType::new([Rows, Heads, HeadDim], DType::F32),
            ),
            p(Role::Tokens, TensorType::new([Rows, Heads], DType::F32)),
            p(Role::Slots, TensorType::new([Rows], DType::U32)),
            p(Role::Positions, TensorType::new([Rows], DType::U32)),
        ],
    );
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        (dk as f32).recip(),
        &kept,
        [&x[0], &x[1], &x[2]],
        [&x[3], &x[4]],
        [&x[5], &x[6]],
    );
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kda_metal_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(137);
    type KdaCase<'a> = (u64, u64, Option<&'static dyn Load>, &'a str, f32);
    let cases: &[KdaCase<'_>] = &[
        (64, 64, None, "kda_metal:v_split=1", 3e-4),
        (128, 128, None, "kda_metal:v_split=2", 3e-4),
        (128, 128, None, "kda_metal:v_split=4", 3e-4),
        (128, 128, Some(BF16_FORM), "", 5e-2),
    ];
    for &(dk, dv, act_pin, knob, tol) in cases {
        let (seqs, heads, kv) = (4u64, 4u64, 4u64);
        let g = kda_graph(seqs, [heads, kv, dk, dv]);
        let mut store = Store::default();
        let mut runner: Option<Box<dyn Run>> = None;
        let batches: [(Vec<u32>, Vec<u32>); 3] = [
            (
                (0..12).map(|_| 0).chain((0..10).map(|_| 2)).collect(),
                (0..12).chain(0..10).collect(),
            ),
            (vec![0, 0, 2], vec![12, 12, 10]),
            (vec![0, 2, 2], vec![0, 11, 12]),
        ];
        for (slots, pos) in batches {
            let n = slots.len();
            let mut mk = |sh: Vec<usize>, sc: f32, bias: f32| {
                let len: usize = sh.iter().product();
                Tensor::f32(sh, (0..len).map(|_| draws.draw() * sc + bias).collect())
            };
            let inputs = [
                mk(vec![n, kv as usize, dk as usize], 0.2, 0.0),
                mk(vec![n, kv as usize, dk as usize], 0.2, 0.0),
                mk(vec![n, heads as usize, dv as usize], 0.5, 0.0),
                mk(vec![n, heads as usize, dk as usize], 0.5, -0.5),
                mk(vec![n, heads as usize], 0.2, 0.5),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], pos),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default();
            if let Some(f) = act_pin {
                pins.activations = f;
                pins.outputs = f;
            }
            let mut dev = Device::guess(&settings).pinned(pins);
            if !knob.is_empty() {
                dev.knobs.parse(knob).unwrap();
            }
            let plan = lower(&g, 0, &[(Seqs, seqs), (Rows, n as u64)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "kda_metal_rows"),
                "expected kda_metal_rows for dk={dk} {knob}"
            );
            let r = match runner.as_mut() {
                Some(r) => {
                    r.replan(&plan).unwrap();
                    r
                }
                None => runner.insert(open(plan, &settings).unwrap()),
            };
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = r.run(&views).unwrap().remove(0);
            let got_f = got.floats().unwrap();
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite dk={dk}");
            let off = max_abs_diff(got_f, want[0].floats().unwrap());
            assert!(off < tol, "dk={dk} n={n} {knob}: off {off:e}");
        }
    }
}
