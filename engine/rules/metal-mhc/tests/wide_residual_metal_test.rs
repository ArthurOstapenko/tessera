//! Lowering and Metal parity tests for wide-residual kernels.

use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_metal_kernels as _;
use tessera_metal_mhc as _;
use tessera_rule_cases::testing::metal::metal;
use tessera_rule_cases::testing::{diff_cos, head_rows, m4_pro, names, to_f32};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const STREAMS: DimName = DimName::named("Streams");
const KS: [&str; 5] = [
    "metal_wide_read",
    "metal_wide_read_norm",
    "metal_wide_write",
    "metal_wide_write_read_norm",
    "metal_wide_write_read_norm2",
];

#[derive(Weights)]
struct MetalWideW {
    #[shape(STREAMS)]
    rd: Vector,
    #[shape(STREAMS)]
    wr: Vector,
    #[shape(STREAMS)]
    ret: Vector,
    #[shape(Hidden)]
    norm: Norm,
    #[shape(Hidden)]
    norm2: Norm,
}

#[derive(Clone, Copy)]
enum Pattern {
    ReadOnly,
    ReadAndNorm,
    WriteOnly,
    FusedDropStreams,
    FusedKeepStreams,
    FusedWithShortcut,
    FusedDualRead,
    FusedDualDrop,
}

fn build_graph(rows: u64, streams: u64, dim: u64, pat: Pattern) -> Graph {
    let dims = [(Rows, rows), (STREAMS, streams), (Hidden, dim)]
        .map(|(n, v)| Dim::fixed(n, v))
        .into();
    let m = Model::new(dims);
    let w: MetalWideW = tessera_trace::declare(&m);
    let port = |s: Shape| Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    };
    let read_op = |s: &TrTensor, l: &Vector| {
        let wt = l
            .stored()
            .act(Act::Sigmoid)
            .reshape(vec![1u64.into(), STREAMS.into()])
            .expand(0, Rows);
        s.mix(1, &wt)
    };
    let write_op = |s: &TrTensor, u: &TrTensor| {
        let bcast = |x: TrTensor| {
            x.reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
                .expand(0, Rows)
                .expand(2, Hidden)
        };
        let wg = bcast(w.wr.stored().act(Act::Sigmoid).scale(2.0));
        let rg = bcast(
            w.ret
                .stored()
                .scale(-1.0)
                .act(Act::Sigmoid)
                .scale(-0.1)
                .shift(1.0),
        );
        let ue = u
            .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, STREAMS);
        s.mul(&rg).add(&ue.mul(&wg))
    };
    let rn = |s: &TrTensor, l: &Vector, n: &Norm| read_op(s, l).rms_norm(n, 1e-5);
    let p_s = port([Rows, STREAMS, Hidden].into());
    if matches!(pat, Pattern::ReadOnly | Pattern::ReadAndNorm) {
        let [s] = m.entry(EntryKind::Forward, [p_s]);
        let y = match pat {
            Pattern::ReadOnly => read_op(&s.scale(1.0), &w.rd),
            _ => read_op(&s.scale(1.0), &w.rd).rms_norm(&w.norm, 1e-5),
        };
        return m.finish([(Role::Logits, &y)]);
    }
    let [s, u] = m.entry(EntryKind::Forward, [p_s, port([Rows, Hidden].into())]);
    let pre = s.scale(1.0);
    let next = write_op(&pre, &u.scale(1.0));
    match pat {
        Pattern::WriteOnly => m.finish([(Role::Logits, &next)]),
        Pattern::FusedDropStreams => m.finish([(Role::Logits, &rn(&next, &w.rd, &w.norm))]),
        Pattern::FusedKeepStreams => m.finish([
            (Role::Logits, &rn(&next, &w.rd, &w.norm)),
            (Role::Logits, &next.scale(1.0)),
        ]),
        Pattern::FusedWithShortcut => m.finish([
            (Role::Logits, &rn(&pre, &w.ret, &w.norm)),
            (Role::Logits, &rn(&next, &w.rd, &w.norm)),
            (Role::Logits, &next.scale(1.0)),
        ]),
        Pattern::FusedDualRead | Pattern::FusedDualDrop => {
            let (a, b) = (rn(&next, &w.ret, &w.norm), rn(&next, &w.rd, &w.norm2));
            if matches!(pat, Pattern::FusedDualDrop) {
                return m.finish([(Role::Logits, &a), (Role::Logits, &b)]);
            }
            m.finish([
                (Role::Logits, &a),
                (Role::Logits, &b),
                (Role::Logits, &next.scale(1.0)),
            ])
        }
        _ => unreachable!(),
    }
}

fn all_pins(form: &'static dyn Load) -> Pins {
    Pins::all(form).activations(form).outputs(form)
}

fn weights(rng: &mut Noise, streams: usize, dim: usize, [a, b]: [f32; 2]) -> Vec<Tensor> {
    let shapes = [(streams, a), (streams, a), (streams, a), (dim, b), (dim, b)];
    shapes.map(|(n, sc)| rng.scaled(&[n], false, sc)).into()
}

fn exec_metal(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    wt: &[Tensor],
    ins: &[Tensor],
    want: &str,
) -> Vec<Tensor> {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let got = names(&plan);
    assert!(got.contains(&want), "want={want} got={got:?}");
    let mut sess = open(plan, s).expect("open");
    for (i, t) in wt.iter().enumerate() {
        sess.load(i as u32, t.view()).expect("load");
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    sess.run(&views).expect("run")
}

fn check_parity(
    rng: &mut Noise,
    s: &Settings,
    dev: &Device,
    (pat, rows, streams, dim, want): (Pattern, usize, usize, usize, &str),
    (max_diff, min_cos): (f32, f32),
) {
    let wt = weights(rng, streams, dim, [0.8, 0.5]);
    let s_in = rng.scaled(&[rows, streams, dim], false, 0.5);
    let ins = match pat {
        Pattern::ReadOnly | Pattern::ReadAndNorm => vec![s_in],
        _ => vec![s_in, rng.scaled(&[rows, dim], false, 0.5)],
    };
    let g = build_graph(rows as u64, streams as u64, dim as u64, pat);
    let got = exec_metal(&g, dev, s, &wt, &ins, want);
    let expected = run(&g, &wt, 0, &ins).expect("interp");
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected) {
        let av = to_f32(a);
        let (diff, cos) = diff_cos(&av, b.floats().unwrap());
        assert!(
            av.iter().all(|v| v.is_finite()) && diff <= max_diff && cos >= min_cos,
            "rows={rows} streams={streams} dim={dim} diff={diff} cos={cos}"
        );
    }
}

#[test]
fn wide_plans() {
    for form in [F32_FORM, BF16_FORM] {
        let dev = Device::guess(&host())
            .on(m4_pro(true))
            .pinned(all_pins(form));
        for (pat, rows, dim, want) in [
            (Pattern::ReadOnly, 1, 3072, KS[0]),
            (Pattern::ReadAndNorm, 4, 3072, KS[1]),
            (Pattern::WriteOnly, 8, 3072, KS[2]),
            (Pattern::FusedDropStreams, 1, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 64, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 2048, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 4, 5632, KS[3]),
            (Pattern::FusedKeepStreams, 2, 8192, KS[3]),
            (Pattern::FusedDualRead, 1, 3072, KS[4]),
            (Pattern::FusedDualRead, 4, 3072, KS[4]),
            (Pattern::FusedDualRead, 2, 5632, KS[4]),
            (Pattern::FusedDualRead, 2, 8192, KS[4]),
            (Pattern::FusedDualDrop, 1, 3072, KS[4]),
            (Pattern::FusedDualDrop, 4, 3072, KS[4]),
        ] {
            let got = names(&lower(&build_graph(rows, 3, dim, pat), 0, &[], &dev).unwrap());
            assert!(got.contains(&want), "dim={dim} want={want} got={got:?}");
        }
        let g = build_graph(512, 3, 3072, Pattern::FusedWithShortcut);
        let fan = names(&lower(&g, 0, &[], &dev).unwrap());
        assert!(fan.contains(&KS[1]) && fan.contains(&KS[3]) && !fan.contains(&KS[2]));
        assert!(!fan.contains(&KS[4]));
    }
}

#[test]
fn wide_parity() {
    let Some(s) = metal() else {
        return;
    };
    let base = Device::guess(&s);
    let mut rng = Noise(0x51A0_0777);
    for (form, tol) in [(F32_FORM, (5e-5, 0.999999)), (BF16_FORM, (3e-2, 0.9998))] {
        let dev = base.clone().pinned(all_pins(form));
        for case in [
            (Pattern::ReadOnly, 1usize, 3usize, 4usize, KS[0]),
            (Pattern::ReadOnly, 1, 3, 128, KS[0]),
            (Pattern::ReadOnly, 4, 5, 28, KS[0]),
            (Pattern::ReadAndNorm, 1, 3, 3072, KS[1]),
            (Pattern::ReadAndNorm, 4, 3, 100, KS[1]),
            (Pattern::ReadAndNorm, 2, 3, 5632, KS[1]),
            (Pattern::WriteOnly, 1, 3, 4, KS[2]),
            (Pattern::WriteOnly, 1, 3, 3072, KS[2]),
            (Pattern::WriteOnly, 32, 3, 3072, KS[2]),
            (Pattern::FusedDropStreams, 1, 3, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 4, 3, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 512, 3, 3072, KS[3]),
            (Pattern::FusedKeepStreams, 2, 3, 5632, KS[3]),
            (Pattern::FusedKeepStreams, 2, 3, 8192, KS[3]),
            (Pattern::FusedWithShortcut, 8, 3, 3072, KS[3]),
            (Pattern::FusedDualRead, 1, 3, 3072, KS[4]),
            (Pattern::FusedDualRead, 4, 3, 3072, KS[4]),
            (Pattern::FusedDualRead, 2, 3, 5632, KS[4]),
            (Pattern::FusedDualRead, 2, 3, 8192, KS[4]),
            (Pattern::FusedDualDrop, 1, 3, 3072, KS[4]),
            (Pattern::FusedDualDrop, 4, 3, 3072, KS[4]),
            (Pattern::FusedDualDrop, 2, 3, 5632, KS[4]),
            (Pattern::FusedDualDrop, 2, 3, 8192, KS[4]),
        ] {
            check_parity(&mut rng, &s, &dev, case, tol);
        }
    }
    // Check BF16 1-pass cached vs 2-pass uncached exact match.
    let bf = base.clone().pinned(all_pins(BF16_FORM));
    let mut vals = Vec::new();
    for dim in [3072usize, 4096usize] {
        let g = build_graph(1, 2, dim as u64, Pattern::FusedKeepStreams);
        let wt = [(2, 0.0), (2, 0.0), (2, 100.0), (dim, 1.0), (dim, 1.0)]
            .map(|(n, v)| Tensor::f32(vec![n], vec![v; n]));
        let mut sv = vec![1.0f32; dim];
        sv.extend(vec![-1.0f32; dim]);
        let ins = [
            Tensor::f32(vec![1, 2, dim], sv),
            Tensor::f32(vec![1, dim], vec![1.0 / 256.0; dim]),
        ];
        let out = exec_metal(&g, &bf, &s, &wt, &ins, KS[3]);
        vals.push(to_f32(&out[0])[0]);
    }
    assert!((vals[0] - 0.5254).abs() < 1e-2, "first={}", vals[0]);
    assert_eq!(vals[0], vals[1], "1-pass vs 2-pass mismatch: {vals:?}");
    // Check overflow-safe RMSNorm and solo-vs-batched invariance.
    let f32d = base.pinned(all_pins(F32_FORM));
    let wt_hi = weights(&mut rng, 3, 128, [0.5, 1.0]);
    let ins_hi = [
        rng.scaled(&[2, 3, 128], false, 1e20),
        rng.scaled(&[2, 128], false, 1e20),
    ];
    let wt_b = weights(&mut rng, 3, 3072, [0.8, 0.5]);
    let ins8 = [
        rng.scaled(&[8, 3, 3072], false, 0.5),
        rng.scaled(&[8, 3072], false, 0.5),
    ];
    let ins1 = head_rows(&ins8, 1);
    for (pat, k, n) in [
        (Pattern::FusedKeepStreams, KS[3], 1),
        (Pattern::FusedDualRead, KS[4], 3),
    ] {
        let got_hi = exec_metal(&build_graph(2, 3, 128, pat), &f32d, &s, &wt_hi, &ins_hi, k);
        for out in &got_hi[..n] {
            assert!(to_f32(out).iter().all(|v| v.is_finite()));
        }
        let o1 = exec_metal(&build_graph(1, 3, 3072, pat), &bf, &s, &wt_b, &ins1, k);
        let o8 = exec_metal(&build_graph(8, 3, 3072, pat), &bf, &s, &wt_b, &ins8, k);
        for (a, b) in o1.iter().zip(&o8).take(n) {
            let av = to_f32(a);
            assert_eq!(max_abs_diff(&av, &to_f32(b)[..av.len()]), 0.0);
        }
    }
}
