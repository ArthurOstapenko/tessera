//! Verifies native Metal half-MMA FlashAttention-2 over packed sequences.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;

use tessera_graph::DimName::{HeadDim, Heads, KvHeads, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::{Backend, Device, Limits, Pick, Pins, Platform, Settings, View, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn packed_graph(causal: bool, [heads, kv_heads, width]: [u64; 3], max_rows: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let q_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![Rows.into(), Heads.into(), HeadDim.into()], DType::F32),
    };
    let kv_port = || Port {
        role: Role::Tokens,
        ty: TensorType::new(
            vec![Rows.into(), KvHeads.into(), HeadDim.into()],
            DType::F32,
        ),
    };
    let b_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![Rows.into(), 2u64.into()], DType::U32),
    };
    let [q, k, v, b] = m.entry(EntryKind::Forward, [q_port, kv_port(), kv_port(), b_port]);
    let scale = 1.0f32 / (width as f32).sqrt();
    let out = m.attend_packed(causal, scale, [&q, &k, &v], &b);
    m.finish([(Role::Logits, &out)])
}

fn metal_settings() -> Option<Settings> {
    runs()
        .into_iter()
        .find(|s| matches!(s.backend, Pick::Gpu(Backend::Metal)))
}

fn fill(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    Tensor::f32(shape, (0..len).map(|_| draws.draw()).collect())
}

fn make_bounds(segs: &[(u32, u32, usize)]) -> Vec<u32> {
    let mut out = Vec::new();
    for &(from, to, count) in segs {
        for _ in 0..count {
            out.push(from);
            out.push(to);
        }
    }
    out
}

type Seg = (u32, u32, usize);
type Case = (u64, u64, u64, &'static [Seg]);

#[test]
fn packed_metal_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(42);
    let cases: [Case; 5] = [
        (4, 4, 64, &[(0, 97, 97)]),
        (4, 2, 72, &[(0, 35, 35), (35, 110, 75), (110, 141, 31)]),
        (4, 2, 80, &[(0, 64, 64), (64, 130, 66)]),
        (6, 2, 96, &[(0, 17, 17), (17, 73, 56)]),
        (4, 1, 128, &[(0, 70, 70)]),
    ];
    for &(heads, kv_heads, width, segs) in &cases {
        let rows: usize = segs.iter().map(|s| s.2).sum();
        for causal in [false, true] {
            let g = packed_graph(causal, [heads, kv_heads, width], rows as u64);
            let inputs = [
                fill(vec![rows, heads as usize, width as usize], &mut draws),
                fill(vec![rows, kv_heads as usize, width as usize], &mut draws),
                fill(vec![rows, kv_heads as usize, width as usize], &mut draws),
                Tensor::u32(vec![rows, 2], make_bounds(segs)),
            ];
            let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
            let device = Device::guess(&settings);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == "packed_metal"),
                "expected packed_metal for d={width} causal={causal}"
            );
            let mut exec = open(plan, &settings).unwrap();
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = exec.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(
                diff < 4e-3,
                "d={width} causal={causal} rows={rows}: diff={diff}"
            );
        }
    }
}

#[test]
fn packed_metal_edge_bounds() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(99);
    // Degenerate empty, reversed, clamped, and tiny single-row segments.
    let segs: &[(u32, u32, usize)] = &[
        (0, 0, 3),
        (10, 5, 2),
        (5, 25, 20),
        (25, 999, 45),
        (70, 70, 5),
    ];
    let rows: usize = segs.iter().map(|s| s.2).sum();
    for causal in [false, true] {
        let g = packed_graph(causal, [4, 2, 72], rows as u64);
        let inputs = [
            fill(vec![rows, 4, 72], &mut draws),
            fill(vec![rows, 2, 72], &mut draws),
            fill(vec![rows, 2, 72], &mut draws),
            Tensor::u32(vec![rows, 2], make_bounds(segs)),
        ];
        let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
        let forms: [(Option<&'static dyn Load>, f32); 2] = [(None, 4e-3), (Some(BF16_FORM), 2e-2)];
        for (kv_form, tol) in forms {
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            let device = Device::guess(&settings).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
            assert!(plan.steps.iter().any(|s| s.kernel.name() == "packed_metal"));
            let mut exec = open(plan, &settings).unwrap();
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = exec.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
            assert!(
                diff < tol,
                "edge causal={causal} form={:?}: diff={diff}",
                kv_form.map(<dyn Load>::name)
            );
        }
    }
    // Single-row edge case (`rows = 1`, `D = 72`).
    let g1 = packed_graph(false, [2, 2, 72], 1);
    let in1 = [
        fill(vec![1, 2, 72], &mut draws),
        fill(vec![1, 2, 72], &mut draws),
        fill(vec![1, 2, 72], &mut draws),
        Tensor::u32(vec![1, 2], vec![0, 1]),
    ];
    let want1 = run(&g1, &[], 0, &in1).unwrap().remove(0);
    let plan1 = lower(&g1, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    assert!(
        plan1
            .steps
            .iter()
            .any(|s| s.kernel.name() == "packed_metal")
    );
    let mut exec1 = open(plan1, &settings).unwrap();
    let views1: Vec<View> = in1.iter().map(Tensor::view).collect();
    let got1 = exec1.run(&views1).unwrap().remove(0);
    assert!(max_abs_diff(got1.floats().unwrap(), want1.floats().unwrap()) < 3e-3);
}

#[test]
fn packed_metal_routes() {
    let dev = Device::guess(&host()).on(Platform {
        backend: "metal".into(),
        arch: "applegpu_g14s".into(),
        name: "Apple M2 Max".into(),
        units: 38,
        bandwidth: 400e9,
        ..Platform::assumed(Limits::assumed())
    });
    for width in [64u64, 72, 80, 96, 128] {
        for causal in [false, true] {
            let g = packed_graph(causal, [16, 16, width], 256);
            let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
            let kind = if causal { "causal" } else { "full" };
            let want_entry = format!("pm_{kind}_{width}_f32");
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == "packed_metal"
                    && s.kernel.source().entry() == want_entry),
                "expected {want_entry} for width={width} causal={causal}"
            );
        }
    }
    // Unsupported head widths fall back cleanly without matching packed_metal.
    let g48 = packed_graph(false, [8, 8, 48], 128);
    let plan48 = lower(&g48, 0, &[(Rows, 64)], &dev).unwrap();
    assert!(
        plan48
            .steps
            .iter()
            .all(|s| s.kernel.name() != "packed_metal")
    );
}
