//! CPU parity and lowering tests for Metal RoPE kernels.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{HeadDim, Heads, Rows};
use tessera_graph::{DType, Dim, Graph, Pairs, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Backend, Device, Limits, Pins, Platform, Settings, explain, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Weights, declare};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

#[derive(Weights)]
struct NormW {
    #[shape(HeadDim)]
    w: Norm,
}

fn norm_rope_graph(
    max_rows: u64,
    heads: usize,
    dim: usize,
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    wrap_out: bool,
) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads as u64),
        Dim::fixed(HeadDim, dim as u64),
    ]);
    let w: Option<NormW> = weighted.then(|| declare(&model));
    let [x, pos] = model.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let src = x.act(Act::Silu);
    let normed = match &w {
        Some(nw) => src.rms_norm(&nw.w, 1e-6),
        None => src.rms(1e-6),
    };
    let rotated = match turned {
        None => normed.rope(&pos, 1_000_000.0, pairs),
        Some(t) => normed.rope_part(&pos, 1_000_000.0, pairs, t),
    };
    let out = if wrap_out {
        rotated.act(Act::Silu)
    } else {
        rotated
    };
    model.finish([(Role::Logits, &out)])
}

#[test]
fn rope_metal_matches_cpu() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut noise = Noise(83);
    type Case = (
        usize,
        usize,
        usize,
        Option<u32>,
        Pairs,
        &'static dyn Stored,
        f32,
    );
    let cases: &[Case] = &[
        (1, 32, 128, None, Pairs::Halves, F32_FORM, 5e-4),
        (1, 32, 256, Some(32), Pairs::Halves, F32_FORM, 5e-4),
        (4, 16, 128, None, Pairs::Adjacent, F32_FORM, 5e-4),
        (33, 24, 64, Some(16), Pairs::Adjacent, F32_FORM, 1e-3),
        (16, 32, 256, Some(32), Pairs::Halves, BF16_FORM, 2e-2),
        (4, 8, 128, None, Pairs::Adjacent, BF16_FORM, 2e-2),
    ];

    for &(rows, heads, dim, turned, pairs, form, tol) in cases {
        let model = Model::new(vec![
            Dim::bounded(Rows, 128),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(HeadDim, dim as u64),
        ]);
        let [x, pos] = model.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
                },
                Port {
                    role: Role::Positions,
                    ty: TensorType::new([Rows], DType::U32),
                },
            ],
        );
        let src = if form.name() == "f32" {
            x
        } else {
            x.act(Act::Silu)
        };
        let rotated = match turned {
            None => src.rope(&pos, 10_000.0, pairs),
            Some(t) => src.rope_part(&pos, 10_000.0, pairs, t),
        };
        let out = if form.name() == "f32" {
            rotated
        } else {
            rotated.act(Act::Silu)
        };
        let g = model.finish([(Role::Logits, &out)]);

        let x_raw: Vec<f32> = (0..rows * heads * dim).map(|_| noise.draw()).collect();
        let x_in = Tensor::f32(vec![rows, heads, dim], form.roundtrip(&x_raw));
        let pos_vals: Vec<u32> = (0..rows).map(|r| (r as u32) * 13 + 5).collect();
        let pos_in = Tensor::u32(vec![rows], pos_vals);
        let want = run(&g, &[], 0, &[x_in.clone(), pos_in.clone()]).unwrap();

        let mut pins = Pins::default();
        if form.name() != "f32" {
            pins = pins.activations(form);
        }
        let device = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let want_name = form.suffixed(if pairs == Pairs::Adjacent {
            "rope_metal_adj"
        } else {
            "rope_metal"
        });
        assert!(
            names.contains(&want_name),
            "expected {want_name} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x_in.view(), pos_in.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < tol,
            "r={rows} h={heads} d={dim} {pairs:?} {turned:?} {}: diff={diff:e}",
            form.name()
        );
    }
}

struct NormCase {
    rows: usize,
    heads: usize,
    dim: usize,
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    act: &'static dyn Stored,
    weight: &'static dyn Stored,
    tol: f32,
}

fn norm_case(
    [rows, heads, dim]: [usize; 3],
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    forms: [&'static dyn Stored; 2],
    tol: f32,
) -> NormCase {
    NormCase {
        rows,
        heads,
        dim,
        turned,
        pairs,
        weighted,
        act: forms[0],
        weight: forms[1],
        tol,
    }
}

#[test]
fn norm_rope_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut noise = Noise(197);
    let cases = [
        norm_case(
            [1, 16, 128],
            None,
            Pairs::Halves,
            true,
            [F32_FORM, BF16_FORM],
            5e-4,
        ),
        norm_case(
            [32, 16, 128],
            None,
            Pairs::Halves,
            true,
            [BF16_FORM, BF16_FORM],
            2e-2,
        ),
        norm_case(
            [16, 8, 256],
            Some(32),
            Pairs::Halves,
            true,
            [F32_FORM, BF16_FORM],
            1e-3,
        ),
        norm_case(
            [4, 1, 256],
            None,
            Pairs::Halves,
            false,
            [F32_FORM, F32_FORM],
            5e-4,
        ),
        norm_case(
            [17, 6, 128],
            Some(40),
            Pairs::Adjacent,
            true,
            [F32_FORM, F32_FORM],
            1e-3,
        ),
        norm_case(
            [3, 2, 640],
            Some(64),
            Pairs::Halves,
            true,
            [F32_FORM, F32_FORM],
            1e-3,
        ),
    ];

    for c in &cases {
        let g = norm_rope_graph(
            128,
            c.heads,
            c.dim,
            c.turned,
            c.pairs,
            c.weighted,
            c.act.name() != "f32",
        );
        let x_raw: Vec<f32> = (0..c.rows * c.heads * c.dim)
            .map(|_| noise.draw())
            .collect();
        let x_in = Tensor::f32(vec![c.rows, c.heads, c.dim], c.act.roundtrip(&x_raw));
        let pos_vals: Vec<u32> = (0..c.rows).map(|r| (r as u32) * 17 + 3).collect();
        let pos_in = Tensor::u32(vec![c.rows], pos_vals);
        let weights: Vec<Tensor> = if c.weighted {
            let w_raw: Vec<f32> = (0..c.dim).map(|_| 0.5 + noise.draw()).collect();
            vec![Tensor::f32(vec![c.dim], c.weight.roundtrip(&w_raw))]
        } else {
            Vec::new()
        };
        let want = run(&g, &weights, 0, &[x_in.clone(), pos_in.clone()]).unwrap();

        let mut pins = Pins::all(c.weight);
        if c.act.name() != "f32" {
            pins = pins.activations(c.act);
        }
        let mut device = Device::guess(&settings).pinned(pins);
        if c.dim > 512 {
            device = device.favoring("norm_rope_metal");
        }
        let plan = lower(&g, 0, &[(Rows, c.rows as u64)], &device).unwrap();
        let base = match (c.weighted, c.pairs) {
            (true, Pairs::Halves) => "norm_rope_metal",
            (true, Pairs::Adjacent) => "norm_rope_metal_adj",
            (false, Pairs::Halves) => "rms_rope_metal",
            (false, Pairs::Adjacent) => "rms_rope_metal_adj",
        };
        let want_name = c.act.suffixed(base);
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&want_name),
            "expected {want_name} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        for (at, wt) in weights.iter().enumerate() {
            runner.load(at as u32, wt.view()).unwrap();
        }
        let got = runner.run(&[x_in.view(), pos_in.view()]).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            diff < c.tol,
            "r={} h={} d={} {:?} {:?} w={}: diff={diff:e}",
            c.rows,
            c.heads,
            c.dim,
            c.pairs,
            c.turned,
            c.weighted
        );
    }
}

#[test]
fn norm_rope_fast_path() {
    let mut metal = Platform {
        backend: "metal".into(),
        arch: "apple8".into(),
        name: "Apple M2 Max".into(),
        units: 38,
        bandwidth: 400e9,
        ..Platform::assumed(Limits::assumed())
    };
    metal.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(metal)
        .pinned(Pins::all(BF16_FORM));
    for heads in [8usize, 16] {
        let g = norm_rope_graph(2048, heads, 128, None, Pairs::Halves, true, false);
        for rows in [1u64, 4, 2048] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "norm_rope_metal"),
                "heads={heads} rows={rows}: {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let report = explain(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(
                !report.has_fallbacks(),
                "heads={heads} rows={rows}: {}",
                report.format(10)
            );
        }
    }
    let g = tessera_testkit::freeze_local_rows(
        norm_rope_graph(2048, 8, 128, None, Pairs::Halves, true, false),
        16,
    );
    for (spec, want) in [
        ("norm_rope_metal:warps=8,rows=32,chip=apple8", 256),
        ("norm_rope_metal:warps=8,rows=16,chip=apple8", 128),
    ] {
        let mut d = dev.clone();
        d.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Rows, 32)], &d).unwrap();
        let s = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "norm_rope_metal")
            .unwrap();
        assert_eq!(s.kernel.needs().group_threads, want, "{spec}");
    }
}
