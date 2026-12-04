//! Lowering and CUDA parity tests for multi-output BF16 decode GEMV.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linear, Model, PathSeg, Weights};

#[derive(Clone, Copy)]
enum Epi {
    Plain,
    Silu(f32),
    Sig(f32, f32),
}

type Spec = (u64, Epi);

fn build_graph(k: u64, specs: &[Spec]) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ports = [Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::from(k)], DType::F32),
    }];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let mut outs = Vec::with_capacity(specs.len());
    for (idx, &(n, epi)) in specs.iter().enumerate() {
        let mut path = vec![PathSeg::Field(format!("w{idx}"))];
        let w = Linear::declare(&m, &mut path, &[k.into(), n.into()]);
        let t = x.matmul(&w);
        let t = match epi {
            Epi::Plain => t,
            Epi::Silu(a) => t.scale(a).act(Act::Silu),
            Epi::Sig(a, b) => t.scale(a).act(Act::Sigmoid).scale(b),
        };
        outs.push(t);
    }
    let d: Vec<_> = outs.iter().map(|t| t.add(t)).collect();
    match d.as_slice() {
        [a] => m.finish([(Role::Logits, a)]),
        [a, b] => m.finish([(Role::Logits, a), (Role::Logits, b)]),
        [a, b, c] => m.finish([(Role::Logits, a), (Role::Logits, b), (Role::Logits, c)]),
        [a, b, c, e] => m.finish([
            (Role::Logits, a),
            (Role::Logits, b),
            (Role::Logits, c),
            (Role::Logits, e),
        ]),
        _ => panic!("expected 1..=4 outputs"),
    }
}

fn build_swiglu_graph(k: u64, n: u64, flip: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ports = [Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::from(k)], DType::F32),
    }];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let mut gp = vec![PathSeg::Field("wg".into())];
    let mut up = vec![PathSeg::Field("wu".into())];
    let wg = Linear::declare(&m, &mut gp, &[k.into(), n.into()]);
    let wu = Linear::declare(&m, &mut up, &[k.into(), n.into()]);
    let g = x.matmul(&wg).act(Act::Silu);
    let u = x.matmul(&wu);
    let y = if flip { u.mul(&g) } else { g.mul(&u) };
    m.finish([(Role::Logits, &y)])
}

fn lower_multi(
    g: &Graph,
    platform: &Platform,
    rows: u64,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    specs: &[&str],
) -> tessera_lower::Plan {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap_or_else(|e| panic!("{spec}: {e}"));
    }
    let recipe = Recipe {
        shape: knobs,
        ..Recipe::default()
    };
    let pins = Pins::all(BF16_FORM).activations(act_form).outputs(out_form);
    let dev = Device::default()
        .on(platform.clone())
        .with(&recipe)
        .pinned(pins);
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

fn multi_entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } if s.rule == "cuda_bf16_multi" => Some(entry),
        _ => None,
    })
}

#[test]
fn bf16_multi_selection() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(Limits::assumed())
    };
    type SelCase<'a> = (u64, u64, &'a [Spec], &'static dyn Stored, &'a str);
    let cases: &[SelCase<'_>] = &[
        (
            1,
            8192,
            &[(4, Epi::Sig(0.25, 2.0)), (256, Epi::Silu(0.25))],
            F32_FORM,
            "bm_narrow_f32",
        ),
        (
            1,
            2048,
            &[(2048, Epi::Plain), (2048, Epi::Plain), (4096, Epi::Plain)],
            F32_FORM,
            "bm_wide_f32",
        ),
        (
            1,
            2048,
            &[
                (512, Epi::Plain),
                (512, Epi::Plain),
                (256, Epi::Plain),
                (32, Epi::Sig(1.0, 1.0)),
            ],
            BF16_FORM,
            "bm_wide_bf16",
        ),
        (2, 2048, &[(512, Epi::Plain)], F32_FORM, "bm_narrow_f32"),
        (2, 512, &[(2048, Epi::Plain)], F32_FORM, "bm_wide_f32"),
        (4, 2048, &[(640, Epi::Plain)], F32_FORM, "bm_wide_f32"),
        (
            4,
            2048,
            &[(2048, Epi::Plain), (2048, Epi::Plain), (4096, Epi::Plain)],
            F32_FORM,
            "bm_wide_f32",
        ),
        (
            4,
            8192,
            &[(4, Epi::Sig(0.25, 2.0)), (256, Epi::Silu(0.25))],
            F32_FORM,
            "bm_narrow_f32",
        ),
    ];
    for &(rows, k, specs, act, want) in cases {
        let g = build_graph(k, specs);
        let p = lower_multi(&g, &cuda, rows, act, F32_FORM, &[]);
        let got: Vec<_> = p
            .steps
            .iter()
            .map(|s| (s.rule, s.kernel.name(), s.kernel.entry()))
            .collect();
        assert_eq!(
            multi_entry(&p),
            Some(want),
            "rows={rows} k={k} outs={} steps={got:?}",
            specs.len()
        );
    }
    for &(rows, k, n, flip, act, want) in &[
        (2, 2048, 512, false, F32_FORM, "bm_swiglu_f32"),
        (4, 2048, 512, true, BF16_FORM, "bm_swiglu_bf16"),
    ] {
        let g = build_swiglu_graph(k, n, flip);
        let p = lower_multi(&g, &cuda, rows, act, F32_FORM, &[]);
        let got: Vec<_> = p
            .steps
            .iter()
            .map(|s| (s.rule, s.kernel.name(), s.kernel.entry()))
            .collect();
        assert_eq!(
            multi_entry(&p),
            Some(want),
            "swiglu rows={rows} k={k} n={n} flip={flip} steps={got:?}"
        );
    }
}

#[test]
fn bf16_multi_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &build_graph(256, &[(64, Epi::Plain), (64, Epi::Plain)]),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0xBF16_4001);
    let mut check = |g: &Graph,
                     rows: u64,
                     k: u64,
                     ns: &[u64],
                     knobs: &[&str],
                     prefix: Option<&str>| {
        let x_f32: Vec<f32> = (0..(rows * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let x_bf16 = Tensor::f32(
            vec![rows as usize, k as usize],
            BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)),
        );
        let x_f32_t = Tensor::f32(vec![rows as usize, k as usize], x_f32);
        let mut raw_w = Vec::with_capacity(ns.len());
        let mut ref_w = Vec::with_capacity(ns.len());
        for &n in ns {
            let vals: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.25).collect();
            let packed = BF16_FORM.pack(&vals);
            ref_w.push(Tensor::f32(
                vec![n as usize, k as usize],
                BF16_FORM.unpack_all(&packed),
            ));
            raw_w.push(packed);
        }
        for act_form in [F32_FORM, BF16_FORM] {
            let x_in = if act_form.name() == "bf16" {
                x_bf16.clone()
            } else {
                x_f32_t.clone()
            };
            let want = run(g, &ref_w, 0, std::slice::from_ref(&x_in)).unwrap();
            let views = [x_in.view()];
            for out_form in [F32_FORM, BF16_FORM] {
                let plan = lower_multi(g, &plat, rows, act_form, out_form, knobs);
                let got_entry = multi_entry(&plan);
                if let Some(p) = prefix {
                    assert!(
                        got_entry.is_some_and(|e| e.starts_with(p)),
                        "expected {p}* for rows={rows} k={k}, got {got_entry:?}"
                    );
                } else {
                    assert!(
                        got_entry.is_some(),
                        "expected cuda_bf16_multi for rows={rows} k={k} outs={}",
                        ns.len()
                    );
                }
                let mut rt = open(plan, &settings).unwrap();
                for (i, buf) in raw_w.iter().enumerate() {
                    rt.load_weight(i as u32, &Weight::Packed(BF16_FORM, buf.clone()))
                        .unwrap();
                }
                let got_all = rt.run(&views).unwrap();
                for (oi, (gt, wt)) in got_all.iter().zip(want.iter()).enumerate() {
                    let got = gt.floats().unwrap();
                    let fref = wt.floats().unwrap();
                    let diff: f32 = fref
                        .iter()
                        .zip(got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    let peak: f32 = fref.iter().map(|v| v.abs()).fold(1.0, f32::max);
                    let tol = if out_form.name() == "bf16" {
                        4e-2_f32.max(peak * 1e-2)
                    } else if act_form.name() == "bf16" {
                        4e-2
                    } else {
                        1e-4
                    };
                    let cos = cosine_f32(fref, got);
                    assert!(
                        diff < tol && cos > 0.9999,
                        "parity rows={rows} k={k} outs={} oi={oi} act={} out={}: diff={diff:.3e} cos={cos:.7}",
                        ns.len(),
                        act_form.name(),
                        out_form.name()
                    );
                }
            }
        }
    };

    let cases: &[(u64, u64, &[Spec], &[&str])] = &[
        (
            1,
            1024,
            &[(4, Epi::Sig(0.25, 2.0)), (256, Epi::Silu(0.25))],
            &[],
        ),
        (
            1,
            1024,
            &[(1, Epi::Sig(1.0, 1.0)), (256, Epi::Plain)],
            &["cuda_bf16_multi:narrow_warps=2"],
        ),
        (
            1,
            512,
            &[(320, Epi::Plain), (256, Epi::Plain), (512, Epi::Plain)],
            &[],
        ),
        (
            1,
            256,
            &[
                (257, Epi::Plain),
                (131, Epi::Silu(0.5)),
                (200, Epi::Sig(0.25, 2.0)),
                (33, Epi::Plain),
            ],
            &["cuda_bf16_multi:warps=4"],
        ),
        (
            4,
            1024,
            &[(4, Epi::Sig(0.25, 2.0)), (256, Epi::Silu(0.25))],
            &[],
        ),
        (4, 512, &[(640, Epi::Plain)], &[]),
        (2, 512, &[(320, Epi::Plain), (256, Epi::Silu(1.0))], &[]),
    ];
    for &(rows, k, specs, knobs) in cases {
        let g = build_graph(k, specs);
        let ns: Vec<u64> = specs.iter().map(|&(n, _)| n).collect();
        check(&g, rows, k, &ns, knobs, None);
    }
    for &(rows, k, n, flip) in &[(2, 2048, 512, false), (4, 520, 257, true)] {
        let g = build_swiglu_graph(k, n, flip);
        check(&g, rows, k, &[n, n], &[], Some("bm_swiglu_"));
    }
}
