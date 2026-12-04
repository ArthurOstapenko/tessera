//! Lowering and CUDA parity tests for fused GDN decay/rate GEMV.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Limits, Pins, Platform, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linear, Model, PathSeg, Vector, Weights};

fn build_graph(n: u64, k: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let ports = [Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![DimExpr::from(Rows), DimExpr::from(k)], DType::F32),
    }];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let wa = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("a".into())],
        &[k.into(), n.into()],
    );
    let wb = Linear::declare(
        &m,
        &mut vec![PathSeg::Field("b".into())],
        &[k.into(), n.into()],
    );
    let dt_bias = Vector::declare(&m, &mut vec![PathSeg::Field("dt_bias".into())], &[n.into()]);
    let a_log = Vector::declare(&m, &mut vec![PathSeg::Field("a_log".into())], &[n.into()]);
    let decay = x
        .matmul(&wa)
        .add_vector(&dt_bias)
        .act(Act::Softplus)
        .mul(&a_log.stored().act(Act::Exp))
        .scale(-1.0);
    let rate = x.matmul(&wb).act(Act::Sigmoid);
    let out_d = decay.add(&decay);
    let out_r = rate.add(&rate);
    m.finish([(Role::Logits, &out_d), (Role::Logits, &out_r)])
}

fn lower_gab(
    g: &Graph,
    platform: &Platform,
    rows: u64,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    specs: &[&str],
) -> tessera_lower::Plan {
    let mut recipe = Recipe::default();
    for spec in specs {
        recipe
            .shape
            .parse(spec)
            .unwrap_or_else(|e| panic!("{spec}: {e}"));
    }
    let dev = Device::default()
        .on(platform.clone())
        .with(&recipe)
        .pinned(Pins::all(BF16_FORM).activations(act_form).outputs(out_form));
    lower(g, 0, &[(Rows, rows)], &dev).unwrap()
}

fn gab_entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } if s.rule == "cuda_gdn_ab" => Some(entry),
        _ => None,
    })
}

#[test]
fn gdn_ab_selection() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(Limits::assumed())
    };
    let g = build_graph(32, 2048);
    for rows in [1u64, 2, 4] {
        for (act, want) in [
            (F32_FORM, "cuda_gdn_ab_f32"),
            (BF16_FORM, "cuda_gdn_ab_bf16"),
        ] {
            let p = lower_gab(&g, &cuda, rows, act, F32_FORM, &[]);
            let got: Vec<_> = p
                .steps
                .iter()
                .map(|s| (s.rule, s.kernel.name(), s.kernel.entry()))
                .collect();
            assert_eq!(
                gab_entry(&p),
                Some(want),
                "rows={rows} act={} steps={got:?}",
                act.name()
            );
        }
    }
}

#[test]
fn gdn_ab_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (n, k) = (32usize, 2048usize);
    let g = build_graph(n as u64, k as u64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0x6D4A_B001);
    let pack_bf16 = |vals: &[f32], shape: Vec<usize>| {
        let raw = BF16_FORM.pack(vals);
        let t = Tensor::f32(shape, BF16_FORM.unpack_all(&raw));
        (raw, t)
    };
    let (wa_raw, wa_ref) = pack_bf16(
        &(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>(),
        vec![n, k],
    );
    let (wb_raw, wb_ref) = pack_bf16(
        &(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>(),
        vec![n, k],
    );
    let (dt_raw, dt_ref) = pack_bf16(
        &(0..n).map(|_| rng.draw() * 0.5).collect::<Vec<_>>(),
        vec![n],
    );
    let (al_raw, al_ref) = pack_bf16(
        &(0..n).map(|_| rng.draw() * 0.5 - 1.0).collect::<Vec<_>>(),
        vec![n],
    );
    let ref_w = [wa_ref, wb_ref, dt_ref, al_ref];

    for rows in [1usize, 4] {
        let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let x_bf16 = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)));
        let x_f32_t = Tensor::f32(vec![rows, k], x_f32);
        for act_form in [F32_FORM, BF16_FORM] {
            let x_in = if act_form.name() == "bf16" {
                x_bf16.clone()
            } else {
                x_f32_t.clone()
            };
            let want = run(&g, &ref_w, 0, std::slice::from_ref(&x_in)).unwrap();
            let views = [x_in.view()];
            for out_form in [F32_FORM, BF16_FORM] {
                for specs in [&[][..], &["cuda_gdn_ab:warps=2"][..]] {
                    let plan = lower_gab(&g, &plat, rows as u64, act_form, out_form, specs);
                    assert!(
                        gab_entry(&plan).is_some(),
                        "expected cuda_gdn_ab for rows={rows}"
                    );
                    let mut rt = open(plan, &settings).unwrap();
                    for (i, buf) in [&wa_raw, &wb_raw, &dt_raw, &al_raw].into_iter().enumerate() {
                        rt.load_weight(i as u32, &Weight::Packed(BF16_FORM, buf.clone()))
                            .unwrap();
                    }
                    let got_all = rt.run(&views).unwrap();
                    for (oi, (gt, wt)) in got_all.iter().zip(want.iter()).enumerate() {
                        let (got, fref) = (gt.floats().unwrap(), wt.floats().unwrap());
                        let diff = fref
                            .iter()
                            .zip(got.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let tol = if act_form.name() == "bf16" || out_form.name() == "bf16" {
                            4e-2
                        } else {
                            1e-4
                        };
                        let cos = cosine_f32(fref, got);
                        assert!(
                            diff < tol && cos > 0.9999,
                            "rows={rows} oi={oi} act={} out={} specs={specs:?}: diff={diff:.3e} cos={cos:.7}",
                            act_form.name(),
                            out_form.name()
                        );
                    }
                }
            }
        }
    }
}
