//! Lowering and CUDA parity tests for BF16 picked decode kernels.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linears, Model, PathSeg, Weights};

const EXPS: usize = 8;
const TOPK: usize = 4;

fn build_graph(fused: bool, n: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Experts, EXPS as u64),
        Dim::fixed(TopK, TOPK as u64),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w_shape = [Experts.into(), Hidden.into(), Ffn.into()];
    let wg = Linears::declare(&m, &mut vec![PathSeg::Field("gate".into())], &w_shape);
    let wu = fused.then(|| Linears::declare(&m, &mut vec![PathSeg::Field("up".into())], &w_shape));
    let ports = [
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        },
        Port {
            role: Role::Picks,
            ty: TensorType::new([Rows, TopK], DType::U32),
        },
    ];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let gate = x.matmul_rows(&m.pick(&wg, &ins[1]));
    let out = match wu {
        Some(up_w) => gate
            .act(Act::Silu)
            .mul(&x.matmul_rows(&m.pick(&up_w, &ins[1]))),
        None => gate,
    };
    m.finish([(Role::Logits, &out)])
}

fn dev_for(
    platform: Platform,
    act_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    specs: &[&str],
) -> Device {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec).unwrap_or_else(|e| panic!("{spec}: {e}"));
    }
    let recipe = Recipe {
        shape: knobs,
        ..Recipe::default()
    };
    let pins = Pins::all(BF16_FORM).activations(act_form).outputs(out_form);
    Device::default().on(platform).with(&recipe).pinned(pins)
}

fn rule_entry(plan: &tessera_lower::Plan) -> Option<(&'static str, &'static str)> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == "cuda_picked_bf16" => Some((s.rule, entry)),
            _ => None,
        })
}

#[test]
fn picked_bf16_selection() {
    let cuda = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(Limits::assumed())
    };
    for (fused, want) in [
        (false, "cuda_picked_bf16_dec"),
        (true, "cuda_picked_bf16_gu"),
    ] {
        let g = build_graph(fused, 512, 2048);
        let dev = dev_for(cuda.clone(), F32_FORM, F32_FORM, &[]);
        let p = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(rule_entry(&p), Some(("cuda_picked_bf16", want)));
    }
    let unaligned = build_graph(false, 64, 12);
    let dev = dev_for(cuda, F32_FORM, F32_FORM, &[]);
    let p = lower(&unaligned, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(rule_entry(&p), None);
}

#[test]
fn picked_bf16_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (n, k, rows) = (133usize, 264usize, 3usize);
    let probe = lower(
        &build_graph(false, n as u64, k as u64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0xBF16_D3C0);
    let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
    let x_bf16_raw = BF16_FORM.pack(&x_f32);
    let x_bf16_ref = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&x_bf16_raw));
    let x_f32_t = Tensor::f32(vec![rows, k], x_f32);
    let ids = Tensor::u32(vec![rows, TOPK], vec![0, 3, 7, 1, 2, 5, 4, 6, 7, 0, 2, 3]);

    let wg_f32: Vec<f32> = (0..EXPS * n * k).map(|_| rng.draw() * 0.25).collect();
    let wg_raw = BF16_FORM.pack(&wg_f32);
    let wg_ref = Tensor::f32(vec![EXPS, n, k], BF16_FORM.unpack_all(&wg_raw));
    let wu_f32: Vec<f32> = (0..EXPS * n * k).map(|_| rng.draw() * 0.25).collect();
    let wu_raw = BF16_FORM.pack(&wu_f32);
    let wu_ref = Tensor::f32(vec![EXPS, n, k], BF16_FORM.unpack_all(&wu_raw));

    for fused in [false, true] {
        let g = build_graph(fused, n as u64, k as u64);
        let ref_w = if fused {
            vec![wg_ref.clone(), wu_ref.clone()]
        } else {
            vec![wg_ref.clone()]
        };
        let want_entry = if fused {
            "cuda_picked_bf16_gu"
        } else {
            "cuda_picked_bf16_dec"
        };
        for act_form in [F32_FORM, BF16_FORM] {
            let x_in = if act_form.name() == "bf16" {
                x_bf16_ref.clone()
            } else {
                x_f32_t.clone()
            };
            let want = run(&g, &ref_w, 0, &[x_in.clone(), ids.clone()]).unwrap();
            let ins = [x_in, ids.clone()];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            for out_form in [F32_FORM, BF16_FORM] {
                for specs in [
                    &[][..],
                    &["cuda_picked_bf16:rn=2", "cuda_picked_bf16:warps=2"][..],
                ] {
                    let dev = dev_for(plat.clone(), act_form, out_form, specs);
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    assert_eq!(rule_entry(&plan), Some(("cuda_picked_bf16", want_entry)));
                    let mut runner = open(plan, &settings).unwrap();
                    runner
                        .load_weight(0, &Weight::Packed(BF16_FORM, wg_raw.clone()))
                        .unwrap();
                    if fused {
                        runner
                            .load_weight(1, &Weight::Packed(BF16_FORM, wu_raw.clone()))
                            .unwrap();
                    }
                    let y = runner.run(&views).unwrap().remove(0);
                    let got = y.floats().unwrap();
                    let fref = want[0].floats().unwrap();
                    let max_diff = got
                        .iter()
                        .zip(fref.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let tol = if out_form.name() == "bf16" {
                        2e-2
                    } else {
                        1e-4
                    };
                    let cos = cosine_f32(got, fref);
                    assert!(
                        max_diff < tol && cos > 0.9999,
                        "fused={fused} act={} out={} specs={specs:?}: max_diff={max_diff} cos={cos}",
                        act_form.name(),
                        out_form.name()
                    );
                }
            }
        }
    }
}
