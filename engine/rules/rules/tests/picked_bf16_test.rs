//! Lowering and CUDA parity tests for BF16/MXFP8 picked decode kernels.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_graph::{Act, DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Device, Knobs, Limits, Pins, Platform, Recipe, Source, Weight, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{Linears, Model, PathSeg, Weights};

const EXPS: usize = 8;
const TOPK: usize = 4;

fn build_graph(fused: bool, n: u64, k: u64) -> Graph {
    build_graph_exps(fused, EXPS as u64, TOPK as u64, n, k)
}

fn build_graph_exps(fused: bool, experts: u64, topk: u64, n: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Experts, experts),
        Dim::fixed(TopK, topk),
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

fn build_mix_graph(n: u64, k: u64) -> Graph {
    build_mix_graph_exps(EXPS as u64, TOPK as u64, n, k)
}

fn build_mix_graph_exps(experts: u64, topk: u64, n: u64, k: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Experts, experts),
        Dim::fixed(TopK, topk),
        Dim::fixed(Ffn, k),
        Dim::fixed(Hidden, n),
    ]);
    let w_shape = [Experts.into(), Ffn.into(), Hidden.into()];
    let wd = Linears::declare(&m, &mut vec![PathSeg::Field("down".into())], &w_shape);
    let port = |role, ty| Port { role, ty };
    let ports = [
        port(Role::Tokens, TensorType::new([Rows, TopK, Ffn], DType::F32)),
        port(Role::Picks, TensorType::new([Rows, TopK], DType::U32)),
        port(Role::Tokens, TensorType::new([Rows, TopK], DType::F32)),
    ];
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let x = ins[0].scale(1.0);
    let gates = ins[2].scale(1.0);
    let out = x.matmul_rows(&m.pick(&wd, &ins[1])).mix(1, &gates);
    m.finish([(Role::Logits, &out)])
}

fn dev_for(
    platform: Platform,
    w_form: &'static dyn Stored,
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
    let pins = Pins::all(w_form).activations(act_form).outputs(out_form);
    Device::default().on(platform).with(&recipe).pinned(pins)
}

fn assert_close(got: &[f32], fref: &[f32], tol: f32, tag: &str) {
    let max_diff = got
        .iter()
        .zip(fref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos = cosine_f32(got, fref);
    assert!(
        max_diff < tol && cos > 0.9999,
        "{tag}: max_diff={max_diff} cos={cos}"
    );
}

fn rule_entry(plan: &tessera_lower::Plan) -> Option<(&'static str, &'static str, bool)> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { text, entry, .. } if s.rule == "cuda_picked_bf16" => Some((
                s.rule,
                entry,
                text[Backend::Cuda].contains("PBF16_DEC_W_MXFP8 1"),
            )),
            _ => None,
        })
}

fn grouped_entry(plan: &tessera_lower::Plan) -> Option<(&'static str, bool)> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { text, entry, .. }
                if s.rule == "picked_bf16" && entry.starts_with("pbf16_") =>
            {
                Some((entry, text[Backend::Cuda].contains("PBF16_W_MXFP8 1")))
            }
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
        ..Platform::host(Limits {
            group_bytes: 49_152,
            ..Limits::assumed()
        })
    };
    let cuda_small_smem = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX 5090".into(),
        units: 170,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 16_384,
            ..Limits::assumed()
        })
    };
    let gb10 = Platform {
        backend: "cuda".into(),
        arch: "sm_121a".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        ..Platform::host(Limits {
            group_bytes: 49_152,
            ..Limits::assumed()
        })
    };
    let mxfp8 = named("mxfp8").unwrap();
    for (w_form, is_mx, bad_k) in [(BF16_FORM, false, 12u64), (mxfp8, true, 24u64)] {
        for (fused, want) in [
            (false, "cuda_picked_bf16_dec"),
            (true, "cuda_picked_bf16_gu"),
        ] {
            let g = build_graph(fused, 512, 2048);
            let dev = dev_for(cuda.clone(), w_form, F32_FORM, F32_FORM, &[]);
            let p = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(rule_entry(&p), Some(("cuda_picked_bf16", want, is_mx)));
        }
        let g_mix = build_mix_graph(2048, 512);
        let dev = dev_for(cuda.clone(), w_form, F32_FORM, F32_FORM, &[]);
        let p = lower(&g_mix, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(
            rule_entry(&p),
            Some(("cuda_picked_bf16", "cuda_picked_bf16_mix", is_mx))
        );
        let unaligned = build_graph(false, 64, bad_k);
        let dev = dev_for(cuda.clone(), w_form, F32_FORM, F32_FORM, &[]);
        let res = lower(&unaligned, 0, &[(Rows, 1)], &dev);
        if is_mx {
            assert!(res.is_err());
        } else {
            assert_eq!(rule_entry(&res.unwrap()), None);
        }

        // Batched grouped-eligible MoE yields to grouped Tensor-Core GEMM above max_rows.
        let g_big = build_graph(true, 512, 2048);
        let g_sparse = build_graph_exps(true, 256, 8, 512, 2048);
        let g_plain = build_graph_exps(false, 256, 8, 2048, 512);
        let g_mix_sparse = build_mix_graph_exps(256, 8, 2048, 512);
        for plat in [&cuda, &gb10] {
            for (g, rows, want_dec, fused) in [
                (&g_big, 16, "cuda_picked_bf16_gu", true),
                (&g_sparse, 8, "cuda_picked_bf16_gu", true),
                (&g_plain, 8, "cuda_picked_bf16_dec", false),
                (&g_mix_sparse, 8, "cuda_picked_bf16_dec", false),
            ] {
                let dev_cap = dev_for(plat.clone(), w_form, BF16_FORM, BF16_FORM, &[]);
                let p_yield = lower(g, 0, &[(Rows, rows)], &dev_cap).unwrap();
                assert_eq!(rule_entry(&p_yield), None);
                assert!(
                    matches!(
                        grouped_entry(&p_yield),
                        Some((e, mx))
                            if mx == is_mx
                                && (e == "pbf16_gemm_bf16_bf16"
                                    || (fused && e == "pbf16_gu_bf16_bf16"))
                    ),
                    "w={} plat={} got={:?}",
                    w_form.name(),
                    plat.arch,
                    grouped_entry(&p_yield)
                );

                // When grouped is disabled via min_rows or min_rows_per_expert, retain decode.
                for spec in [
                    "picked_bf16:min_rows=128",
                    "picked_bf16:min_rows_per_expert=16",
                ] {
                    let dev_dis = dev_for(plat.clone(), w_form, BF16_FORM, BF16_FORM, &[spec]);
                    let p_fb = lower(g, 0, &[(Rows, rows)], &dev_dis).unwrap();
                    assert_eq!(
                        rule_entry(&p_fb),
                        Some(("cuda_picked_bf16", want_dec, is_mx)),
                        "w={} spec={spec} plat={}",
                        w_form.name(),
                        plat.arch
                    );
                }
            }
        }

        // Explicit max_rows override retains decode on GB10 sparse MoE.
        let dev_hi = dev_for(
            gb10.clone(),
            w_form,
            BF16_FORM,
            BF16_FORM,
            &["cuda_picked_bf16:max_rows=128"],
        );
        let p_keep = lower(&g_sparse, 0, &[(Rows, 8)], &dev_hi).unwrap();
        assert_eq!(
            rule_entry(&p_keep),
            Some(("cuda_picked_bf16", "cuda_picked_bf16_gu", is_mx)),
            "override w={}",
            w_form.name()
        );
        let p_keep_mix = lower(&g_mix_sparse, 0, &[(Rows, 8)], &dev_hi).unwrap();
        assert_eq!(
            rule_entry(&p_keep_mix),
            Some(("cuda_picked_bf16", "cuda_picked_bf16_mix", is_mx)),
            "override mix w={}",
            w_form.name()
        );

        // Small shared memory retains decode instead of generic picked.
        let dev_small = dev_for(cuda_small_smem.clone(), w_form, BF16_FORM, BF16_FORM, &[]);
        let p_small = lower(&g_big, 0, &[(Rows, 16)], &dev_small).unwrap();
        assert_eq!(
            rule_entry(&p_small),
            Some(("cuda_picked_bf16", "cuda_picked_bf16_gu", is_mx))
        );

        // max_rows=0 disables cuda_picked_bf16 explicitly.
        let dev_zero = dev_for(
            cuda.clone(),
            w_form,
            BF16_FORM,
            BF16_FORM,
            &["cuda_picked_bf16:max_rows=0"],
        );
        let p_zero = lower(&g_big, 0, &[(Rows, 1)], &dev_zero).unwrap();
        assert_eq!(rule_entry(&p_zero), None);

        // Unaligned N (ineligible for grouped) retains decode.
        let g_odd = build_graph(false, 133, 2048);
        let dev_cap = dev_for(cuda.clone(), w_form, BF16_FORM, BF16_FORM, &[]);
        let p_odd = lower(&g_odd, 0, &[(Rows, 16)], &dev_cap).unwrap();
        assert_eq!(
            rule_entry(&p_odd),
            Some(("cuda_picked_bf16", "cuda_picked_bf16_dec", is_mx))
        );
    }
}

#[test]
fn picked_bf16_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let mxfp8 = named("mxfp8").unwrap();
    let (n, rows) = (133usize, 3usize);
    let probe = lower(
        &build_graph(false, n as u64, 288),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut rng = Noise(0xBF16_D3C0);
    let ids = Tensor::u32(vec![rows, TOPK], vec![0, 3, 7, 1, 2, 5, 4, 6, 7, 0, 2, 3]);
    let gt_f32: Vec<f32> = (0..rows * TOPK).map(|_| rng.draw() * 0.5 + 0.5).collect();
    let gt_bf16 = Tensor::f32(
        vec![rows, TOPK],
        BF16_FORM.unpack_all(&BF16_FORM.pack(&gt_f32)),
    );
    let gt_t = Tensor::f32(vec![rows, TOPK], gt_f32);

    for (w_form, is_mx, k) in [(BF16_FORM, false, 264usize), (mxfp8, true, 288usize)] {
        let x_f32: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
        let x_bf16_ref = Tensor::f32(vec![rows, k], BF16_FORM.unpack_all(&BF16_FORM.pack(&x_f32)));
        let x_f32_t = Tensor::f32(vec![rows, k], x_f32);

        let wg_f32: Vec<f32> = (0..EXPS * n * k).map(|_| rng.draw() * 0.25).collect();
        let wg_raw = w_form.pack(&wg_f32);
        let wg_ref = Tensor::f32(vec![EXPS, n, k], w_form.unpack_all(&wg_raw));
        let wu_f32: Vec<f32> = (0..EXPS * n * k).map(|_| rng.draw() * 0.25).collect();
        let wu_raw = w_form.pack(&wu_f32);
        let wu_ref = Tensor::f32(vec![EXPS, n, k], w_form.unpack_all(&wu_raw));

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
                        let dev = dev_for(plat.clone(), w_form, act_form, out_form, specs);
                        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                        assert_eq!(
                            rule_entry(&plan),
                            Some(("cuda_picked_bf16", want_entry, is_mx))
                        );
                        let mut runner = open(plan, &settings).unwrap();
                        runner
                            .load_weight(0, &Weight::Packed(w_form, wg_raw.clone()))
                            .unwrap();
                        if fused {
                            runner
                                .load_weight(1, &Weight::Packed(w_form, wu_raw.clone()))
                                .unwrap();
                        }
                        let y = runner.run(&views).unwrap().remove(0);
                        let tol = if out_form.name() == "bf16" {
                            2e-2
                        } else {
                            1e-4
                        };
                        let tag = format!(
                            "w={} fused={fused} act={} out={} specs={specs:?}",
                            w_form.name(),
                            act_form.name(),
                            out_form.name()
                        );
                        assert_close(y.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
                    }
                }
            }
        }

        // Verify fused down_proj + weighted mix across F32/BF16.
        let g_mix = build_mix_graph(n as u64, k as u64);
        let xm_f32: Vec<f32> = (0..rows * TOPK * k).map(|_| rng.draw() * 0.5).collect();
        let xm_bf16 = Tensor::f32(
            vec![rows, TOPK, k],
            BF16_FORM.unpack_all(&BF16_FORM.pack(&xm_f32)),
        );
        let xm_t = Tensor::f32(vec![rows, TOPK, k], xm_f32);
        for act_form in [F32_FORM, BF16_FORM] {
            let (x_in, g_in) = if act_form.name() == "bf16" {
                (xm_bf16.clone(), gt_bf16.clone())
            } else {
                (xm_t.clone(), gt_t.clone())
            };
            let want = run(
                &g_mix,
                std::slice::from_ref(&wg_ref),
                0,
                &[x_in.clone(), ids.clone(), g_in.clone()],
            )
            .unwrap();
            let ins = [x_in, ids.clone(), g_in];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            for out_form in [F32_FORM, BF16_FORM] {
                for specs in [
                    &[][..],
                    &["cuda_picked_bf16:rn=2", "cuda_picked_bf16:warps=2"][..],
                ] {
                    let dev = dev_for(plat.clone(), w_form, act_form, out_form, specs);
                    let plan = lower(&g_mix, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    assert_eq!(
                        rule_entry(&plan),
                        Some(("cuda_picked_bf16", "cuda_picked_bf16_mix", is_mx))
                    );
                    let mut runner = open(plan, &settings).unwrap();
                    runner
                        .load_weight(0, &Weight::Packed(w_form, wg_raw.clone()))
                        .unwrap();
                    let y = runner.run(&views).unwrap().remove(0);
                    let tol = if out_form.name() == "bf16" {
                        4e-2
                    } else {
                        2e-4
                    };
                    let tag = format!(
                        "w={} mix act={} out={} specs={specs:?}",
                        w_form.name(),
                        act_form.name(),
                        out_form.name()
                    );
                    assert_close(y.floats().unwrap(), want[0].floats().unwrap(), tol, &tag);
                }
            }
        }
    }
}

#[test]
fn picked_bf16_evict_knob() {
    let mut cuda = Platform::host(Limits {
        group_bytes: 49_152,
        ..Limits::assumed()
    });
    cuda.backend = "cuda".into();
    cuda.arch = "sm_120".into();
    cuda.name = "NVIDIA RTX 5090".into();
    cuda.units = 170;
    cuda.bandwidth = 1792e9;
    let g = build_graph(true, 512, 2048);
    let mxfp8 = named("mxfp8").unwrap();
    let inspect = |w_form: &'static dyn Stored, specs: &[&str]| -> (String, u64) {
        let dev = dev_for(cuda.clone(), w_form, F32_FORM, F32_FORM, specs);
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .rev()
            .find(|s| s.rule == "cuda_picked_bf16")
            .expect("cuda_picked_bf16 step");
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        let prefix = text[Backend::Cuda]
            .lines()
            .take_while(|l| l.starts_with("#define "))
            .collect::<Vec<_>>()
            .join("\n");
        (prefix, step.kernel.load_key().unwrap())
    };

    let (def_pre, def_key) = inspect(mxfp8, &[]);
    assert!(!def_pre.contains("PBF16_DEC_EVICT"), "prefix: {def_pre}");

    let (ev1_pre, ev1_key) = inspect(mxfp8, &["cuda_picked_bf16:evict=1"]);
    assert!(
        ev1_pre.contains("#define PBF16_DEC_EVICT 1"),
        "prefix: {ev1_pre}"
    );
    assert_ne!(ev1_key, def_key);

    let (ev0_pre, ev0_key) = inspect(mxfp8, &["cuda_picked_bf16:evict=0"]);
    assert!(
        ev0_pre.contains("#define PBF16_DEC_EVICT 0"),
        "prefix: {ev0_pre}"
    );
    assert_ne!(ev0_key, ev1_key);

    // Plain BF16 weights keep the base source and `load_key`.
    let (bf_def_pre, bf_def_key) = inspect(BF16_FORM, &[]);
    let (bf_ev1_pre, bf_ev1_key) = inspect(BF16_FORM, &["cuda_picked_bf16:evict=1"]);
    assert!(!bf_def_pre.contains("PBF16_DEC_EVICT"));
    assert!(!bf_ev1_pre.contains("PBF16_DEC_EVICT"));
    assert_eq!(bf_ev1_key, bf_def_key);
}
