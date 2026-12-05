//! Lowering and CUDA parity tests for small-batch MXFP8 matmul.

mod common;

use common::{cuda_plat, cuda_platform, multi_linear_graph};
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Node, NodeId, Op, Port, Role, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Arg, Compute, Device, Pins, Platform, Site, Source, lower};
use tessera_run::open;
use tessera_testkit::graphs::{linear, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32};

fn mxfp8_graph(rows: &[Dim], k: u64, n: u64, mode: u8, x_bf16: bool, o_rms: bool) -> Graph {
    let mut g = if x_bf16 {
        with_bf16_x(linear(rows, k, n))
    } else {
        linear(rows, k, n)
    };
    if mode == 0 {
        return g;
    }
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let push = |g: &mut Graph, op: Op, args: Vec<NodeId>| {
        let id = NodeId(g.nodes.len() as u32);
        g.nodes.push(Node {
            op,
            args,
            ty: ty.clone(),
            numerics: None,
        });
        id
    };
    let mut rhs_ty = ty.clone();
    if mode == 2 {
        rhs_ty.shape = tessera_graph::Shape(vec![ty.shape.0.last().unwrap().clone()]);
    }
    let port = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: rhs_ty.clone(),
    });
    let mut rhs = push(&mut g, Op::Input { entry: 0, port }, vec![]);
    g.nodes[rhs.0 as usize].ty = rhs_ty;
    if o_rms {
        rhs = push(
            &mut g,
            Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
            vec![rhs],
        );
    }
    let out = match mode {
        1 | 2 => push(&mut g, Op::Row(Row(vec![Stage::Add])), vec![mat, rhs]),
        3 | 9 => {
            let a = if mode == 3 { Act::Silu } else { Act::Sigmoid };
            let act = push(&mut g, Op::Row(Row(vec![Stage::Act(a)])), vec![mat]);
            push(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![act, rhs])
        }
        _ => panic!("unsupported epilogue mode {mode}"),
    };
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn mxfp8_small_batch_smem() {
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let mut cuda = cuda_plat("sm_121", 48, 273e9, 0);
    cuda.row.as_mut().unwrap().mxfp8_tile = None;
    let dev = Device::default().on(cuda).pinned(Pins::all(form));
    let sm = 2 * 16 * 140 * 4;
    for (k, n, m, want, smem) in [
        (1024, 4096, 8, "tessera_mm_mxfp8_r8", sm),
        (2048, 576, 8, "tessera_mm_mxfp8_r8_sk", sm + 16),
        (1024, 4096, 16, "tessera_mm_mxfp8_r16", sm),
        (2048, 576, 16, "tessera_mm_mxfp8_r16_sk", sm + 16),
    ] {
        let plan = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(
            (
                step.kernel.source().entry(),
                step.kernel.needs().group_bytes
            ),
            (want, smem)
        );
    }
}

#[test]
fn cuda_mxfp8_mm_parity() {
    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let mut rng = Noise(0xC0DA_8F08);
    let form = named("mxfp8").unwrap();
    let has_mx8 = platform.mxfp8_tile().is_some();
    let (r64, r64_sk, r64_sk_wide) = if has_mx8 {
        (
            "tessera_mm_mxfp8_r64_dbuf",
            "tessera_mm_mxfp8_r64_dbuf_sk",
            "tessera_mm_mxfp8_r64_dbuf_sk:wide",
        )
    } else {
        (
            "tessera_mm_mxfp8_r64",
            "tessera_mm_mxfp8_r64_sk",
            "tessera_mm_mxfp8_r64_sk:wide",
        )
    };
    let r16_w = "tessera_mm_mxfp8_r16_sk:wide";
    let cases: &[(u64, u64, u64, u8, bool, bool, &str)] = &[
        (1024, 4096, 5, 0, false, false, "tessera_mm_mxfp8_r8"),
        (1024, 4096, 8, 1, true, true, "tessera_mm_mxfp8_r8"),
        (1024, 4096, 8, 3, true, false, "tessera_mm_mxfp8_r8"),
        (2048, 576, 4, 0, false, false, "tessera_mm_mxfp8_r8_sk"),
        (1024, 4096, 13, 0, false, false, "tessera_mm_mxfp8_r16"),
        (1024, 4096, 16, 1, true, true, "tessera_mm_mxfp8_r16"),
        (2048, 576, 11, 0, true, true, "tessera_mm_mxfp8_r16_sk"),
        (6144, 576, 4, 0, true, true, "tessera_mm_mxfp8_r8_sk"),
        (256, 2048, 1, 0, false, false, "tessera_gemv_mxfp8"),
        (768, 2048, 1, 0, false, false, "tessera_gemv_mxfp8"),
        (2304, 3072, 1, 0, true, false, "tessera_gemv_mxfp8"),
        (2304, 3072, 1, 0, false, true, "tessera_gemv_mxfp8"),
        (256, 2048, 4, 0, false, false, "tessera_mm_mxfp8_r8"),
        (2304, 512, 4, 0, false, false, "tessera_mm_mxfp8_r8_sk"),
        (2304, 3072, 8, 1, true, true, "tessera_mm_mxfp8_r8"),
        (2304, 512, 12, 0, true, true, "tessera_mm_mxfp8_r16_sk"),
        (2304, 3072, 24, 0, false, false, "tessera_mm_mxfp8_r32"),
        (4608, 64, 48, 0, true, false, r64_sk),
        (768, 10240, 48, 0, true, true, r64),
        (768, 10240, 37, 1, false, false, r64),
        (2304, 10256, 32, 0, false, false, "tessera_mm_mxfp8_r32"),
        (2304, 3072, 129, 0, false, false, "tessera_mm_mxfp8_prep"),
        (768, 512, 129, 0, true, true, "tessera_mm_mxfp8_prep"),
        (2304, 3072, 8, 0, true, false, "tessera_mm_mxfp8_r8_sk:wide"),
        (3072, 2304, 16, 0, true, false, r16_w),
        (2304, 3072, 32, 0, true, false, r64_sk_wide),
        (4608, 64, 48, 0, true, false, r16_w),
        (4608, 64, 32, 0, true, true, r16_w),
        (4608, 64, 37, 1, false, false, r16_w),
    ];
    for &(k, n, m, mode, x_bf16, y_bf16, want_spec) in cases {
        let (want_entry, wide) = match want_spec.strip_suffix(":wide") {
            Some(e) => (e, true),
            None => (want_spec, false),
        };
        let base_g = mxfp8_graph(&rows, k, n, mode, false, false);
        let g = mxfp8_graph(&rows, k, n, mode, x_bf16, false);
        let mut pins = Pins::all(form);
        if y_bf16 {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let rule = match (
            want_entry,
            wide,
            !has_mx8 && want_entry.starts_with("tessera_mm_mxfp8_r64"),
        ) {
            ("tessera_gemv_mxfp8", _, _) => "fast_gemv",
            ("tessera_mm_mxfp8_prep", _, _) => "fast_mm_mx8",
            (_, true, true) => "fast_mm_mxfp8_wide_fallback",
            (_, true, false) => "fast_mm_mxfp8_wide",
            (_, false, true) => "fast_mm_r64_fallback",
            (_, false, false) => "fast_mm",
        };
        let dev = Device::default()
            .on(platform.clone())
            .pinned(pins)
            .favoring(rule);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), want_entry);
        let x_vals: Vec<f32> = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let x_shape = vec![m as usize, k as usize];
        let (x_ref, x_gpu) = if x_bf16 {
            (
                Tensor::f32(x_shape.clone(), BF16_FORM.roundtrip(&x_vals)),
                Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(&x_vals)),
            )
        } else {
            let t = Tensor::f32(x_shape, x_vals);
            (t.clone(), t)
        };
        let mut ref_ins = vec![x_ref];
        let mut ins = vec![x_gpu];
        if mode != 0 {
            let rhs_shape = if mode == 2 {
                vec![n as usize]
            } else {
                vec![m as usize, n as usize]
            };
            let rhs_len: usize = rhs_shape.iter().product();
            let rhs = Tensor::f32(rhs_shape, (0..rhs_len).map(|_| rng.draw() * 0.5).collect());
            ref_ins.push(rhs.clone());
            ins.push(rhs);
        }
        let raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        let want = run(&base_g, std::slice::from_ref(&w), 0, &ref_ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, w.view()).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let want_v = if y_bf16 {
            BF16_FORM.roundtrip(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };
        let cos = cosine_f32(got.floats().unwrap(), &want_v);
        assert!(
            cos >= 0.995,
            "mxfp8 {m}x{n}x{k} mode={mode} x_bf16={x_bf16} y_bf16={y_bf16}: cos={cos}"
        );
    }
}

#[test]
fn cuda_mxfp8_mx8_k2304() {
    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let rows = [Dim::bounded(Rows, 2048)];
    let form = named("mxfp8").unwrap();
    let mut rng = Noise(0x2304_8F08);

    // Blackwell MXFP8 split-K (ks=3) & odd-M X_MXFP8 path with K=2304.
    if platform.arch.starts_with("sm_12") {
        for (m, n, k, use_x_mx8) in [(129u64, 2048u64, 2304u64, false), (129, 3072, 2304, true)] {
            let mut g = linear(&rows, k, n);
            let mut pins = Pins::all(form);
            if use_x_mx8 {
                let mat_id = g.entries[0].outputs[0].node;
                let mat = g.nodes[mat_id.0 as usize].clone();
                let x_in = mat.args[0];
                let x_ty = g.nodes[x_in.0 as usize].ty.clone();
                // Insert rms before mat in topological order.
                g.nodes[mat_id.0 as usize] = Node {
                    op: Op::Row(Row(vec![Stage::Rms { eps: 1e-6 }])),
                    args: vec![x_in],
                    ty: x_ty,
                    numerics: None,
                };
                let new_mat = NodeId(g.nodes.len() as u32);
                g.nodes.push(Node {
                    args: vec![mat_id, mat.args[1]],
                    ..mat
                });
                g.entries[0].outputs[0].node = new_mat;
                pins = pins.site(Site::Norm, form);
            }
            let dev = Device::default().on(platform.clone()).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|n| n.starts_with("fast_mm_mxfp8_mx8")),
                "expected mx8 kernel, got {names:?}"
            );
            let x = Tensor::f32(
                vec![m as usize, k as usize],
                (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect(),
            );
            let raw: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.995,
                "mxfp8 mx8 {m}x{n}x{k} x_mx8={use_x_mx8}: cos={cos}"
            );
        }
        // Vectorized mx8 epilogue parity (direct and split-K reduce).
        const MX8_E: &str = "tessera_mm_mxfp8_mx8";
        const RED_E: &str = "tessera_mm_reduce_mx8";
        for &(m, n, k, mode, y_bf16, o_mx8, want_epi) in &[
            (1024u64, 1024u64, 2304u64, 1u8, true, false, MX8_E),
            (1024, 1024, 2304, 2, true, false, MX8_E),
            (1024, 1024, 2304, 3, false, false, MX8_E),
            (1024, 1024, 2304, 9, true, true, MX8_E),
            (129, 512, 2304, 9, true, true, RED_E),
        ] {
            let g = mxfp8_graph(&rows, k, n, mode, false, o_mx8);
            let mut pins = Pins::all(form);
            if y_bf16 {
                pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
            }
            if o_mx8 {
                pins = pins.site(Site::Norm, form);
            }
            let dev = Device::default()
                .on(platform.clone())
                .pinned(pins)
                .favoring("fast_mm_mx8");
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let epi_step = plan
                .steps
                .iter()
                .find(|s| s.kernel.source().entry() == want_epi)
                .unwrap_or_else(|| {
                    let entries: Vec<_> = plan
                        .steps
                        .iter()
                        .map(|s| s.kernel.source().entry().to_owned())
                        .collect();
                    panic!("expected {want_epi} for {m}x{n}x{k} mode={mode} o_mx8={o_mx8}, got {entries:?}");
                });
            if o_mx8 {
                assert!(common::fixed_meta(epi_step).1.contains("#define O_MXFP8"));
            }
            let launches = epi_step.kernel.launches(epi_step);
            assert!(
                launches[0].args.contains(&Arg::value(&(mode as u32))),
                "expected mode={mode} on {want_epi}"
            );
            let rhs_shape = if mode == 2 {
                vec![n as usize]
            } else {
                vec![m as usize, n as usize]
            };
            let ins = vec![
                Tensor::f32(
                    vec![m as usize, k as usize],
                    (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect(),
                ),
                Tensor::f32(
                    rhs_shape.clone(),
                    (0..rhs_shape.iter().product::<usize>())
                        .map(|_| rng.draw() * 0.5)
                        .collect(),
                ),
            ];
            let w = Tensor::f32(
                vec![n as usize, k as usize],
                form.roundtrip(
                    &(0..(n * k) as usize)
                        .map(|_| rng.draw() * 0.5)
                        .collect::<Vec<_>>(),
                ),
            );
            let want = run(&g, std::slice::from_ref(&w), 0, &ins).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner
                .run(&[ins[0].view(), ins[1].view()])
                .unwrap()
                .remove(0);
            let want_ref = want[0].floats().unwrap();
            let rounded;
            let expected = if y_bf16 {
                rounded = BF16_FORM.roundtrip(want_ref);
                rounded.as_slice()
            } else {
                want_ref
            };
            assert!(
                cosine_f32(got.floats().unwrap(), expected) >= 0.995,
                "mxfp8 mx8 epi {m}x{n}x{k} mode={mode} y_bf16={y_bf16}"
            );
        }
        // Native 64x64 k=2304 direct and wide split-K parity.
        const R64_R: &str = "fast_mm_mx8_r64";
        const R64_W: &str = "fast_mm_mx8_r64_wide";
        const K256: &str = "tessera_mm_mxfp8_r64_mx8_k256";
        const K256_SK: &str = "tessera_mm_mxfp8_r64_mx8_k256_sk";
        for &(m, n, k, mode, x_bf16, y_bf16, rule, want_entry) in &[
            (32u64, 3072u64, 2304u64, 0u8, false, false, R64_R, K256),
            (48, 3072, 2304, 0, true, false, R64_W, K256_SK),
            (37, 2048, 2304, 1, false, true, R64_R, K256),
            (48, 512, 2304, 9, true, true, R64_W, K256_SK),
            (32, 2560, 3072, 0, false, false, R64_W, K256_SK),
        ] {
            let base_g = mxfp8_graph(&rows, k, n, mode, false, false);
            let g = mxfp8_graph(&rows, k, n, mode, x_bf16, false);
            let mut pins = Pins::all(form);
            if y_bf16 {
                pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
            }
            let dev = Device::default()
                .on(platform.clone())
                .pinned(pins)
                .with_compute(Compute::Bf16)
                .favoring(rule);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.source().entry() == want_entry),
                "expected {want_entry} for {m}x{n}x{k} rule={rule}"
            );
            let x_vals: Vec<f32> = (0..(m * k) as usize).map(|_| rng.draw() * 0.5).collect();
            let x_shape = vec![m as usize, k as usize];
            let (x_ref, x_gpu) = if x_bf16 {
                (
                    Tensor::f32(x_shape.clone(), BF16_FORM.roundtrip(&x_vals)),
                    Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(&x_vals)),
                )
            } else {
                let t = Tensor::f32(x_shape, x_vals);
                (t.clone(), t)
            };
            let mut ref_ins = vec![x_ref];
            let mut ins = vec![x_gpu];
            if mode != 0 {
                let rhs_shape = vec![m as usize, n as usize];
                let rhs = Tensor::f32(
                    rhs_shape.clone(),
                    (0..rhs_shape.iter().product::<usize>())
                        .map(|_| rng.draw() * 0.5)
                        .collect(),
                );
                ref_ins.push(rhs.clone());
                ins.push(rhs);
            }
            let w = Tensor::f32(
                vec![n as usize, k as usize],
                form.roundtrip(
                    &(0..(n * k) as usize)
                        .map(|_| rng.draw() * 0.5)
                        .collect::<Vec<_>>(),
                ),
            );
            let want = run(&base_g, std::slice::from_ref(&w), 0, &ref_ins).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let want_ref = want[0].floats().unwrap();
            let rounded;
            let expected = if y_bf16 {
                rounded = BF16_FORM.roundtrip(want_ref);
                rounded.as_slice()
            } else {
                want_ref
            };
            assert!(
                cosine_f32(got.floats().unwrap(), expected) >= 0.995,
                "mxfp8 r64_mx8 {m}x{n}x{k} mode={mode} x_bf16={x_bf16} y_bf16={y_bf16}"
            );
        }
    }
}

#[test]
fn cuda_mxfp8_multi_k2304() {
    let rows = [Dim::bounded(Rows, 64)];
    let (m, n, k) = (8u64, 512u64, 2304u64);
    let g = multi_linear_graph(&rows, k, n, 3);

    let form = named("mxfp8").unwrap();
    let mut cuda = cuda_plat("sm_120", 170, 1792e9, 0);
    cuda.row.as_mut().unwrap().mxfp8_tile = None;
    let mk_pins = |bf16| {
        let p = Pins::all(form);
        if bf16 {
            p.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM)
        } else {
            p
        }
    };
    for y_bf16 in [false, true] {
        let dev = Device::default().on(cuda.clone()).pinned(mk_pins(y_bf16));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
            .unwrap();
        assert_eq!(step.kernel.source().entry(), "tessera_mm_mxfp8_r8_m3_sk");
        assert!(!plan.steps.iter().any(|s| s.kernel.name() == "narrow"));
    }

    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let wide_case = (
        32,
        Some("fast_mm_multi_mx8_wide"),
        Some("tessera_mm_mxfp8_r64_mx8_k256_m3_sk"),
    );
    let live_cases: &[(u64, Option<&str>, Option<&str>)] = if platform.arch.starts_with("sm_12") {
        &[(m, None, None), wide_case]
    } else {
        &[(m, None, None)]
    };
    let mut rng = Noise(0x2304_335B);
    let weights: Vec<Tensor> = (0..3)
        .map(|_| {
            let v: Vec<f32> = (0..(n * k) as usize).map(|_| rng.draw() * 0.5).collect();
            Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&v))
        })
        .collect();
    for &(cm, favor, want_entry) in live_cases {
        for y_bf16 in [false, true] {
            let mut live_dev = Device::default()
                .on(platform.clone())
                .pinned(mk_pins(y_bf16));
            if let Some(rule) = favor {
                live_dev = live_dev.with_compute(Compute::Bf16).favoring(rule);
            }
            let live_plan = lower(&g, 0, &[(Rows, cm)], &live_dev).unwrap();
            let multi_step = live_plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
                .unwrap();
            assert!(!y_bf16 || !live_plan.steps.iter().any(|s| s.kernel.name() == "narrow"));
            if let Some(exp) = want_entry {
                assert_eq!(multi_step.kernel.source().entry(), exp);
            }
            let x = Tensor::f32(
                vec![cm as usize, k as usize],
                (0..(cm * k) as usize).map(|_| rng.draw() * 0.5).collect(),
            );
            let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(live_plan, &settings).unwrap();
            for (i, w) in weights.iter().enumerate() {
                runner.load(i as u32, w.view()).unwrap();
            }
            let got = runner.run(&[x.view()]).unwrap();
            for i in 0..3 {
                let wv = if y_bf16 {
                    BF16_FORM.roundtrip(want[i].floats().unwrap())
                } else {
                    want[i].floats().unwrap().to_vec()
                };
                let cos = cosine_f32(got[i].floats().unwrap(), &wv);
                assert!(
                    cos >= 0.995,
                    "mxfp8 multi sk m={cm} y_bf16={y_bf16} out={i}: cos={cos}"
                );
            }
        }
    }
}

#[test]
fn mxfp8_wide_sm_split() {
    let rows = [Dim::bounded(Rows, 64)];
    let prefill_rows = [Dim::bounded(Rows, 2048)];
    let form = named("mxfp8").expect("mxfp8 form");
    let spark = cuda_plat("sm_121", 48, 273e9, 99 * 1024);
    let rtx5090 = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let pick_on =
        |dims: &[Dim], plat: &Platform, m: u64, n: u64, k: u64| -> (&'static str, usize) {
            let dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::all(form))
                .with_compute(Compute::Bf16);
            let plan = lower(&linear(dims, k, n), 0, &[(Rows, m)], &dev).expect("lowers");
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() != "fast_mm_mxfp8_prep")
                .expect("matmul step");
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("fixed source");
            };
            let grid = match step.kernel.shape() {
                Some(tessera_lower::Shape::Grid { across, down, .. }) => across * down,
                _ => 0,
            };
            (entry, grid)
        };
    let (r8, r8_sk) = ("tessera_mm_mxfp8_r8", "tessera_mm_mxfp8_r8_sk");
    let (r16, r16_sk) = ("tessera_mm_mxfp8_r16", "tessera_mm_mxfp8_r16_sk");
    let (r64, r64_mx8) = ("tessera_mm_mxfp8_r64_dbuf", "tessera_mm_mxfp8_r64_mx8");
    let (r64_sk, k256) = (
        "tessera_mm_mxfp8_r64_mx8_sk",
        "tessera_mm_mxfp8_r64_mx8_k256",
    );
    let k256_sk = "tessera_mm_mxfp8_r64_mx8_k256_sk";
    let (mx8, mx8_sk) = ("tessera_mm_mxfp8_mx8", "tessera_mm_mxfp8_mx8_sk");
    for (m, n, k, spark_want, wide_want) in [
        (8, 3072, 2304, (r8, 192), (r8_sk, 576)),
        (8, 2304, 3072, (r8, 144), (r8_sk, 576)),
        (8, 1024, 2304, (r8_sk, 192), (r8_sk, 576)),
        (16, 3072, 2304, (r16, 192), (r16_sk, 576)),
        (16, 2304, 3072, (r16, 144), (r16_sk, 576)),
        (32, 3072, 2304, (k256, 48), (k256_sk, 144)),
        (32, 201024, 2304, (k256, 3141), (k256, 3141)),
        (48, 65536, 8192, (r64_mx8, 1024), (r64_mx8, 1024)),
        (64, 65536, 8192, (r64_mx8, 1024), (r64_mx8, 1024)),
        (64, 8192, 8192, (r64_mx8, 128), (r64_mx8, 128)),
        (32, 2560, 3072, (r64_mx8, 40), (k256_sk, 160)),
        (32, 2048, 3072, (r64_mx8, 32), (r64_sk, 192)),
        (32, 3072, 2048, (r64_mx8, 48), (r64_sk, 192)),
        (48, 64, 4608, (r16_sk, 108), (r16_sk, 108)),
    ] {
        assert_eq!(
            pick_on(&rows, &spark, m, n, k),
            spark_want,
            "spark m={m} n={n} k={k}"
        );
        assert_eq!(
            pick_on(&rows, &rtx5090, m, n, k),
            wide_want,
            "rtx5090 m={m} n={n} k={k}"
        );
    }
    assert_eq!(
        pick_on(&prefill_rows, &spark, 2048, 384, 2304),
        (mx8, 48),
        "spark prefill wr"
    );
    assert_eq!(
        pick_on(&prefill_rows, &rtx5090, 2048, 384, 2304),
        (mx8_sk, 144),
        "rtx5090 prefill wr"
    );
    let mut bf16_pins = Pins::all(form);
    bf16_pins.activations = BF16_FORM;
    bf16_pins.outputs = BF16_FORM;
    let spark_bf16 = Device::default()
        .on(spark.clone())
        .pinned(bf16_pins)
        .with_compute(Compute::Bf16);
    for (bm, bn, bk, want) in [
        (16, 65536, 8192, r16),
        (24, 65536, 8192, r64_mx8),
        (32, 65536, 8192, r64_mx8),
        (32, 32768, 8192, r64_mx8),
    ] {
        let g = tessera_testkit::graphs::with_bf16_x(linear(&rows, bk, bn));
        let p = lower(&g, 0, &[(Rows, bm)], &spark_bf16).expect("spark bf16");
        let st = p
            .steps
            .iter()
            .find(|s| s.kernel.name() != "fast_mm_mxfp8_prep")
            .unwrap();
        assert_eq!(
            st.kernel.source().entry(),
            want,
            "spark bf16 m={bm} n={bn} k={bk}"
        );
    }

    let mut g = mxfp8_graph(&rows, 256, 16_384, 2, false, false);
    let biased = g.entries[0].outputs[0].node;
    let ty = g.nodes[biased.0 as usize].ty.clone();
    let port = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let resid = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Input { entry: 0, port },
        args: vec![],
        ty: ty.clone(),
        numerics: None,
    });
    let out = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Add])),
        args: vec![biased, resid],
        ty,
        numerics: None,
    });
    g.entries[0].outputs[0].node = out;
    let dev = Device::default().on(rtx5090).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 32)], &dev).expect("lowers bias+residual");
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.kernel.source().entry() == r64 && s.reads.len() >= 4),
        "direct tessera_mm_mxfp8_r64 must not fuse bias+residual without a bias pointer"
    );
}

#[test]
fn mxfp8_multi_siblings() {
    let rows = [Dim::bounded(Rows, 64)];
    let (m, k) = (8u64, 2304u64);
    let form = named("mxfp8").expect("mxfp8 form");
    let cuda = cuda_plat("sm_120", 170, 1792e9, 99 * 1024);
    let dev = Device::default().on(cuda.clone()).pinned(Pins::all(form));
    let dev_mx8 = Device::default()
        .on(cuda.clone())
        .pinned(Pins::all(form))
        .with_compute(Compute::Bf16)
        .favoring("fast_mm_multi_mx8");

    let build = |k: u64, ns: &[u64], early_idx: Option<usize>, fuse_last: bool| {
        let mut g = linear(&rows, k, ns[0]);
        let mat0_id = g.entries[0].outputs[0].node;
        let mat0 = g.nodes[mat0_id.0 as usize].clone();
        let (x_in, w0_spec) = (mat0.args[0], g.weights[0].clone());
        let w0_ty = g.nodes[mat0.args[1].0 as usize].ty.clone();
        let out_tmpl = g.entries[0].outputs[0].clone();
        let push = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty| {
            let id = NodeId(g.nodes.len() as u32);
            g.nodes.push(Node {
                op,
                args,
                ty,
                numerics: None,
            });
            id
        };
        let mut mats = vec![(mat0_id, mat0.ty.clone())];
        for (idx, &n) in ns.iter().enumerate().skip(1) {
            if early_idx == Some(idx - 1) {
                let (prev, prev_ty) = mats[idx - 1].clone();
                let s_id = push(
                    &mut g,
                    Op::Row(Row(vec![Stage::Scale(1.0)])),
                    vec![prev],
                    prev_ty,
                );
                g.entries[0].outputs.push(tessera_graph::Output {
                    node: s_id,
                    ..out_tmpl.clone()
                });
            }
            let (mut w_ty, mut w_spec) = (w0_ty.clone(), w0_spec.clone());
            w_ty.shape = vec![DimExpr::Const(n), DimExpr::Const(k)].into();
            w_spec.path.push(tessera_graph::PathSeg::Index(idx as u32));
            w_spec.ty = w_ty.clone();
            g.weights.push(w_spec);
            let w_id = push(&mut g, Op::Weight(idx as u32), vec![], w_ty);
            let mut m_ty = mat0.ty.clone();
            m_ty.shape = vec![DimExpr::Dim(Rows), DimExpr::Const(n)].into();
            let m_id = push(&mut g, Op::Matmul, vec![x_in, w_id], m_ty.clone());
            mats.push((m_id, m_ty));
        }
        g.entries[0].outputs.clear();
        for (idx, (m_id, m_ty)) in mats.into_iter().enumerate() {
            if early_idx == Some(idx) {
                continue;
            }
            let st = if fuse_last && idx + 1 == ns.len() {
                Stage::Act(Act::Silu)
            } else {
                Stage::Scale(1.0)
            };
            let s_id = push(&mut g, Op::Row(Row(vec![st])), vec![m_id], m_ty);
            g.entries[0].outputs.push(tessera_graph::Output {
                node: s_id,
                ..out_tmpl.clone()
            });
        }
        g
    };
    fn find_multi(p: &tessera_lower::Plan) -> Option<&tessera_lower::Step> {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
    }

    // Four siblings fuse the two closest preceding projections.
    let p4 = lower(
        &build(k, &[256, 512, 640, 1024], None, false),
        0,
        &[(Rows, m)],
        &dev,
    )
    .unwrap();
    assert_eq!(
        find_multi(&p4).unwrap().kernel.sizes(),
        vec![8, 512 + 640 + 1024, 2304]
    );

    // Pre-quantized mx8 multi picks the two closest siblings.
    let g4_mx8 = build(2560, &[256, 512, 640, 1024], None, false);
    let p4_mx8 = lower(&g4_mx8, 0, &[(Rows, 16)], &dev_mx8).expect("lowers mx8 4 siblings");
    assert!(
        p4_mx8
            .steps
            .iter()
            .any(|s| s.kernel.name() == "fast_mm_mxfp8_prep")
    );
    let s4_mx8 = find_multi(&p4_mx8).expect("mx8-4");
    assert_eq!(s4_mx8.kernel.sizes(), vec![16, 512 + 640 + 1024, 2560]);
    assert_eq!(
        s4_mx8.kernel.source().entry(),
        "tessera_mm_mxfp8_r64_mx8_m3"
    );

    // Odd chunk splits select k256 multi and static smem.
    assert_eq!(
        (
            s4_mx8.kernel.needs().group_bytes,
            s4_mx8.kernel.needs().dynamic_shared
        ),
        (0, 50_688)
    );
    for &(mk, ns, want_entry, want_static) in &[
        (
            2304u64,
            &[256u64, 512, 640, 1024][..],
            "tessera_mm_mxfp8_r64_mx8_k256_m3",
            0usize,
        ),
        (
            2560u64,
            &[768u64, 768][..],
            "tessera_mm_mxfp8_r64_mx8_k256_m2_sk",
            16usize,
        ),
    ] {
        let pm = lower(&build(mk, ns, None, false), 0, &[(Rows, 16)], &dev_mx8).expect("mx8 k256");
        let sm = find_multi(&pm).unwrap();
        assert_eq!(sm.kernel.source().entry(), want_entry);
        assert_eq!(
            (
                sm.kernel.needs().group_bytes,
                sm.kernel.needs().dynamic_shared
            ),
            (want_static, 50_688)
        );
    }
    assert_eq!(
        find_multi(
            &lower(
                &build(k, &[1024, 768, 1280], Some(1), false),
                0,
                &[(Rows, m)],
                &dev
            )
            .unwrap()
        )
        .unwrap()
        .kernel
        .sizes(),
        vec![8, 1024 + 1280, 2304]
    );
    assert!(
        find_multi(&lower(&build(k, &[1024, 1280], None, true), 0, &[(Rows, m)], &dev).unwrap())
            .is_none()
    );
}
