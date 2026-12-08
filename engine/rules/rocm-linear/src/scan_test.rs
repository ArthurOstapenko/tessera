//! Selection and parity tests for the ROCm ragged recurrence kernels.

use crate::epi_test::rdna4_platform;
use crate::rocm_test::{rdna3_platform, rocm_gpu_setup};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, PEEK, Pins, Settings, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, unit_keys};
use tessera_trace::{EntryKind, Model, Norm, PathSeg, Port, TensorType, Vector, Weights};

fn draw_f32(shape: Vec<usize>, scale: f32, bias: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale + bias).collect())
}

fn delta_inputs(rows: usize, [heads, kv, dk, dv]: [usize; 4], rng: &mut Noise) -> Vec<Tensor> {
    vec![
        unit_keys(vec![rows, kv, dk], dk, rng),
        unit_keys(vec![rows, kv, dk], dk, rng),
        draw_f32(vec![rows, heads, dv], 0.3, 0.0, rng),
        draw_f32(vec![rows, heads], 0.2, -0.3, rng),
        draw_f32(vec![rows, heads], 0.2, 0.3, rng),
    ]
}

#[test]
fn rocm_delta_selection() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows, want) in [
        (128u64, 8u64, "rocm_delta_dec_128"),
        (128, 24, "rocm_delta_128"),
        (128, 64, "rocm_delta_wy128"),
        (64, 1, "rocm_delta_64"),
    ] {
        let g = ragged_delta(8, [48, 16, dk, 128], 2048);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_delta_rows");
        assert_eq!(
            fixed_rocm(step.kernel.source()).0,
            want,
            "dk={dk} rows={rows}"
        );
        let peek = lower(&g, 0, &[(Rows, rows), (PEEK, 1)], &dev).unwrap();
        assert!(
            peek.steps[0].kernel.commit().is_some(),
            "dk={dk} rows={rows}"
        );
    }

    // Chunkwise WY honors wy_min_rows on RDNA 3/3.5 and RDNA 4.
    let g128 = ragged_delta(8, [48, 16, 128, 128], 2048);
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev_wy = Device::guess(&Settings::default()).on(plat);
        for (rows, want) in [
            (16u64, "rocm_delta_dec_128"),
            (24, "rocm_delta_128"),
            (64, "rocm_delta_wy128"),
            (2048, "rocm_delta_wy128"),
        ] {
            let plan = lower(&g128, 0, &[(Rows, rows)], &dev_wy).unwrap();
            assert_eq!(
                fixed_rocm(plan.steps[0].kernel.source()).0,
                want,
                "rows={rows}"
            );
        }
        let mut knobs = Knobs::default();
        knobs.parse("rocm_delta_rows:wy_min_rows=128").unwrap();
        let mut dev_tuned = dev_wy;
        dev_tuned.knobs = knobs;
        let plan = lower(&g128, 0, &[(Rows, 64)], &dev_tuned).unwrap();
        assert_eq!(
            fixed_rocm(plan.steps[0].kernel.source()).0,
            "rocm_delta_128"
        );
    }
}

fn delta_ab(
    m: &Model,
    g: &tessera_trace::Tensor,
    b: &tessera_trace::Tensor,
    heads: u64,
    fuse: bool,
) -> (tessera_trace::Tensor, tessera_trace::Tensor) {
    if !fuse {
        return (g.clone(), b.clone());
    }
    let bias = Vector::declare(
        m,
        &mut vec![PathSeg::Field("dt_bias".into())],
        &[heads.into()],
    );
    let alog = Vector::declare(
        m,
        &mut vec![PathSeg::Field("a_log".into())],
        &[heads.into()],
    );
    let d = g
        .add_vector(&bias)
        .act(Act::Softplus)
        .mul(&alog.stored().act(Act::Exp))
        .scale(-1.0);
    (d, b.act(Act::Sigmoid))
}

fn build_delta(
    [seqs, max_rows, heads, kv, dk]: [u64; 5],
    vec_decay: bool,
    static_rows: Option<u64>,
    extra_rows: bool,
    tail_silu: bool,
    ng: Option<(Act, bool)>,
) -> Graph {
    let mut dims = vec![Dim::fixed(Seqs, seqs)];
    if static_rows.is_none() || extra_rows {
        dims.push(Dim::bounded(Rows, max_rows));
    }
    let m = Model::new(dims);
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let f = |s: &[u64]| {
        let mut d = vec![r.clone()];
        d.extend(s.iter().copied().map(DimExpr::Const));
        Port {
            role: Role::Tokens,
            ty: TensorType::new(d, DType::F32),
        }
    };
    let ids = TensorType::new(vec![r.clone()], DType::U32);
    let sp = [
        Port {
            role: Role::Slots,
            ty: ids.clone(),
        },
        Port {
            role: Role::Positions,
            ty: ids,
        },
    ];
    let g_dims: &[u64] = if vec_decay { &[heads, dk] } else { &[heads] };
    let kept = m.kept(TensorType::new(
        vec![
            DimExpr::from(Seqs),
            DimExpr::Const(heads),
            DimExpr::Const(dk),
            DimExpr::Const(128),
        ],
        DType::F32,
    ));
    let out = if let Some((act, fuse_ab)) = ng {
        let [q, k, v, g, b, z, slots, pos] = m.entry(
            EntryKind::Step,
            [
                f(&[kv, dk]),
                f(&[kv, dk]),
                f(&[heads, 128]),
                f(g_dims),
                f(&[heads]),
                f(&[heads, 128]),
                sp[0].clone(),
                sp[1].clone(),
            ],
        );
        let w = Norm::declare(
            &m,
            &mut vec![PathSeg::Field("norm".into())],
            &[128u64.into()],
        );
        let (decay, rate) = delta_ab(&m, &g, &b, heads, fuse_ab);
        m.delta_rows(0.125, &kept, [&q, &k, &v], [&decay, &rate], [&slots, &pos])
            .rms_norm(&w, 1e-6)
            .mul(&z.act(act))
    } else {
        let [q, k, v, g, b, slots, pos] = m.entry(
            EntryKind::Step,
            [
                f(&[kv, dk]),
                f(&[kv, dk]),
                f(&[heads, 128]),
                f(g_dims),
                f(&[heads]),
                sp[0].clone(),
                sp[1].clone(),
            ],
        );
        let d = m.delta_rows(0.125, &kept, [&q, &k, &v], [&g, &b], [&slots, &pos]);
        if tail_silu {
            d.reshape(vec![DimExpr::Const(24576)]).act(Act::Silu)
        } else {
            d
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn delta_graph(
    dk: u64,
    vec_decay: bool,
    static_rows: Option<u64>,
    extra_rows: bool,
    tail_silu: bool,
) -> Graph {
    build_delta(
        [8, 2048, 48, 16, dk],
        vec_decay,
        static_rows,
        extra_rows,
        tail_silu,
        None,
    )
}

/// Scalar hand rule declines KDA vector decay.
#[test]
fn rocm_delta_declines_kda() {
    let dev = Device::guess(&Settings::default()).on(rdna3_platform());
    for (dk, rows) in [(128u64, 8u64), (128, 64), (64, 1)] {
        let scalar = ragged_delta(8, [48, 16, dk, 128], 2048);
        let sp = lower(&scalar, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(sp.steps[0].kernel.name(), "rocm_delta_rows");
        let vp = lower(
            &delta_graph(dk, true, None, false, false),
            0,
            &[(Rows, rows)],
            &dev,
        )
        .unwrap();
        assert_eq!(vp.steps[0].kernel.name(), "delta_rows");
    }
}

fn check_delta_steps(
    g: &Graph,
    plan: tessera_lower::Plan,
    settings: &Settings,
    [seqs, rows]: [usize; 2],
    dims: [usize; 4],
    rng: &mut Noise,
) {
    let mut store = Store::default();
    let mut runner = open(plan, settings).unwrap();
    for step in 0..3u32 {
        let per = (rows / seqs).max(1) as u32;
        let mut slots = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        for r in 0..rows {
            let lead = (r / seqs) as u32;
            let dup = seqs == 2 && r == 4 && (rows == 8 || rows >= 32);
            pos.push(match (step, r < seqs, dup) {
                (0, true, _) => 0,
                (_, _, true) => step * per + lead - 1,
                _ => step * per + lead,
            });
            slots.push((r % seqs) as u32);
        }
        let mut inputs = delta_inputs(rows, dims, rng);
        inputs.push(Tensor::u32(vec![rows], slots));
        inputs.push(Tensor::u32(vec![rows], pos));
        let want = run_kept(g, &[], &mut store, 0, &inputs).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
        let cos = cosine_f32(got, want);
        let diff = max_abs_diff(got, want);
        assert!(
            cos >= 0.99999 && diff < 2e-4,
            "seqs={seqs} rows={rows} dk={} step={step}: cos={cos:.6} diff={diff:.3e}",
            dims[2]
        );
    }
}

#[test]
fn rocm_delta_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let mut rng = Noise(0xDE17_A128);

    // Decode, verify with a filler row, then chunked F32.
    for (dk, rows_list) in [(64usize, [1usize, 8, 64]), (128, [1, 8, 24])] {
        let (seqs, heads, kv, dv) = (2usize, 8usize, 4usize, 128usize);
        let g = ragged_delta(seqs as u64, [heads, kv, dk, dv].map(|d| d as u64), 512);
        for rows in rows_list {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
            check_delta_steps(
                &g,
                plan,
                &settings,
                [seqs, rows],
                [heads, kv, dk, dv],
                &mut rng,
            );
        }
    }

    // FP16 WMMA chunkwise WY parity across single and interleaved sequences.
    for (seqs, rows) in [(1usize, 128usize), (1, 45), (2, 256)] {
        let (heads, kv, dk, dv) = (8usize, 4usize, 128usize, 128usize);
        let g = ragged_delta(seqs as u64, [heads, kv, dk, dv].map(|d| d as u64), 512);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("wy seqs={seqs} rows={rows}: not a fixed source");
        };
        assert_eq!(entry, "rocm_delta_wy128");
        check_delta_steps(
            &g,
            plan,
            &settings,
            [seqs, rows],
            [heads, kv, dk, dv],
            &mut rng,
        );
    }
}

/// A 4-tap ragged conv, weights as input, then `post`.
fn conv_graph_rows(
    seqs: u64,
    width: u64,
    dilation: u32,
    post: &str,
    static_rows: Option<u64>,
    extra_rows_dim: bool,
) -> Graph {
    let mut dims = vec![Dim::fixed(Seqs, seqs), Dim::fixed(Hidden, width)];
    if static_rows.is_none() || extra_rows_dim {
        dims.push(Dim::bounded(Rows, 2048));
    }
    let m = Model::new(dims);
    let port = |role, ty| Port { role, ty };
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let x_ty = TensorType::new(vec![r.clone(), DimExpr::from(Hidden)], DType::F32);
    let w_ty = TensorType::new(vec![DimExpr::from(Hidden), DimExpr::Const(4)], DType::F32);
    let id_ty = TensorType::new(vec![r], DType::U32);
    let hist = DimExpr::Const(3 * u64::from(dilation));
    let state = m.kept(TensorType::new(
        vec![DimExpr::from(Seqs), hist, DimExpr::from(Hidden)],
        DType::F32,
    ));
    let ports = [
        port(Role::Tokens, x_ty.clone()),
        port(Role::Tokens, w_ty),
        port(Role::Slots, id_ty.clone()),
        port(Role::Positions, id_ty),
    ];
    let out = if post == "sconv_res" {
        let [x, w, slots, pos, res] = m.entry(EntryKind::Step, {
            let [a, b, c, d] = ports;
            [a, b, c, d, port(Role::Tokens, x_ty)]
        });
        let conv = x.conv_rows_dynamic(&w, dilation, &state, [&slots, &pos]);
        res.add(&x.add(&conv).scale(0.5))
    } else {
        let [x, w, slots, pos] = m.entry(EntryKind::Step, ports);
        let w_in = if post == "w_silu" {
            w.act(Act::Silu)
        } else {
            w
        };
        let conv = x.conv_rows_dynamic(&w_in, dilation, &state, [&slots, &pos]);
        match post {
            "silu" => conv.act(Act::Silu),
            "bias_silu" => {
                let b =
                    Vector::declare(&m, &mut vec![PathSeg::Field("b".into())], &[Hidden.into()]);
                conv.add_vector(&b).act(Act::Silu)
            }
            _ => conv,
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn conv_graph(seqs: u64, width: u64, dilation: u32, post: &str) -> Graph {
    conv_graph_rows(seqs, width, dilation, post, None, false)
}

#[test]
fn rocm_conv_selection() {
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev = Device::guess(&Settings::default())
            .on(plat)
            .without("conv_silu_rocm");
        for (seqs, width, dil, rows, post, want) in [
            (8u64, 8192u64, 1u32, 1u64, "silu", "rocm_conv_t4_d1"),
            (8, 8192, 1, 2048, "silu", "rocm_conv_t4_d1"),
            (8, 8192, 1, 2048, "bias_silu", "rocm_conv_t4_d1"),
            (2, 64, 1, 8, "bias_silu", "rocm_conv_t4_d1"),
            (8, 8192, 3, 8, "plain", "rocm_conv_t4_d3"),
            (8, 8192, 1, 8, "sconv_res", "rocm_conv_t4_d1"),
            (2, 64, 1, 8, "silu", "rocm_conv_t4_d1"),
            (2, 64, 3, 64, "plain", "rocm_conv_t4_d3"),
        ] {
            let g = conv_graph(seqs, width, dil, post);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1, "w={width} d={dil} rows={rows} {post}");
            assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
            assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, want, "{post}");
        }
    }
}

#[test]
fn rocm_conv_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let mut rng = Noise(0xC047_1D35);
    let (seqs, width) = (2usize, 64usize);
    for (dil, rows, post, b_form) in [
        (1u32, 8usize, "silu", None),
        (3, 64, "plain", None),
        (1, 8, "sconv_res", None),
        (1, 64, "bias_silu", Some(F32_FORM)),
        (1, 64, "bias_silu", Some(BF16_FORM)),
        (1, 8, "bias_silu", Some(BF16_FORM)),
    ] {
        let g = conv_graph(seqs as u64, width as u64, dil, post);
        let d = b_form.map_or_else(
            || dev.clone(),
            |f| dev.clone().pinned(Pins::default().pin("b", f)),
        );
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let (mut store, mut runner, mut w_refs) =
            (Store::default(), open(plan, &settings).unwrap(), Vec::new());
        if let Some(bf) = b_form {
            let bb = bf.pack(
                &(0..width)
                    .map(|_| rng.draw() * 0.5 - 0.1)
                    .collect::<Vec<_>>(),
            );
            w_refs.push(Tensor::f32(vec![width], bf.unpack_all(&bb)));
            runner.load_weight(0, &Weight::Packed(bf, bb)).unwrap();
        }
        let w = draw_f32(vec![width, 4], 0.4, 0.0, &mut rng);
        for step in 0..3u32 {
            let per = (rows / seqs).max(1) as u32;
            let slots = (0..rows).map(|r| (r % seqs) as u32).collect();
            let pos = (0..rows)
                .map(|r| {
                    if step == 0 && r < seqs {
                        0
                    } else {
                        step * per + (r / seqs) as u32
                    }
                })
                .collect();
            let mut inputs = vec![
                draw_f32(vec![rows, width], 0.4, 0.0, &mut rng),
                w.clone(),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
            ];
            if post == "sconv_res" {
                inputs.push(draw_f32(vec![rows, width], 0.4, 0.0, &mut rng));
            }
            let want = run_kept(&g, &w_refs, &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
            assert!(
                cos >= 0.99999 && diff < 2e-4,
                "d={dil} rows={rows} {post} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}

fn fixed_rocm(src: Source) -> (&'static str, &'static str) {
    match src {
        Source::Fixed { entry, text } => (entry, text[Backend::Rocm]),
        Source::Made(_) => panic!("expected fixed ROCm source"),
    }
}

fn dev_knobs(plat: tessera_gpukit::platform::Platform, specs: &[&str]) -> Device {
    let mut kn = Knobs::default();
    for s in specs {
        kn.parse(s).unwrap();
    }
    let mut dev = Device::guess(&Settings::default()).on(plat);
    dev.knobs = kn;
    dev
}

#[test]
fn rocm_delta_knobs() {
    let mut bad = Knobs::default();
    for spec in [
        "rocm_delta_rows:dec_max_rows=17",
        "rocm_delta_rows:waves_per_eu=0",
        "rocm_delta_rows:waves_per_eu=8",
    ] {
        assert!(bad.parse(spec).is_err(), "{spec}");
    }
    let g = ragged_delta(8, [48, 16, 128, 128], 2048);
    // Defaults preserve decode entry and omit waves macro.
    let base = lower(&g, 0, &[(Rows, 8)], &dev_knobs(rdna3_platform(), &[])).unwrap();
    let (base_ent, base_txt) = fixed_rocm(base.steps[0].kernel.source());
    assert_eq!(base_ent, "rocm_delta_dec_128");
    assert!(!base_txt.starts_with("#define ROCM_DELTA_WAVES "));

    // dec_max_rows switches rows=8 to chunk kernel while rows=4 stays decode.
    let dev_dec = dev_knobs(rdna3_platform(), &["rocm_delta_rows:dec_max_rows=4"]);
    assert_eq!(
        fixed_rocm(
            lower(&g, 0, &[(Rows, 8)], &dev_dec).unwrap().steps[0]
                .kernel
                .source()
        )
        .0,
        "rocm_delta_128"
    );
    assert_eq!(
        fixed_rocm(
            lower(&g, 0, &[(Rows, 4)], &dev_dec).unwrap().steps[0]
                .kernel
                .source()
        )
        .0,
        "rocm_delta_dec_128"
    );

    // waves_per_eu=7 emits 7 on gfx1151, clamps to 5 on gfx1201.
    let dev_r3 = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1151"],
    );
    let p_r3 = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &dev_r3).unwrap();
    assert!(
        fixed_rocm(p_r3.steps[0].kernel.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES 7\n")
    );
    let commit = p_r3.steps[0].kernel.commit().expect("commit");
    assert!(
        fixed_rocm(commit.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES 7\n")
    );
    let p_miss = lower(&g, 0, &[(Rows, 16)], &dev_r3).unwrap();
    assert!(
        !fixed_rocm(p_miss.steps[0].kernel.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES ")
    );

    let dev_r4 = dev_knobs(
        rdna4_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1201"],
    );
    let p_r4 = lower(&g, 0, &[(Rows, 8)], &dev_r4).unwrap();
    assert!(
        fixed_rocm(p_r4.steps[0].kernel.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES 5\n")
    );
    let p_chip_miss = lower(
        &g,
        0,
        &[(Rows, 8)],
        &dev_knobs(
            rdna4_platform(),
            &["rocm_delta_rows:waves_per_eu=4,chip=gfx1151"],
        ),
    )
    .unwrap();
    assert!(
        !fixed_rocm(p_chip_miss.steps[0].kernel.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES ")
    );

    // Plan Rows=9 overrides static 4 rows.
    let dev_r4_scope = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=6,rows=4..4,chip=gfx1151"],
    );
    let dev_r9_scope = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=6,rows=9..9,chip=gfx1151"],
    );
    let p_abs = lower(
        &delta_graph(128, false, Some(4), false, false),
        0,
        &[],
        &dev_r4_scope,
    )
    .unwrap();
    let has_waves =
        |p: &tessera_lower::Plan, s| fixed_rocm(p.steps[0].kernel.source()).1.starts_with(s);
    assert!(has_waves(&p_abs, "#define ROCM_DELTA_WAVES 6\n"));
    let g_div = delta_graph(128, false, Some(4), true, false);
    assert!(has_waves(
        &lower(&g_div, 0, &[(Rows, 9)], &dev_r9_scope).unwrap(),
        "#define ROCM_DELTA_WAVES 6\n"
    ));
    assert!(!has_waves(
        &lower(&g_div, 0, &[(Rows, 9)], &dev_r4_scope).unwrap(),
        "#define ROCM_DELTA_WAVES "
    ));

    // Unrelated trailing nodes must not pollute explain knob traces.
    let g_tail = delta_graph(128, false, Some(4), false, true);
    let dev_tail = dev_knobs(
        rdna3_platform(),
        &["rocm_delta_rows:waves_per_eu=7,rows=24576..24576,chip=gfx1151"],
    );
    let p_tail = lower(&g_tail, 0, &[], &dev_tail).unwrap();
    let d_step = p_tail
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_delta_rows")
        .unwrap();
    assert!(
        !fixed_rocm(d_step.kernel.source())
            .1
            .starts_with("#define ROCM_DELTA_WAVES ")
    );
    let rep = tessera_lower::explain(&g_tail, 0, &[], &dev_tail).unwrap();
    assert!(!rep.knobs.iter().any(|k| {
        k.kernel == "rocm_delta_rows" && k.name == "waves_per_eu" && k.chosen && k.value == Some(7)
    }));
}

#[test]
fn rocm_conv_knobs() {
    let mut bad = Knobs::default();
    for spec in [
        "rocm_conv_rows:decode_max_rows=65",
        "rocm_conv_rows:warps=0",
        "rocm_conv_rows:warps=9",
    ] {
        assert!(bad.parse(spec).is_err(), "{spec}");
    }
    let check = |plan: &tessera_lower::Plan, n: usize, across, down, threads| {
        let step = &plan.steps[0];
        assert_eq!(step.kernel.name(), "rocm_conv_rows");
        let ls = step.kernel.launches(step);
        assert_eq!(
            (ls.len(), ls[0].shape),
            (n, Shape::grid((across, down), threads))
        );
    };
    let g = conv_graph(8, 1024, 1, "silu");
    let base_dec = lower(&g, 0, &[(Rows, 8)], &dev_knobs(rdna3_platform(), &[])).unwrap();
    check(&base_dec, 1, 4, 8, 64);
    let base_dec_key = base_dec.steps[0].kernel.load_key();

    // warps=4 overrides threads to 128 and updates grid + load_key.
    let dev_w = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=8..8,chip=gfx1151"],
    );
    let p_w = lower(&g, 0, &[(Rows, 8)], &dev_w).unwrap();
    check(&p_w, 1, 2, 8, 128);
    assert_ne!(p_w.steps[0].kernel.load_key(), base_dec_key);
    assert_eq!(p_w.steps[0].kernel.load(8 * 1024).unwrap().group, 128);

    // Chip miss keeps defaults.
    let p_miss = lower(
        &g,
        0,
        &[(Rows, 8)],
        &dev_knobs(rdna3_platform(), &["rocm_conv_rows:warps=4,chip=gfx1201"]),
    )
    .unwrap();
    assert_eq!(p_miss.steps[0].kernel.load_key(), base_dec_key);

    // decode_max_rows=32 keeps rows=24 in single-launch decode mode (down=seqs=8, threads=64).
    let base_24 = lower(&g, 0, &[(Rows, 24)], &dev_knobs(rdna3_platform(), &[])).unwrap();
    check(&base_24, 2, 1, 2, 256);
    let dev_d32 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:decode_max_rows=32,rows=24..24,chip=gfx1151"],
    );
    let p_d32 = lower(&g, 0, &[(Rows, 24)], &dev_d32).unwrap();
    check(&p_d32, 1, 4, 8, 64);
    assert_ne!(
        p_d32.steps[0].kernel.load_key(),
        base_24.steps[0].kernel.load_key()
    );

    // decode_max_rows=0 routes rows=8 to prefill scan (down=1, threads=256).
    let dev_d0 =
        dev_knobs(rdna3_platform(), &["rocm_conv_rows:decode_max_rows=0"]).favoring("rocm_conv1d");
    let p_d0 = lower(&g, 0, &[(Rows, 8)], &dev_d0).unwrap();
    check(&p_d0, 2, 1, 1, 256);
    assert_ne!(p_d0.steps[0].kernel.load_key(), base_dec_key);

    // Plan Rows=9 overrides static 4 rows.
    let dev_c4 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=4..4,chip=gfx1151"],
    );
    let dev_c9 = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=4,rows=9..9,chip=gfx1151"],
    );
    let p_abs = lower(
        &conv_graph_rows(8, 1024, 1, "silu", Some(4), false),
        0,
        &[],
        &dev_c4,
    )
    .unwrap();
    check(&p_abs, 1, 2, 8, 128);
    let g_cdiv = conv_graph_rows(8, 1024, 1, "silu", Some(4), true);
    check(
        &lower(&g_cdiv, 0, &[(Rows, 9)], &dev_c9).unwrap(),
        1,
        2,
        8,
        128,
    );
    check(
        &lower(&g_cdiv, 0, &[(Rows, 9)], &dev_c4).unwrap(),
        1,
        4,
        8,
        64,
    );

    // Unrelated weight SiLU must not pollute explain traces.
    let g_ws = conv_graph_rows(8, 1024, 1, "w_silu", Some(4), false);
    let dev_ws = dev_knobs(
        rdna3_platform(),
        &["rocm_conv_rows:warps=8,rows=1024..1024,chip=gfx1151"],
    );
    let p_ws = lower(&g_ws, 0, &[], &dev_ws).unwrap();
    let c_step = p_ws
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_conv_rows")
        .unwrap();
    assert_eq!(c_step.kernel.needs().group_threads, 64);
    let rep = tessera_lower::explain(&g_ws, 0, &[], &dev_ws).unwrap();
    assert!(!rep.knobs.iter().any(|k| {
        k.kernel == "rocm_conv_rows" && k.name == "warps" && k.chosen && k.value == Some(8)
    }));
}

#[test]
fn rocm_delta_ng_parity() {
    let rdna = rdna3_platform();
    let gpu = rocm_gpu_setup();
    let mut rng = Noise(77);
    for (act, w_form, fuse_ab) in [
        (Act::Silu, BF16_FORM, false),
        (Act::Sigmoid, F32_FORM, false),
        (Act::Silu, BF16_FORM, true),
        (Act::Sigmoid, F32_FORM, true),
    ] {
        let g = build_delta(
            [4, 64, 8, 4, 128],
            false,
            None,
            false,
            false,
            Some((act, fuse_ab)),
        );
        let mut pins = Pins::default().pin("norm", w_form);
        if fuse_ab {
            pins = pins.pin("dt_bias", w_form).pin("a_log", w_form);
        }
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_ng");
        assert_eq!(
            plan.steps[0].rule,
            if fuse_ab {
                "rocm_delta_ab"
            } else {
                "rocm_delta_ng"
            }
        );
        let wdev =
            dev_knobs(rdna.clone(), &["rocm_delta_rows:waves_per_eu=2"]).pinned(pins.clone());
        let (_, wtxt) = fixed_rocm(
            lower(&g, 0, &[(Rows, 1)], &wdev).unwrap().steps[0]
                .kernel
                .source(),
        );
        assert!(wtxt.starts_with("#define ROCM_DELTA_WAVES 2\n"));
        let peek = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
        assert!(peek.steps[0].kernel.commit().is_some());
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::default().on(platform.clone()).pinned(pins);
        let live_plan = lower(&g, 0, &[(Rows, 4)], &live_dev).unwrap();
        assert_eq!(live_plan.steps.len(), 1);
        let mut runner = open(live_plan, settings).unwrap();
        let mut w_refs = Vec::new();
        let mut load = |id: u32, vals: Vec<f32>| {
            let bytes = w_form.pack(&vals);
            w_refs.push(Tensor::f32(vec![vals.len()], w_form.unpack_all(&bytes)));
            runner
                .load_weight(id, &Weight::Packed(w_form, bytes))
                .unwrap();
        };
        load(0, (0..128).map(|_| 0.5 + rng.draw() * 0.2).collect());
        if fuse_ab {
            load(1, (0..8).map(|_| -0.2 + rng.draw() * 0.5).collect());
            load(2, (0..8).map(|_| -1.5 + rng.draw() * 0.4).collect());
        }
        let mut store = Store::default();
        for step in 0..2u32 {
            let mut ins = delta_inputs(4, [8, 4, 128, 128], &mut rng);
            ins.push(draw_f32(vec![4, 8, 128], 0.5, 0.0, &mut rng));
            ins.push(Tensor::u32(vec![4], vec![0, 1, 0, 2]));
            ins.push(Tensor::u32(
                vec![4],
                vec![step * 2, step, step * 2 + 1, step],
            ));
            let want = run_kept(&g, &w_refs, &mut store, 0, &ins).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.9999 && diff < 1e-3,
                "fuse_ab={fuse_ab} step={step} cos={cos} diff={diff}"
            );
        }
    }
}

fn build_delta_conv(act: Act, fuse_ab: bool) -> Graph {
    let (seqs, heads, kv, d) = (2u64, 4u64, 2u64, 128u64);
    let m = Model::new(vec![Dim::fixed(Seqs, seqs), Dim::bounded(Rows, 8)]);
    let r = DimExpr::from(Rows);
    let tok = |s: &[u64]| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            std::iter::once(r.clone())
                .chain(s.iter().copied().map(DimExpr::Const))
                .collect::<Vec<_>>(),
            DType::F32,
        ),
    };
    let ids = TensorType::new(vec![r.clone()], DType::U32);
    let [qx, kx, vx, g, b, z, slots, pos] = m.entry(
        EntryKind::Step,
        [
            tok(&[kv * d]),
            tok(&[kv * d]),
            tok(&[heads * d]),
            tok(&[heads]),
            tok(&[heads]),
            tok(&[heads, d]),
            Port {
                role: Role::Slots,
                ty: ids.clone(),
            },
            Port {
                role: Role::Positions,
                ty: ids,
            },
        ],
    );
    let arm = |name: &str, x: &tessera_trace::Tensor, ch: u64, h: u64, rms: bool| {
        let w = m.weight(
            &[PathSeg::Field(name.into())],
            TensorType::new(vec![ch.into(), 4u64.into()], DType::F32),
        );
        let st = m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), ch.into()],
            DType::F32,
        ));
        let y = x
            .conv_rows_dynamic(&w, 1, &st, [&slots, &pos])
            .act(Act::Silu)
            .reshape(vec![r.clone(), h.into(), d.into()]);
        if rms {
            y.rms(1e-6 / d as f32).scale(128f32.sqrt().recip())
        } else {
            y
        }
    };
    let (q, k, v) = (
        arm("wq", &qx, kv * d, kv, true),
        arm("wk", &kx, kv * d, kv, true),
        arm("wv", &vx, heads * d, heads, false),
    );
    let kept = m.kept(TensorType::new(
        vec![Seqs.into(), heads.into(), d.into(), d.into()],
        DType::F32,
    ));
    let w = Norm::declare(&m, &mut vec![PathSeg::Field("norm".into())], &[d.into()]);
    let (decay, rate) = delta_ab(&m, &g, &b, heads, fuse_ab);
    let out = m
        .delta_rows(0.125, &kept, [&q, &k, &v], [&decay, &rate], [&slots, &pos])
        .rms_norm(&w, 1e-6)
        .mul(&z.act(act));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_delta_conv_parity() {
    let (rdna, gpu, mut rng) = (rdna3_platform(), rocm_gpu_setup(), Noise(91));
    let has_dc =
        |p: &tessera_lower::Plan| p.steps.iter().any(|s| s.kernel.name() == "rocm_delta_conv");
    for (act, w_form, fuse_ab) in [
        (Act::Silu, BF16_FORM, true),
        (Act::Sigmoid, F32_FORM, false),
    ] {
        let (g, pins) = (build_delta_conv(act, fuse_ab), Pins::all(w_form));
        let dev = Device::guess(&Settings::default())
            .on(rdna.clone())
            .pinned(pins.clone());
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(
            (plan.steps.len(), plan.steps[0].kernel.name()),
            (1, "rocm_delta_conv")
        );
        let off = dev_knobs(rdna.clone(), &["rocm_delta_rows:conv_fuse=0"]).pinned(pins.clone());
        assert!(!has_dc(&lower(&g, 0, &[(Rows, 1)], &off).unwrap()));
        for extra in [vec![(Rows, 2)], vec![(Rows, 1), (PEEK, 1)]] {
            assert!(!has_dc(&lower(&g, 0, &extra, &dev).unwrap()));
        }
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = Device::default().on(platform.clone()).pinned(pins);
        let live_plan = lower(&g, 0, &[(Rows, 1)], &live_dev).unwrap();
        assert_eq!(
            (live_plan.steps.len(), live_plan.steps[0].kernel.name()),
            (1, "rocm_delta_conv")
        );
        let mut runner = open(live_plan, settings).unwrap();
        let mut w_refs = Vec::new();
        let specs: &[(Vec<usize>, f32, f32)] = if fuse_ab {
            &[
                (vec![256, 4], 0.3, 0.0),
                (vec![256, 4], 0.3, 0.0),
                (vec![512, 4], 0.3, 0.0),
                (vec![128], 0.2, 0.5),
                (vec![4], 0.5, -0.2),
                (vec![4], 0.4, -1.5),
            ]
        } else {
            &[
                (vec![256, 4], 0.3, 0.0),
                (vec![256, 4], 0.3, 0.0),
                (vec![512, 4], 0.3, 0.0),
                (vec![128], 0.2, 0.5),
            ]
        };
        for (id, (shape, sc, bi)) in specs.iter().enumerate() {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| bi + rng.draw() * sc).collect();
            let bytes = w_form.pack(&vals);
            w_refs.push(Tensor::f32(shape.clone(), w_form.unpack_all(&bytes)));
            runner
                .load_weight(id as u32, &Weight::Packed(w_form, bytes))
                .unwrap();
        }
        let mut store = Store::default();
        for &(slot, pos) in &[(0u32, 0u32), (0, 1), (1, 0), (0, 2), (1, 1), (0, 3)] {
            let ins = vec![
                draw_f32(vec![1, 256], 0.4, 0.0, &mut rng),
                draw_f32(vec![1, 256], 0.4, 0.0, &mut rng),
                draw_f32(vec![1, 512], 0.3, 0.0, &mut rng),
                draw_f32(vec![1, 4], 0.2, -0.3, &mut rng),
                draw_f32(vec![1, 4], 0.2, 0.3, &mut rng),
                draw_f32(vec![1, 4, 128], 0.5, 0.0, &mut rng),
                Tensor::u32(vec![1], vec![slot]),
                Tensor::u32(vec![1], vec![pos]),
            ];
            let want = run_kept(&g, &w_refs, &mut store, 0, &ins).unwrap();
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                cos >= 0.9999 && diff < 1e-3,
                "fuse_ab={fuse_ab} slot={slot} pos={pos} cos={cos} diff={diff}"
            );
        }
    }
}
