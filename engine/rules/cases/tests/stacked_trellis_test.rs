//! Stacked trellis lowering, compiler, and CUDA parity tests.

use tessera_cuda_stacked_trellis as _;
use tessera_hca as _;
use tessera_kernels as _;
use tessera_linear as _;

use std::collections::BTreeSet;
use std::process::Command;
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, F16, Graph, Node, NodeId, Op, PathSeg, Placement, TensorType, View,
    Weight as GWeight,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, Pins, named};
use tessera_lower::{Compute, Device, Limits, Source, Weight, lower};
use tessera_mem::trellis::{self, INPUT_SIDE, alloc_packed, parse_form_any};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};

fn gb10_dev(form: &'static dyn Load, io: &'static dyn Load, comp: Compute) -> Device {
    let p = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "GB10".into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        },
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    });
    let mut d = Device::default()
        .on(p)
        .pinned(Pins::all(form).activations(io).outputs(io))
        .with_compute(comp);
    d.platform.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    d
}

fn push_op(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn stacked_wo_graph(
    batches: u64,
    block_rows: u64,
    k: u64,
    slice: Option<(u64, u64)>,
    permute: bool,
    dtype: DType,
) -> Graph {
    let n = slice.map_or(block_rows, |(_, len)| len);
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let in_ty = if permute {
        TensorType::new(vec![Rows.into(), batches.into(), k.into()], dtype)
    } else {
        TensorType::new(vec![batches.into(), Rows.into(), k.into()], dtype)
    };
    let x = push_op(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        in_ty.clone(),
    );
    let w_ty = TensorType::new(vec![(batches * block_rows).into(), k.into()], DType::F32);
    g.weights.push(GWeight {
        path: vec![PathSeg::Field("wo_a".into())],
        ty: w_ty.clone(),
    });
    let w = push_op(&mut g, Op::Weight(0), Vec::new(), w_ty);
    let wr = push_op(
        &mut g,
        Op::View(View::Reshape(
            vec![batches.into(), block_rows.into(), k.into()].into(),
        )),
        vec![w],
        TensorType::new(
            vec![batches.into(), block_rows.into(), k.into()],
            DType::F32,
        ),
    );
    let w_use = match slice {
        Some((start, len)) => push_op(
            &mut g,
            Op::View(View::Slice {
                axis: 1,
                start: DimExpr::Const(start),
                len: DimExpr::Const(len),
            }),
            vec![wr],
            TensorType::new(vec![batches.into(), len.into(), k.into()], DType::F32),
        ),
        None => wr,
    };
    let xp = if permute {
        push_op(
            &mut g,
            Op::View(View::Permute(vec![1, 0, 2])),
            vec![x],
            TensorType::new(vec![batches.into(), Rows.into(), k.into()], dtype),
        )
    } else {
        x
    };
    let mm = push_op(
        &mut g,
        Op::Matmul,
        vec![xp, w_use],
        TensorType::new(vec![batches.into(), Rows.into(), n.into()], dtype),
    );
    let out = if permute {
        push_op(
            &mut g,
            Op::View(View::Permute(vec![1, 0, 2])),
            vec![mm],
            TensorType::new(vec![Rows.into(), batches.into(), n.into()], dtype),
        )
    } else {
        mm
    };
    tessera_rule_cases::testing::stacked::finish(&mut g, vec![in_ty], out);
    g
}

fn pack_trellis_weight(
    form_name: &str,
    out_rows: usize,
    inp: usize,
    side: u32,
    rng: &mut Noise,
) -> (Tensor, Weight) {
    let form = named(form_name).unwrap();
    let rotated = form_name.ends_with("_rot");
    let base_name = form_name.strip_suffix("_rot").unwrap_or(form_name);
    let (k2, book) = parse_form_any(base_name).unwrap();
    let code_bytes = if book == trellis::Q7X_BOOK {
        out_rows * inp * k2 as usize / 32
    } else {
        out_rows * inp * k2 as usize / 16
    };
    let body = if rotated {
        code_bytes + 2 * inp + 2 * out_rows
    } else {
        code_bytes
    };
    let mut buf = alloc_packed(inp, out_rows, side, body);
    for b in &mut buf[trellis::HEAD..trellis::HEAD + code_bytes] {
        *b = rng.word() as u8;
    }
    if rotated {
        let suh_off = trellis::HEAD + code_bytes;
        let svh_off = suh_off + 2 * inp;
        for i in 0..inp {
            let v = F16::from(0.5 + rng.draw() * 0.4).0.to_le_bytes();
            buf[suh_off + 2 * i..suh_off + 2 * i + 2].copy_from_slice(&v);
        }
        for i in 0..out_rows {
            let v = F16::from(0.5 + rng.draw() * 0.4).0.to_le_bytes();
            buf[svh_off + 2 * i..svh_off + 2 * i + 2].copy_from_slice(&v);
        }
    }
    let unpacked = form.unpack_all(&buf);
    (
        Tensor::f32(vec![out_rows, inp], unpacked),
        Weight::Packed(form, buf),
    )
}

#[test]
fn ds41_stacked_trellis_lowering() {
    let g = stacked_wo_graph(4, 1024, 4096, None, true, DType::Bf16);
    for form_name in [
        "trellis_k3_pmul1x_f16_rot",
        "trellis_k4_pmul1x_f16_rot",
        "trellis_k4p5_pmul1x_f16_rot",
        "trellis_k4_mul1_f16_rot",
        "trellis_k5_mul1_f16_rot",
        "trellis_k6_mul1_f16_rot",
        "trellis_k1_q7x_rot",
        "trellis_k4_pmul1x_f16",
    ] {
        let form = named(form_name).unwrap();
        let dev = gb10_dev(form, BF16_FORM, Compute::Bf16);
        for (rows, want) in [
            (1u64, "ds41_sttr_t1s"),
            (6, "ds41_sttr_t1s"),
            (8, "ds41_sttr_t1s"),
            (16, "ds41_sttr_t2s"),
            (24, "ds41_sttr_t4s"),
            (64, "ds41_sttr_t4"),
            (2048, "ds41_sttr_t4"),
        ] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(
                plan.steps.len(),
                1,
                "{form_name} rows={rows} steps={}",
                plan.steps.len()
            );
            assert_eq!(
                plan.steps[0].rule, "cuda_stacked_trellis",
                "{form_name} rows={rows}"
            );
            assert_eq!(
                plan.steps[0].kernel.source().entry(),
                want,
                "{form_name} rows={rows}"
            );
        }
    }
    // Sliced & unpermuted rotated trellis.
    let g_sl = stacked_wo_graph(4, 1024, 4096, Some((256, 512)), false, DType::F32);
    let f = named("trellis_k4_pmul1x_f16_rot").unwrap();
    let p_sl = lower(
        &g_sl,
        0,
        &[(Rows, 6)],
        &gb10_dev(f, F32_FORM, Compute::Bf16),
    )
    .unwrap();
    assert_eq!(p_sl.steps.len(), 1);
    assert_eq!(p_sl.steps[0].rule, "cuda_stacked_trellis");
}

#[test]
fn trellis_tp2_lowering() {
    // TP=2 splits eight groups into four groups per rank.
    let mut g = stacked_wo_graph(8, 1024, 4096, None, true, DType::Bf16);
    g.weights[0].ty.placement = Placement::split(0);
    g.nodes[0].ty.placement = Placement::split(1); // Input [Rows, 8, 4096] split on OGroups axis 1
    g.nodes[1].ty.placement = Placement::split(0); // Weight [8192, 4096] split on axis 0
    g.nodes[2].ty.placement = Placement::split(0); // Reshape [8, 1024, 4096] split on axis 0
    g.nodes[3].ty.placement = Placement::split(0); // Permute [8, Rows, 4096] split on axis 0
    g.nodes[4].ty.placement = Placement::split(0); // Matmul [8, Rows, 1024] split on axis 0
    g.nodes[5].ty.placement = Placement::split(1); // Output Permute [Rows, 8, 1024] split on axis 1
    g.entries[0].inputs[0].ty.placement = Placement::split(1);

    for (form_name, want_rule) in [
        ("trellis_k4_pmul1x_f16_rot", "cuda_stacked_trellis"),
        ("trellis_k3_pmul1x_f16_rot", "cuda_stacked_trellis"),
    ] {
        let form = named(form_name).unwrap();
        for rank in [0u32, 1u32] {
            let dev = gb10_dev(form, BF16_FORM, Compute::Bf16)
                .ranked(vec![0, 1])
                .as_rank(rank);
            for rows in [1u64, 6, 16, 64] {
                let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_eq!(plan.steps.len(), 1, "{form_name} rank={rank} rows={rows}");
                assert_eq!(
                    plan.steps[0].rule, want_rule,
                    "{form_name} rank={rank} rows={rows}"
                );
            }
        }
    }

    // Reject unaligned rotated reshapes.
    let g_bad = stacked_wo_graph(4, 100, 4096, None, true, DType::Bf16);
    let f = named("trellis_k4_pmul1x_f16_rot").unwrap();
    let err = lower(
        &g_bad,
        0,
        &[(Rows, 1)],
        &gb10_dev(f, BF16_FORM, Compute::Bf16),
    );
    assert!(err.is_err(), "expected unaligned rotated reshape to error");
}

fn compile_zero_spill(arch: &str, tag: &str, cu_src: &str) -> Result<String, String> {
    let legacy = matches!(arch, "sm_70" | "sm_75");
    let nvcc = if legacy { "nvcc-12.8" } else { "nvcc" };
    let ptxas = if legacy { "ptxas-12.8" } else { "ptxas" };
    let dir = std::path::Path::new("/tmp").join(format!("tessera_{arch}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let safe: String = tag
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let cu = dir.join(format!("{safe}.cu"));
    let ptx = dir.join(format!("{safe}.ptx"));
    let cubin = dir.join(format!("{safe}.cubin"));
    std::fs::write(&cu, cu_src).unwrap();
    let out = Command::new(nvcc)
        .args(["-ptx", &format!("-arch={arch}"), "-DTESSERA_CUDA", "-o"])
        .arg(&ptx)
        .arg(&cu)
        .output()
        .unwrap();
    if !out.status.success() {
        let _ = std::fs::remove_file(&cu);
        return Err(format!(
            "{tag}: nvcc failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let pout = Command::new(ptxas)
        .args(["--gpu-name", arch, "-v", "-o"])
        .arg(&cubin)
        .arg(&ptx)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&pout.stderr).to_string();
    let sass_err = if arch == "sm_121a" && pout.status.success() {
        let sout = Command::new("cuobjdump")
            .args(["--dump-sass"])
            .arg(&cubin)
            .output()
            .unwrap();
        let sass = String::from_utf8_lossy(&sout.stdout);
        let odd_ur = sass.lines().find(|l| {
            [
                "desc[UR1]",
                "desc[UR3]",
                "desc[UR5]",
                "desc[UR7]",
                "desc[UR9]",
            ]
            .iter()
            .any(|p| l.contains(p))
        });
        odd_ur.map(|l| format!("{tag}: odd uniform-register descriptor in sm_121a SASS: {l}"))
    } else {
        None
    };
    let _ = std::fs::remove_file(&cu);
    let _ = std::fs::remove_file(&ptx);
    let _ = std::fs::remove_file(&cubin);
    if !pout.status.success() {
        return Err(format!("{tag}: ptxas failed:\n{stderr}"));
    }
    if let Some(e) = sass_err {
        return Err(e);
    }
    for line in stderr.lines() {
        if line.contains("bytes lmem") && !line.contains("0 bytes lmem") {
            return Err(format!("{tag}: non-zero lmem on {arch}:\n{stderr}"));
        }
        if line.contains("spill stores")
            && !line.contains("0 bytes spill stores, 0 bytes spill loads")
        {
            return Err(format!("{tag}: SPILL detected on {arch}:\n{stderr}"));
        }
    }
    Ok(stderr)
}

fn summarize_ptxas(arch: &str, tag: &str, stderr: &str) -> usize {
    let mut cur = String::new();
    let mut entries = 0usize;
    for line in stderr.lines() {
        if let Some(rest) = line.split("Compiling entry function '").nth(1)
            && let Some(name) = rest.split('\'').next()
        {
            cur = name.to_string();
        } else if line.contains("Used ") && line.contains("registers") {
            entries += 1;
            eprintln!("[{arch} OK] {tag}::{cur}: {}", line.trim());
        }
    }
    entries
}

fn trellis_zero_spill(arch: &str) {
    let g_bf16 = stacked_wo_graph(4, 1024, 4096, None, true, DType::Bf16);
    let g_f32 = stacked_wo_graph(4, 1024, 4096, None, true, DType::F32);
    let mut seen_src = BTreeSet::new();
    let mut checked = 0usize;
    let mut failures = Vec::new();

    // All cuda_stacked_trellis variants (pmul1x-f16, mul1-f16, q7x, rotated & plain, split & non-split).
    let g_k128_bf16 = stacked_wo_graph(4, 1024, 128, None, true, DType::Bf16);
    for form_name in [
        "trellis_k3_pmul1x_f16_rot",
        "trellis_k4_pmul1x_f16_rot",
        "trellis_k4p5_pmul1x_f16_rot",
        "trellis_k4_mul1_f16_rot",
        "trellis_k5_mul1_f16_rot",
        "trellis_k6_mul1_f16_rot",
        "trellis_k1_q7x_rot",
        "trellis_k4_pmul1x_f16",
    ] {
        let form = named(form_name).unwrap();
        for (g, io) in [(&g_bf16, BF16_FORM), (&g_f32, F32_FORM)] {
            let dev = gb10_dev(form, io, Compute::Bf16);
            for rows in [1u64, 16, 24, 64] {
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                let step = &plan.steps[0];
                assert_eq!(step.rule, "cuda_stacked_trellis");
                if let Source::Fixed { entry, text } = step.kernel.source() {
                    let src = text[Backend::Cuda].to_string();
                    if seen_src.insert(src.clone()) {
                        let tag = format!("{form_name}_{entry}_{}", io.name());
                        match compile_zero_spill(arch, &tag, &src) {
                            Ok(out) => checked += summarize_ptxas(arch, &tag, &out),
                            Err(e) => failures.push(e),
                        }
                    }
                }
            }
        }
        // Also cover non-split ds41_sttr_t1 and ds41_sttr_t2 (k=128 forces ks=1).
        let dev_bf = gb10_dev(form, BF16_FORM, Compute::Bf16);
        for rows in [1u64, 16] {
            let plan = lower(&g_k128_bf16, 0, &[(Rows, rows)], &dev_bf).unwrap();
            let step = &plan.steps[0];
            assert_eq!(step.rule, "cuda_stacked_trellis");
            if let Source::Fixed { entry, text } = step.kernel.source() {
                let src = text[Backend::Cuda].to_string();
                if seen_src.insert(src.clone()) {
                    let tag = format!("{form_name}_{entry}_bf16");
                    match compile_zero_spill(arch, &tag, &src) {
                        Ok(out) => checked += summarize_ptxas(arch, &tag, &out),
                        Err(e) => failures.push(e),
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} spill/compile failure(s):\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
    assert_eq!(checked, seen_src.len(), "one entry per compiled source");
    assert!(
        checked >= 80,
        "trellis compile coverage decreased: {checked}"
    );
}

macro_rules! compiler_tests {
    ($($name:ident: $arch:literal),+ $(,)?) => {$(
        #[test]
        #[ignore = "offline CUDA compiler gate, selected separately"]
        fn $name() {
            trellis_zero_spill($arch);
        }
    )+};
}

compiler_tests! {
    trellis_sm70_zero_spill: "sm_70",
    trellis_sm75_zero_spill: "sm_75",
    trellis_sm80_zero_spill: "sm_80",
    trellis_sm86_zero_spill: "sm_86",
    trellis_sm89_zero_spill: "sm_89",
    trellis_sm90_zero_spill: "sm_90",
    trellis_sm100_zero_spill: "sm_100",
    trellis_sm103_zero_spill: "sm_103",
    trellis_sm110_zero_spill: "sm_110",
    trellis_sm120_zero_spill: "sm_120",
    trellis_sm121a_zero_spill: "sm_121a",
}

fn parity_metrics(actual: &[f32], reference: &[f32]) -> (f64, f64) {
    assert_eq!(actual.len(), reference.len());
    let (mut dot, mut aa, mut bb, mut error) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in actual.iter().zip(reference) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        aa += a * a;
        bb += b * b;
        error += (a - b) * (a - b);
    }
    assert!(aa > 0.0 && bb > 0.0);
    let metrics = (dot / (aa * bb).sqrt(), (error / bb).sqrt());
    assert!(metrics.0.is_finite() && metrics.1.is_finite());
    metrics
}

#[test]
fn stacked_trellis_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = stacked_wo_graph(4, 128, 256, None, true, DType::F32);
    let probe = lower(&g0, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0x5452_57AC);
    for ((form_name, b, br, k, slice, perm, side, rows, bf16), off) in [
        (
            "trellis_k4_pmul1x_f16_rot",
            4u64,
            1024u64,
            4096u64,
            None,
            true,
            0u32,
            1u64,
            true,
        ),
        (
            "trellis_k4_pmul1x_f16_rot",
            4,
            1024,
            4096,
            None,
            true,
            0,
            6,
            true,
        ),
        (
            "trellis_k4_pmul1x_f16_rot",
            4,
            1024,
            4096,
            None,
            true,
            0,
            16,
            true,
        ),
        (
            "trellis_k4_pmul1x_f16_rot",
            4,
            1024,
            4096,
            None,
            true,
            0,
            64,
            true,
        ),
        (
            "trellis_k3_pmul1x_f16_rot",
            4,
            256,
            512,
            None,
            true,
            0,
            6,
            true,
        ),
        (
            "trellis_k4p5_pmul1x_f16_rot",
            4,
            256,
            512,
            None,
            true,
            0,
            6,
            true,
        ),
        (
            "trellis_k5_mul1_f16_rot",
            4,
            256,
            512,
            None,
            true,
            0,
            8,
            false,
        ),
        (
            "trellis_k6_mul1_f16_rot",
            4,
            256,
            512,
            None,
            true,
            0,
            16,
            true,
        ),
        ("trellis_k1_q7x_rot", 4, 256, 512, None, true, 0, 6, true),
        (
            "trellis_k4_pmul1x_f16_rot",
            4,
            256,
            512,
            Some((128, 128)),
            false,
            INPUT_SIDE,
            12,
            false,
        ),
        ("trellis_k4_pmul1x_f16", 4, 256, 512, None, true, 0, 6, true),
        (
            "trellis_k4_pmul1x_f16",
            4,
            256,
            512,
            None,
            false,
            INPUT_SIDE,
            35,
            false,
        ),
    ]
    .into_iter()
    .chain([1, 6, 16, 24, 64].map(|rows| {
        (
            "trellis_k4_mul1_f16_rot",
            4,
            1024,
            4096,
            None,
            true,
            0,
            rows,
            true,
        )
    }))
    .map(|case| (case, false))
    .chain([6, 64].map(|rows| {
        (
            (
                "trellis_k4_mul1_f16_rot",
                4,
                1024,
                4096,
                None,
                true,
                0,
                rows,
                true,
            ),
            true,
        )
    })) {
        let g = stacked_wo_graph(b, br, k, slice, perm, DType::F32);
        let form = named(form_name).unwrap();
        let io = if bf16 { BF16_FORM } else { F32_FORM };
        let mut dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(form).activations(io).outputs(io))
            .with_compute(Compute::Bf16);
        if off {
            dev.knobs.parse("cuda_stacked_trellis:enabled=0").unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .any(|st| st.rule == "cuda_stacked_trellis"),
            !off,
            "{form_name} rows={rows} off={off}: rules={:?}",
            plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
        );
        let (wr, w) = pack_trellis_weight(form_name, (b * br) as usize, k as usize, side, &mut rng);
        let x_raw: Vec<f32> = (0..(rows * b * k) as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let x_shape = if perm {
            vec![rows as usize, b as usize, k as usize]
        } else {
            vec![b as usize, rows as usize, k as usize]
        };
        let x_t = Tensor::f32(
            x_shape,
            if bf16 {
                BF16_FORM.roundtrip(&x_raw)
            } else {
                x_raw
            },
        );
        let want = run(&g, &[wr], 0, std::slice::from_ref(&x_t)).unwrap();
        let mut exe = open(plan, &settings).unwrap();
        exe.load_weight(0, &w).unwrap();
        let got = exe.run(&[x_t.view()]).unwrap().remove(0);
        let actual = got.floats().unwrap();
        let reference = want[0].floats().unwrap();
        let width = slice.map_or(br, |(_, len)| len) as usize;
        let cos = parity_metrics(actual, reference).0;
        assert_eq!(actual.len() % width, 0);
        assert_eq!(width % 128, 0);
        let mut row_min = 1.0f64;
        let mut block_min = 1.0f64;
        let mut block_error_max = 0.0f64;
        for (a, b) in actual
            .chunks_exact(width)
            .zip(reference.chunks_exact(width))
        {
            let row_cos = parity_metrics(a, b).0;
            assert!(row_cos.is_finite());
            row_min = row_min.min(row_cos);
            for (a, b) in a.as_chunks::<128>().0.iter().zip(b.as_chunks::<128>().0) {
                let (block_cos, relative_error) = parity_metrics(a, b);
                block_error_max = block_error_max.max(relative_error);
                assert!(block_cos.is_finite());
                block_min = block_min.min(block_cos);
            }
        }
        eprintln!(
            "TRELLIS_COS_MIN form={form_name} rows={rows} off={off} row={row_min:.9} block128={block_min:.9} whole={cos:.9} rel128_max={block_error_max:.9}"
        );
        assert!(row_min >= 0.99999 && block_min >= 0.99999);
        assert!(block_error_max <= 0.005);

        eprintln!(
            "[trellis] {form_name} side={side} slice={slice:?} perm={perm} rows={rows} bf16={bf16} cos={cos:.7}"
        );
        assert!(
            cos >= 0.99999,
            "trellis {form_name} side={side} slice={slice:?} perm={perm} rows={rows} bf16={bf16}: cos={cos}"
        );
    }
}

#[test]
fn trellis_refusals() {
    let g = stacked_wo_graph(2, 128, 128, None, false, DType::F32);
    for form in [
        "trellis_k4_mul1_f16_rot",
        "trellis_k3_pmul1x_f16_rot",
        "trellis_k1_q7x_rot",
    ] {
        let f = named(form).unwrap();
        let mut off = gb10_dev(f, F32_FORM, Compute::Bf16);
        off.knobs.parse("cuda_stacked_trellis:enabled=0").unwrap();
        let exact = gb10_dev(f, F32_FORM, Compute::Exact);
        let host = Device::default()
            .pinned(Pins::all(f))
            .with_compute(Compute::Exact);
        for (label, dev) in [("off", off), ("exact", exact), ("host", host)] {
            if label == "exact" && form == "trellis_k4_mul1_f16_rot" {
                continue;
            }
            let result = lower(&g, 0, &[(Rows, 2)], &dev);
            let plan = match result {
                Err(e) => {
                    eprintln!("TRELLIS_REFUSAL form={form} mode={label}: {e}");
                    continue;
                }
                Ok(plan) => plan,
            };
            assert!(plan.steps.iter().all(|s| s.rule != "cuda_stacked_trellis"));
            eprintln!(
                "TRELLIS_FALLBACK_RULES form={form} mode={label}: {:?}",
                plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
            );
            let mut rng = Noise(0xA66);
            let (wr, packed) = pack_trellis_weight(form, 256, 128, 0, &mut rng);
            let input = Tensor::f32(vec![2, 2, 128], (0..512).map(|_| rng.draw()).collect());
            let want = run(&g, &[wr], 0, std::slice::from_ref(&input)).unwrap();
            let mut exe =
                tessera_run::testing::lockstep(plan, &tessera_run::testing::host()).unwrap();
            exe.load_weight(0, &packed).unwrap();
            let got = exe.run(&[input.view()]).unwrap().remove(0);
            let mut minimum = 1.0f32;
            for (a, b) in got
                .floats()
                .unwrap()
                .as_chunks::<128>()
                .0
                .iter()
                .zip(want[0].floats().unwrap().as_chunks::<128>().0)
            {
                let cos = cosine_f32(a, b);
                assert!(cos > 0.999, "{form} {label}: {cos}");
                minimum = minimum.min(cos);
            }
            eprintln!("TRELLIS_FALLBACK_HOST form={form} mode={label} block_cos_min={minimum:.9}");
        }
    }
}

mod stacked_sub8bit {
    use super::*;
    mod fp8_test;
}
