use super::*;
use tessera_rule_cases::testing::cuda::step_entry;
const FORM: &str = "trellis_k4_mul1_f16_rot";
fn enable(d: &mut Device) {
    d.knobs.parse("cuda_stacked_trellis:prefill_fp8=1").unwrap();
}
fn graph() -> Graph {
    let mut g = stacked_wo_graph(4, 1024, 4096, Some((128, 512)), true, DType::Bf16);
    g.dims[0] = Dim::bounded(Rows, 16384);
    g
}
#[test]
fn fp8_off_plan_refusal() {
    // Verify raw code-tile slicing on CPU.
    let form = named(FORM).unwrap();
    let mut rng = Noise(0xF810_2711);
    for side in [0, INPUT_SIDE] {
        let (_, w) = pack_trellis_weight(FORM, 3 * 512, 512, side, &mut rng);
        let Weight::Packed(_, bytes) = w else {
            unreachable!()
        };
        let full = form.unpack_all(&bytes);
        for batch in 0..3 {
            let first = batch * 512 + 128;
            let part = form.unpack_all(&packed_slice(&bytes, 1536, 512, first, 256, side));
            assert_eq!(part, full[first * 512..(first + 256) * 512]);
        }
    }
    // Require the dense FP8 reference, not a fallback.
    for io in [BF16_FORM, F32_FORM] {
        let mut d = gb10_dev(form, io, Compute::Bf16);
        d.knobs.parse("trellis_turned:prefill_tile=128").unwrap();
        d.knobs.parse("trellis_turned:mx8_f16=1").unwrap();
        let g = tessera_testkit::graphs::linear(&[Dim::bounded(Rows, 4096)], 512, 256);
        let p = lower(&g, 0, &[(Rows, 4096)], &d).unwrap();
        assert_eq!(p.steps.len(), 2);
        assert_eq!(step_entry(&p.steps[0]), "dtr_prep");
        assert_eq!(step_entry(&p.steps[1]), "dtr_pre_m1f_16");
    }
    let g = graph();
    let d = gb10_dev(named(FORM).unwrap(), BF16_FORM, Compute::Bf16);
    let mut off = d.clone();
    off.knobs
        .parse("cuda_stacked_trellis:prefill_fp8=0")
        .unwrap();
    let mut on = d.clone();
    enable(&mut on);
    let mut full = stacked_wo_graph(4, 1024, 4096, None, true, DType::Bf16);
    full.dims[0] = Dim::bounded(Rows, 8192);
    let fb = lower(&full, 0, &[(Rows, 8192)], &on).unwrap();
    assert_eq!(fb.steps.len(), 2);
    assert_eq!(fb.steps[0].write.bytes(), 136 * 1024 * 1024);
    for rows in [1, 2047, 2048, 2049, 3072, 4095, 4096, 4097, 8192] {
        let a = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
        let b = lower(&g, 0, &[(Rows, rows)], &off).unwrap();
        assert_eq!(a.steps, b.steps);
        assert_eq!(a.buffers, b.buffers);
        assert_eq!(a.scratch(), b.scratch());
        assert_eq!(a.steps.len(), 1);
        assert!(
            a.steps[0]
                .kernel
                .source()
                .entry()
                .starts_with("ds41_sttr_t")
        );
        let c = lower(&g, 0, &[(Rows, rows)], &on).unwrap();
        if rows >= 2048 && rows % 128 == 0 {
            assert_eq!(
                c.steps.len(),
                2,
                "{:?}",
                c.steps
                    .iter()
                    .map(|s| (
                        s.rule,
                        s.kernel.name(),
                        s.kernel.source().entry().to_string()
                    ))
                    .collect::<Vec<_>>()
            );
            assert_eq!(step_entry(&c.steps[0]), "ds41_sttr_fp8_prep_v1");
            assert_eq!(step_entry(&c.steps[1]), "ds41_sttr_fp8_mma_v1");
            assert_eq!(c.steps[0].write.bytes(), 4 * rows as usize * 4096 * 17 / 16);
        } else {
            assert_eq!(a.steps, c.steps);
            assert_eq!(a.buffers, c.buffers);
        }
    }
}

#[test]
fn fp8_min_rows_plan() {
    let g = graph();
    let mut default = gb10_dev(named(FORM).unwrap(), BF16_FORM, Compute::Bf16);
    enable(&mut default);
    let mut explicit = default.clone();
    explicit
        .knobs
        .parse("cuda_stacked_trellis:prefill_fp8_min_rows=2048")
        .unwrap();
    let mut higher_min = default.clone();
    higher_min
        .knobs
        .parse("cuda_stacked_trellis:prefill_fp8_min_rows=4096")
        .unwrap();
    for rows in [1024, 2048, 2049, 3072, 4096, 4097, 8192, 16384] {
        let a = lower(&g, 0, &[(Rows, rows)], &default).unwrap();
        let b = lower(&g, 0, &[(Rows, rows)], &explicit).unwrap();
        assert_eq!(a.steps, b.steps);
        assert_eq!(a.buffers, b.buffers);
        assert_eq!(a.scratch(), b.scratch());
        let c = lower(&g, 0, &[(Rows, rows)], &higher_min).unwrap();
        let fp8 = rows >= 4096 && rows % 128 == 0;
        assert_eq!(c.steps.len(), if fp8 { 2 } else { 1 }, "rows={rows}");
        if fp8 {
            assert_eq!(step_entry(&c.steps[0]), "ds41_sttr_fp8_prep_v1");
            assert_eq!(step_entry(&c.steps[1]), "ds41_sttr_fp8_mma_v1");
        }
        assert_eq!(
            a.steps.len(),
            if rows >= 2048 && rows % 128 == 0 {
                2
            } else {
                1
            }
        );
        if !(2048..4096).contains(&rows) {
            assert_eq!(a.steps, c.steps);
            assert_eq!(a.buffers, c.buffers);
        }
    }
}

#[test]
#[ignore = "offline CUDA compiler gate, explicitly selected; never opens a GPU"]
fn fp8_sm121_zero_spills() {
    for io in [BF16_FORM, F32_FORM] {
        let mut d = gb10_dev(named(FORM).unwrap(), io, Compute::Bf16);
        enable(&mut d);
        let dtype = if io.name() == "bf16" {
            DType::Bf16
        } else {
            DType::F32
        };
        let mut g = stacked_wo_graph(4, 1024, 4096, Some((128, 512)), true, dtype);
        g.dims[0] = Dim::bounded(Rows, 8192);
        let p = lower(&g, 0, &[(Rows, 8192)], &d).unwrap();
        assert_eq!(p.steps.len(), 2);
        let Source::Fixed { entry, text } = p.steps[0].kernel.source() else {
            panic!("fixed CUDA source required")
        };
        let out = compile_zero_spill("sm_121a", entry, text[Backend::Cuda]).unwrap();
        for name in ["ds41_sttr_fp8_prep_v1", "ds41_sttr_fp8_mma_v1"] {
            assert!(out.contains(&format!("Function properties for {name}")));
        }
        let mut entries: Vec<_> = out
            .lines()
            .filter(|l| l.contains("Compiling entry function"))
            .filter_map(|l| l.split('\'').nth(1))
            .collect();
        entries.sort_unstable();
        assert_eq!(
            entries,
            [
                "ds41_sttr_fp8_mma_v1",
                "ds41_sttr_fp8_prep_v1",
                "dtr_prep",
                "dtr_reduce_epi"
            ]
        );
        eprintln!("IO={}\n{out}", io.name());
    }
}

// Reframe complete 128x128 code tiles, without decoding/requantizing weights.
fn packed_slice(
    src: &[u8],
    total_n: usize,
    k: usize,
    first: usize,
    n: usize,
    side: u32,
) -> Vec<u8> {
    let code = n * k / 2;
    let mut dst = alloc_packed(k, n, side, code + 2 * k + 2 * n);
    for ob in 0..n / 128 {
        for ib in 0..k / 128 {
            let index = |o: usize, width: usize| {
                if side == INPUT_SIDE {
                    ib * (width / 128) + o
                } else {
                    o * (k / 128) + ib
                }
            };
            let a = trellis::HEAD + index(first / 128 + ob, total_n) * 8192;
            let b = trellis::HEAD + index(ob, n) * 8192;
            dst[b..b + 8192].copy_from_slice(&src[a..a + 8192]);
        }
    }
    let src_u = trellis::HEAD + total_n * k / 2;
    let dst_u = trellis::HEAD + code;
    dst[dst_u..dst_u + 2 * k].copy_from_slice(&src[src_u..src_u + 2 * k]);
    dst[dst_u + 2 * k..]
        .copy_from_slice(&src[src_u + 2 * k + 2 * first..src_u + 2 * k + 2 * (first + n)]);
    dst
}

fn input_tensor(shape: Vec<usize>, values: Vec<f32>, dtype: DType) -> Tensor {
    match dtype {
        DType::F32 => Tensor::f32(shape, values),
        DType::Bf16 => Tensor::from_bytes(shape, dtype, &BF16_FORM.pack(&values)),
        _ => panic!("unexpected floating input dtype {dtype:?}"),
    }
}
fn output_values(t: &Tensor) -> Vec<f32> {
    match t.dtype() {
        DType::F32 => t.floats().unwrap().to_vec(),
        DType::Bf16 => BF16_FORM.unpack_all(t.bytes()),
        _ => panic!("unexpected floating output dtype {:?}", t.dtype()),
    }
}

#[test]
#[ignore = "requires explicit GPU authorization; exact dense-FP8 slice oracle"]
fn fp8_dense_slice_bits() {
    assert_eq!(
        picked(),
        Some(Backend::Cuda),
        "CUDA required; do not report a skipped parity test as PASS"
    );
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .expect("CUDA settings");
    let probe_g = stacked_wo_graph(1, 128, 128, None, false, DType::F32);
    let probe = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let form = named(FORM).unwrap();
    let (k, first) = (512usize, 128usize);
    let mut rng = Noise(0xF810_2710);
    for (b, br, n, rows, side, perm, io) in [
        (8usize, 1280, 1024, 2048, INPUT_SIDE, true, BF16_FORM),
        (3, 512, 256, 2048, 0, true, BF16_FORM),
        (3, 512, 256, 3072, INPUT_SIDE, false, F32_FORM),
        (3, 512, 256, 4096, 0, true, BF16_FORM),
        (3, 512, 256, 4096, INPUT_SIDE, true, BF16_FORM),
        (3, 512, 256, 4096, 0, false, F32_FORM),
        (3, 512, 256, 4096, INPUT_SIDE, false, F32_FORM),
        (3, 1280, 1024, 8192, INPUT_SIDE, true, BF16_FORM),
    ] {
        let (_, w) = pack_trellis_weight(FORM, b * br, k, side, &mut rng);
        let Weight::Packed(_, ref bytes) = w else {
            unreachable!()
        };
        let x: Vec<f32> = io.roundtrip(
            &(0..b * rows * k)
                .map(|_| rng.draw() * 0.5)
                .collect::<Vec<_>>(),
        );
        let mut sg = stacked_wo_graph(
            b as u64,
            br as u64,
            k as u64,
            Some((first as u64, n as u64)),
            perm,
            if io.name() == "bf16" {
                DType::Bf16
            } else {
                DType::F32
            },
        );
        sg.dims[0] = Dim::bounded(Rows, rows as u64);
        let mut dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(form).activations(io).outputs(io))
            .with_compute(Compute::Bf16);
        enable(&mut dev);
        let sp = lower(&sg, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(sp.steps.len(), 2);
        assert_eq!(step_entry(&sp.steps[1]), "ds41_sttr_fp8_mma_v1");
        let input_type = sp.inputs[0].form.dtype();
        let mut exe = open(sp, &settings).unwrap();
        exe.load_weight(0, &w).unwrap();
        let shape = if perm {
            vec![rows, b, k]
        } else {
            vec![b, rows, k]
        };
        let xt = input_tensor(shape, x.clone(), input_type);
        let result = exe.run(&[xt.view()]).unwrap().remove(0);
        let got = output_values(&result);
        for batch in 0..b {
            let sliced = packed_slice(bytes, b * br, k, batch * br + first, n, side);
            let dg = tessera_testkit::graphs::linear(
                &[Dim::bounded(Rows, rows as u64)],
                k as u64,
                n as u64,
            );
            let mut dd = dev.clone();
            dd.knobs.parse("trellis_turned:prefill_tile=128").unwrap();
            dd.knobs.parse("trellis_turned:mx8_f16=1").unwrap();
            let dp = lower(&dg, 0, &[(Rows, rows as u64)], &dd).unwrap();
            assert_eq!(dp.steps.len(), 2);
            assert_eq!(step_entry(&dp.steps[0]), "dtr_prep");
            assert_eq!(step_entry(&dp.steps[1]), "dtr_pre_m1f_16");
            let dense_input_type = dp.inputs[0].form.dtype();
            let mut de = open(dp, &settings).unwrap();
            de.load_weight(0, &Weight::Packed(form, sliced)).unwrap();
            let dx = (0..rows)
                .flat_map(|r| {
                    let off = if perm {
                        (r * b + batch) * k
                    } else {
                        (batch * rows + r) * k
                    };
                    x[off..off + k].iter().copied()
                })
                .collect();
            let dxt = input_tensor(vec![rows, k], dx, dense_input_type);
            let dr = de.run(&[dxt.view()]).unwrap().remove(0);
            for (i, &v) in output_values(&dr).iter().enumerate() {
                let (r, c) = (i / n, i % n);
                let off = if perm {
                    (r * b + batch) * n + c
                } else {
                    (batch * rows + r) * n + c
                };
                assert_eq!(
                    got[off].to_bits(),
                    v.to_bits(),
                    "n={n} rows={rows} side={side} perm={perm} batch={batch} r={r} c={c}"
                );
            }
            eprintln!(
                "SLICE_BITS_PASS groups={b} n={n} rows={rows} k={k} first={first} side={side} perm={perm} io={} batch={batch} compared={}",
                io.name(),
                rows * n
            );
        }
    }
}
