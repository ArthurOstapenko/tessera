//! Load, knob and I/O tests for the sunk flash rules.
use tessera_attention as _;
mod common;
use std::collections::HashSet;
use tessera_cuda_rocm_attention::{cuda_sunk_source, rocm_sunk_source};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{DType, Graph, Mask};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, Pins, Site};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Plan, Settings, lower};
use tessera_run::{open, overrides};
use tessera_testkit::graphs::with_bf16_x;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn rocm_rdna3() -> Platform {
    common::test_platform("rocm", "gfx1151", 64 << 10)
}

fn sunk_graph(c: u64, h: u64, kh: u64, w: u64, m: Mask, rw: u64, fr: bool) -> Graph {
    common::ragged_graph(common::RaggedCase(2, c, h, kh, w, m, 2, rw, fr), false, 512)
}

fn cuda_gpu(arch: &str) -> Platform {
    common::test_platform("cuda", arch, 96 << 10)
}

fn cuda_dev(plat: Platform, c: Compute, kv: &'static dyn Load) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .with_compute(c)
        .pinned(Pins::default().kept(kv))
}

#[test]
fn cuda_sunk_selection() {
    assert!(!rocm_sunk_source(32).is_empty() && !cuda_sunk_source(32).is_empty());
    let g256 = common::kept_graph_seqs(2, Mask::Causal, 256, 256, 256, true);
    let bf = Compute::Bf16;
    let (r_cu, r_fb) = ("flash_sunk_cuda", "flash_sunk_cuda_fallback");
    // Modeled BK and load_key match native FP8 vs fallback arch.
    let sizes128 = [(Context, 128), (Rows, 128)];
    let pick_step = |plat: Platform, rule: &str| {
        let p = lower(&g256, 0, &sizes128, &cuda_dev(plat, bf, FP8_FORM)).unwrap();
        common::rule_step(&p, rule, None).clone()
    };
    let mut gb10 = cuda_gpu("sm_121");
    gb10.name = "NVIDIA GB10".into();
    let s_fp8 = pick_step(gb10.clone(), r_cu);
    let s_fb = pick_step(cuda_gpu("sm_80"), r_fb);
    let s_ada = pick_step(cuda_gpu("sm_89"), r_fb);
    assert_eq!(&*s_fp8.kernel.entry(), "cuda_flash_sunk_v2_256_fp8");
    assert_eq!(&*s_fb.kernel.entry(), "cuda_flash_sunk_v2_256_fp8_bf16");
    assert_eq!(&*s_ada.kernel.entry(), "cuda_flash_sunk_v2_256_fp8_bf16");
    assert_eq!(s_fp8.kernel.load(128 * 24 * 256).unwrap().trips, 2.0);
    assert_eq!(s_fb.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_eq!(s_ada.kernel.load(128 * 24 * 256).unwrap().trips, 8.0);
    assert_ne!(s_fp8.kernel.load_key(), s_fb.kernel.load_key());
    assert_eq!(s_fb.kernel.load_key(), s_ada.kernel.load_key());
    // Distinct keys across 4 I/O ABIs for BF16/FP8 KV.
    for (dim, kv, prefix) in [
        (64u64, BF16_FORM, "cuda_flash_sunk_v2_64_bf16"),
        (128u64, BF16_FORM, "cuda_flash_sunk_v2_128_bf16"),
        (128u64, FP8_FORM, "cuda_flash_sunk_v2_128_fp8"),
        (256u64, BF16_FORM, "cuda_flash_sunk_v2_256_bf16"),
        (256u64, FP8_FORM, "cuda_flash_sunk_v2_256_fp8"),
    ] {
        let g_base = common::kept_graph_seqs(2, Mask::Causal, 256, 256, dim, true);
        let g_xbf16 = with_bf16_x(g_base.clone());
        let (mut seen_ovr, mut seen_keys) = (HashSet::new(), HashSet::new());
        for (x_bf16, y_bf16, suffix) in [
            (false, false, ""),
            (true, false, "_xbf16"),
            (false, true, "_ybf16"),
            (true, true, "_xbf16_ybf16"),
        ] {
            let want_entry = format!("{prefix}{suffix}");
            let mut pins = Pins::default().kept(kv);
            if y_bf16 {
                pins = pins.site(Site::Attention, BF16_FORM).outputs(BF16_FORM);
            }
            let dev_io = cuda_dev(gb10.clone(), bf, kv).pinned(pins);
            let g = if x_bf16 { &g_xbf16 } else { &g_base };
            let plan_io = lower(g, 0, &sizes128, &dev_io).unwrap();
            let k = &common::rule_step(&plan_io, r_cu, None).kernel;
            let src = k.source();
            let ovr = overrides::entry(&src);
            assert_eq!((&*k.entry(), ovr), (&*want_entry, &*want_entry));
            assert!(seen_ovr.insert(ovr.to_string()) && seen_keys.insert(k.load_key()));
            let fs = [F32_FORM, BF16_FORM];
            assert!(
                k.accepts(0, fs[usize::from(x_bf16)]) && !k.accepts(0, fs[usize::from(!x_bf16)])
            );
            assert!(k.emits(fs[usize::from(y_bf16)]) && !k.emits(fs[usize::from(!y_bf16)]));
        }
        assert_eq!((seen_ovr.len(), seen_keys.len()), (4, 4));
    }
    // BF16 I/O stays off F32 and older FP8 entries.
    for (dim, arch, kv_forms) in [
        (64u64, "sm_121", &[F32_FORM, FP8_FORM][..]),
        (128u64, "sm_121", &[F32_FORM][..]),
        (256u64, "sm_121", &[F32_FORM][..]),
        (256u64, "sm_80", &[FP8_FORM][..]),
        (256u64, "sm_89", &[FP8_FORM][..]),
        (256u64, "sm_90", &[FP8_FORM][..]),
    ] {
        let g_other = common::kept_graph_seqs(2, Mask::Causal, 256, 256, dim, true);
        let g_other = with_bf16_x(g_other);
        for &kv in kv_forms {
            let pins = Pins::default().kept(kv).site(Site::Attention, BF16_FORM);
            let dev = cuda_dev(cuda_gpu(arch), bf, kv).pinned(pins.outputs(BF16_FORM));
            for step in &lower(&g_other, 0, &sizes128, &dev).unwrap().steps {
                if step.rule == r_cu || step.rule == r_fb {
                    assert!(
                        !step.kernel.accepts(0, BF16_FORM) && !step.kernel.emits(BF16_FORM),
                        "unexpected BF16 I/O on {arch} d={dim} kv={}",
                        kv.name(),
                    );
                }
            }
        }
    }
    // Decode rows=1 must stay off flash_sunk_cuda.
    let dec = cuda_dev(gb10, bf, FP8_FORM);
    let plan_dec = lower(&g256, 0, &[(Context, 128), (Rows, 1)], &dec).unwrap();
    assert!(plan_dec.steps.iter().all(|s| s.rule != r_cu));
}

#[test]
fn rocm_rdna4_bk_smem() {
    let r3 = rocm_rdna3();
    let r4 = common::test_platform("rocm", "gfx1201", 64 << 10);
    let g256 = sunk_graph(1024, 16, 4, 256, Mask::Causal, 0, false);
    let low = |g: &Graph, rows, plat| {
        let dev = Device::default().on(plat);
        lower(g, 0, &[(Context, 1024), (Rows, rows)], &dev).unwrap()
    };
    for (plat, want) in [
        (r3.clone(), (65_536.0, 32.0)),
        (r4.clone(), (65_536.0, 32.0)),
    ] {
        let p = low(&g256, 64, plat);
        let load = p.steps[0].kernel.load(0).unwrap();
        assert_eq!((load.group_bytes, load.trips), want);
        assert_eq!(p.steps[0].kernel.needs().group_bytes, want.0 as usize);
    }
    let dev16 = common::with_knobs(
        &Device::default().on(r3.clone()),
        &["flash_sunk_rocm:bk_256=16"],
    );
    let p16 = lower(&g256, 0, &[(Context, 1024), (Rows, 64)], &dev16).unwrap();
    let load16 = p16.steps[0].kernel.load(0).unwrap();
    assert_eq!((load16.group_bytes, load16.trips), (49_152.0, 64.0));
    assert_eq!(p16.steps[0].kernel.needs().group_bytes, 49_152);
    let gk256 = common::kept_graph_seqs(2, Mask::Causal, 1024, 64, 256, false);
    for (plat, want_smem) in [(r3, 42_240), (r4, 50_688)] {
        let p = low(&gk256, 8, plat);
        let dec = p
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("rocm_decode"));
        assert_eq!(dec.unwrap().kernel.needs().group_bytes, want_smem);
    }
}

#[test]
fn cuda_sunk_no_rel() {
    let g_norel = sunk_graph(256, 16, 4, 128, Mask::Causal, 0, false);
    let g_rel = sunk_graph(256, 16, 4, 128, Mask::Causal, 64, true);
    let sz = [(Context, 128), (Rows, 128)];
    let dev = cuda_dev(cuda_gpu("sm_121"), Compute::Bf16, BF16_FORM);
    let s_norel = common::rule_step(
        &lower(&g_norel, 0, &sz, &dev).unwrap(),
        "flash_sunk_cuda",
        None,
    )
    .clone();
    let s_rel = common::rule_step(
        &lower(&g_rel, 0, &sz, &dev).unwrap(),
        "flash_sunk_cuda",
        None,
    )
    .clone();
    let src_norel = common::fixed_src(s_norel.kernel.source(), Backend::Cuda);
    let src_rel = common::fixed_src(s_rel.kernel.source(), Backend::Cuda);
    assert!(src_norel.contains("#define CS_NO_REL 1\n"));
    assert!(!src_rel.contains("#define CS_NO_REL 1\n"));
    assert_eq!(
        s_rel.kernel.needs().group_bytes - s_norel.kernel.needs().group_bytes,
        4096
    );
    assert_ne!(s_norel.kernel.load_key(), s_rel.kernel.load_key());
}

#[test]
fn sunk_bounds() {
    let cuda = include_str!("../src/sunk_cuda.cu");
    let rocm = include_str!("../src/sunk_rocm.cu");
    assert_eq!(bare_bounds(cuda, Backend::Cuda), 0);
    assert_eq!(bare_bounds(rocm, Backend::Rocm), 0);
}

#[test]
fn cuda_gqa_long_context() {
    assert!(!tessera_cuda_rocm_attention::cuda_sunk_gqa_source(32).is_empty());
    let g = common::ragged_graph(
        common::RaggedCase(2, 131_072, 32, 2, 128, Mask::Causal, 1, 0, false),
        true,
        131_072,
    );
    let g_xbf = with_bf16_x(g.clone());
    let mut gb10 = cuda_gpu("sm_121");
    gb10.units = 48;
    gb10.limits.group_bytes = 49_152;
    gb10.limits.dynamic_group_bytes = 101_376;
    let pins = Pins::default()
        .kept(FP8_FORM)
        .site(Site::Attention, BF16_FORM)
        .outputs(BF16_FORM);
    let dev = cuda_dev(gb10.clone(), Compute::Bf16, FP8_FORM).pinned(pins.clone());
    // Short context stays on flash_sunk_cuda.
    let p32 = lower(&g_xbf, 0, &[(Context, 32_768), (Rows, 2048)], &dev).unwrap();
    assert!(p32.steps.iter().any(|s| s.rule == "flash_sunk_cuda"));
    // Long context picks 2-step Split-K=3 flash_sunk_gqa_cuda.
    let p128 = lower(&g_xbf, 0, &[(Context, 131_072), (Rows, 2048)], &dev).unwrap();
    let gqa_steps: Vec<_> = p128
        .steps
        .iter()
        .filter(|s| s.rule == "flash_sunk_gqa_cuda")
        .collect();
    assert_eq!(gqa_steps.len(), 2);
    assert_eq!(
        (
            gqa_steps[0].kernel.needs().group_bytes,
            gqa_steps[0].kernel.needs().dynamic_shared,
        ),
        (0, 49_728)
    );
    assert_eq!(
        &*gqa_steps[0].kernel.entry(),
        "cuda_flash_sunk_gqa_128_fp8_split_xbf16"
    );
    assert_eq!(
        &*gqa_steps[1].kernel.entry(),
        "cuda_flash_sunk_gqa_128_merge_ybf16"
    );
    // Small-M GB10 tails use Split-K, seen=2048 stays flash_sunk_cuda.
    let mut gb10_bw = gb10.clone();
    gb10_bw.name = "NVIDIA GB10".into();
    gb10_bw.bandwidth = 273.0e9;
    gb10_bw.integrated = true;
    let dev_gb10 = Device::default()
        .on(gb10_bw)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let p_tail8 = lower(&g_xbf, 0, &[(Context, 8_192), (Rows, 126)], &dev_gb10).unwrap();
    let tail_gqa: Vec<_> = p_tail8
        .steps
        .iter()
        .filter(|s| s.rule == "flash_sunk_gqa_cuda")
        .collect();
    assert_eq!(tail_gqa.len(), 2);
    assert_eq!(
        &*tail_gqa[0].kernel.entry(),
        "cuda_flash_sunk_gqa_128_fp8_split_xbf16"
    );
    let p_tail2 = lower(&g_xbf, 0, &[(Context, 2_048), (Rows, 126)], &dev_gb10).unwrap();
    assert!(p_tail2.steps.iter().any(|s| s.rule == "flash_sunk_cuda"));
    // Verify min_seen=0 lowers splits=1,2,3 on sm_121 and sm_120.
    let g_par = common::ragged_graph(
        common::RaggedCase(2, 320, 16, 2, 128, Mask::Causal, 1, 0, false),
        true,
        320,
    );
    for mut plat in [gb10, cuda_gpu("sm_120")] {
        plat.limits.group_bytes = 49_152;
        plat.limits.dynamic_group_bytes = 101_376;
        let d = Device::guess(&Settings::default()).on(plat);
        for splits in [1, 2, 3] {
            let p = gqa_plan(&g_par, 320, 72, &d, splits);
            let want: &[&str] = if splits == 1 {
                &["cuda_flash_sunk_gqa_128_fp8_xbf16_ybf16"]
            } else {
                &[
                    "cuda_flash_sunk_gqa_128_fp8_split_xbf16",
                    "cuda_flash_sunk_gqa_128_merge_ybf16",
                ]
            };
            let steps: Vec<_> = p.steps.iter().map(|s| (s.rule, s.kernel.entry())).collect();
            assert_eq!(gqa_entries(&p), want, "splits={splits} steps={steps:?}");
        }
    }
}

fn gqa_plan(g: &Graph, ctx: u64, rows: u64, dev: &Device, splits: usize) -> Plan {
    let pins = Pins::default()
        .kept(FP8_FORM)
        .site(Site::Attention, BF16_FORM)
        .outputs(BF16_FORM);
    let spec = format!("flash_sunk_gqa_cuda:splits={splits}");
    let d = common::with_knobs(
        &dev.clone()
            .with_compute(Compute::Bf16)
            .pinned(pins)
            .favoring("flash_sunk_gqa_cuda"),
        &["flash_sunk_gqa_cuda:min_seen=0", &spec],
    );
    lower(
        &with_bf16_x(g.clone()),
        0,
        &[(Context, ctx), (Rows, rows)],
        &d,
    )
    .unwrap()
}

fn gqa_entries(p: &Plan) -> Vec<String> {
    p.steps
        .iter()
        .filter(|s| s.rule == "flash_sunk_gqa_cuda")
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

fn gqa_inputs(rng: &mut Noise, rows: usize, sinks: u8, start: u32) -> (Vec<Tensor>, Vec<Tensor>) {
    let q = rng.scaled(&[rows, 16, 128], false, 0.35);
    let k = rng.scaled(&[rows, 2, 128], false, 0.35);
    let v = rng.scaled(&[rows, 2, 128], false, 0.35);
    let slots = Tensor::u32(vec![rows], vec![0u32; rows]);
    let pos = Tensor::u32(vec![rows], (start..start + rows as u32).collect());
    let sink = if sinks == 1 {
        rng.scaled(&[16], false, 0.35)
    } else {
        rng.scaled(&[rows, 16], false, 0.35)
    };
    let ref_in = vec![q, k, v, slots, pos, sink];
    let mut gpu_in = ref_in.clone();
    let q_bf16 = BF16_FORM.pack(ref_in[0].floats().unwrap());
    gpu_in[0] = Tensor::from_bytes(ref_in[0].shape.clone(), DType::Bf16, &q_bf16);
    (ref_in, gpu_in)
}

#[test]
fn cuda_gqa_parity() {
    let Some(settings) = common::live(Backend::Cuda) else {
        return;
    };
    let probe = common::ragged_graph(
        common::RaggedCase(2, 320, 16, 2, 128, Mask::Causal, 1, 0, false),
        true,
        320,
    );
    let platform = common::live_platform(&settings, &probe, &[(Context, 320), (Rows, 72)]);
    if platform.mxfp8_tile().is_none() || platform.limits.dynamic_group_bytes < 49_728 {
        return;
    }
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(0x6A1A_4963);
    for (mask, splits, sinks) in [
        (Mask::Causal, 1usize, 1u8),
        (Mask::Causal, 2, 1),
        (Mask::Causal, 3, 2),
        (Mask::Back(191), 1, 1),
    ] {
        let g = common::ragged_graph(
            common::RaggedCase(2, 320, 16, 2, 128, mask, sinks, 0, false),
            true,
            320,
        );
        let plan = gqa_plan(&g, 320, 72, &dev, splits);
        let want: &[&str] = if splits == 1 {
            &["cuda_flash_sunk_gqa_128_fp8_xbf16_ybf16"]
        } else {
            &[
                "cuda_flash_sunk_gqa_128_fp8_split_xbf16",
                "cuda_flash_sunk_gqa_128_merge_ybf16",
            ]
        };
        assert_eq!(gqa_entries(&plan), want, "mask={mask:?} splits={splits}");
        let mut runner = open(plan, &settings).unwrap();
        let mut store = Store::default();
        for step in 0..4u32 {
            let (ref_in, gpu_in) = gqa_inputs(&mut rng, 72, sinks, step * 72);
            let want = run_kept(&g, &[], &mut store, 0, &ref_in).unwrap();
            let got = common::run_step(runner.as_mut(), &gpu_in);
            let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (cos, diff) = (cosine_f32(gv, wv), max_abs_diff(gv, wv));
            assert!(
                cos >= 0.995 && diff < 8e-2,
                "mask={mask:?} splits={splits} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}
