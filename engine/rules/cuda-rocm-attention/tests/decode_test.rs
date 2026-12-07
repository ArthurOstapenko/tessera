//! Selection and GPU parity tests for split-K sunk decode attention.

use tessera_attention as _;
use tessera_kernels as _;

mod common;
use common::{
    RaggedCase as Case, draw_scaled, f32_port, ragged_graph, run_step, test_platform, u32_port,
};
use tessera_cuda_rocm_attention::{cuda_decode_source, rocm_decode_source};
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Act, Dim, EntryKind, Graph, Mask, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, Source, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn draw_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    draw_scaled(shape, 0.4, rng)
}

fn decode_graph(c: Case, kept: bool) -> Graph {
    ragged_graph(c, kept, if kept { 16 } else { 128 })
}

fn gated_graph(ctx: u64, heads: u64, kv_heads: u64, width: u64, sliced_sig: bool) -> Graph {
    const DOUBLE_HEAD: DimName = DimName::named("DoubleHead");
    let mut dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 16),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if sliced_sig {
        dims.push(Dim::fixed(DOUBLE_HEAD, width * 2));
    }
    let m = Model::new(dims);
    let kv_p = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let g_p = f32_port(&[Rows, Heads, if sliced_sig { DOUBLE_HEAD } else { HeadDim }]);
    let ports = vec![
        f32_port(&[Rows, Heads, HeadDim]),
        kv_p.clone(),
        kv_p,
        u32_port(Role::Slots, &[Rows]),
        u32_port(Role::Positions, &[Rows]),
        g_p,
    ];
    let ins = m.entry_many(EntryKind::Step, &ports);
    let gate = if sliced_sig {
        ins[5].slice(2, width, width).act(Act::Sigmoid)
    } else {
        ins[5].clone()
    };
    let scale = (width as f32).sqrt().recip();
    let out = m
        .attend_rows(
            Mask::Causal,
            scale,
            [&ins[0], &ins[1], &ins[2]],
            [&ins[3], &ins[4]],
            None,
        )
        .mul(&gate);
    m.finish([(Role::Logits, &out)])
}

fn dec_entries() -> Vec<String> {
    let mut out = Vec::with_capacity(19);
    for kind in ["sunk", "verify"] {
        for dim in [64, 128, 256] {
            for fmt in ["f32", "bf16", "fp8"] {
                out.push(format!("rocm_dec_{kind}_{dim}_{fmt}"));
            }
        }
    }
    out.push("rocm_dec_merge".into());
    out
}

#[test]
fn rocm_decode_entries() {
    let src = rocm_decode_source();
    let grp = [
        "rocm_dec_grp_64_f32",
        "rocm_dec_grp_128_bf16",
        "rocm_dec_grp_256_bf16",
        "rocm_dec_grp_256_fp8",
        "rocm_dec_grp_256_int4",
        "rocm_dec_sunk_256_int4",
    ];
    for entry in dec_entries().iter().map(String::as_str).chain(grp) {
        assert!(src.contains(entry), "missing {entry}");
    }
}

fn check_selection(platform: Platform, prefix: &str) {
    let dev = Device::guess(&Settings::default()).on(platform);
    let base = Case(2, 128, 24, 8, 128, Mask::Causal, 2, 1024, true);
    let low = |g: &Graph, c, r, d: &Device| lower(g, 0, &[(Context, c), (Rows, r)], d).unwrap();
    let (sunk, split, merge) = (
        format!("{prefix}_sunk"),
        format!("{prefix}_split"),
        format!("{prefix}_merge"),
    );
    // Short context -> single-launch decode_sunk + fused rel_proj.
    let plan = low(&decode_graph(base, false), 64, 1, &dev);
    assert_eq!((plan.steps.len(), plan.steps[0].kernel.name()), (1, &*sunk));

    // Long context -> split-K + merge, still absorbing rel_proj.
    let g_long = decode_graph(
        Case(2, 2048, 24, 8, 128, Mask::Back(1023), 2, 1024, true),
        false,
    );
    for rows in [1u64, 2, 4] {
        let p = low(&g_long, 1024, rows, &dev);
        assert_eq!(p.steps.len(), 2);
        assert_eq!(
            (p.steps[0].kernel.name(), p.steps[1].kernel.name()),
            (&*split, &*merge)
        );
    }

    // Prefill rows above the decode limit skip decode.
    let g_pf = decode_graph(
        Case(2, 2048, 24, 8, 128, Mask::Back(1023), 2, 1024, false),
        false,
    );
    let cuda = prefix == "cuda_decode";
    let pf: &[(u64, u64)] = if cuda {
        &[(1024, 65)]
    } else {
        &[(1024, 33), (512, 16)]
    };
    for &(ctx, rows) in pf {
        let steps = low(&g_pf, ctx, rows, &dev).steps;
        assert!(steps.iter().all(|s| !s.kernel.name().starts_with(prefix)));
    }
    let long_rows: &[u64] = if cuda { &[16, 32, 48, 64] } else { &[16, 32] };
    for &rows in long_rows {
        assert!(
            low(&g_pf, 1024, rows, &dev).steps[0]
                .kernel
                .name()
                .starts_with(prefix)
        );
    }
    if cuda {
        let g_ctx = decode_graph(
            Case(2, 8192, 24, 8, 128, Mask::Causal, 2, 1024, false),
            false,
        );
        assert_eq!(
            low(&g_ctx, 8192, 64, &dev).steps[0].kernel.name(),
            "flash_sunk_cuda"
        );
        assert!(
            low(&g_ctx, 8192, 8, &dev).steps[0]
                .kernel
                .name()
                .starts_with(prefix)
        );
    }

    // Unfused rel_bias and width=64/256 cases must also beat listed_attend.
    let extra = [
        (2u64, Case(2, 512, 24, 8, 128, Mask::Causal, 2, 128, false)),
        (2, Case(2, 300, 12, 2, 64, Mask::Causal, 1, 0, false)),
        (1, Case(2, 300, 8, 2, 256, Mask::Back(127), 0, 0, false)),
        (8, Case(2, 512, 24, 2, 256, Mask::Causal, 0, 0, false)),
    ];
    for (rows, c) in extra {
        let p = low(&decode_graph(c, false), c.1, rows, &dev);
        let nm = p.steps[0].kernel.name();
        assert!(nm.starts_with(prefix), "w={} ctx={}: got {nm}", c.4, c.1);
    }

    // Kept KV cache: ring and causal, f32/fp8 and verify.
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let dev_fp8_bf16 = dev_fp8.clone().with_compute(Compute::Bf16);
    let (v_fp8, v_tc, v_f32) = if cuda {
        (
            "rocm_dec_verify_128_fp8",
            "cuda_dec_verify_tc_128_fp8",
            "rocm_dec_verify_128_f32",
        )
    } else {
        (
            "rocm_dec_grp_128_fp8",
            "rocm_dec_grp_128_fp8",
            "rocm_dec_grp_128_f32",
        )
    };
    for mask in [Mask::Back(63), Mask::Causal] {
        let gk = common::kept_graph(mask, 512, 16);
        for (d, rows, want_entry) in [
            (&dev, 1u64, "rocm_dec_sunk_128_f32"),
            (&dev_fp8, 1, "rocm_dec_sunk_128_fp8"),
            (&dev_fp8, 8, v_fp8),
            (&dev_fp8_bf16, 8, v_tc),
            (&dev, 8, v_f32),
        ] {
            let pk = low(&gk, 512, rows, d);
            let step = pk
                .steps
                .iter()
                .find(|s| s.kernel.name().starts_with(prefix))
                .unwrap_or_else(|| panic!("mask={mask:?} rows={rows}: missing {prefix}"));
            assert_eq!(&*step.kernel.entry(), want_entry);
        }
    }

    // Gated split-K decode fuses gate slice + sigmoid + mul into decode_merge.
    for sliced_sig in [true, false] {
        let gg = gated_graph(1024, 16, 2, 256, sliced_sig);
        let pg = low(&gg, 1024, 1, &dev);
        let names: Vec<_> = pg.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&&*split) && names.contains(&&*merge) && !names.contains(&"map"),
            "sliced_sig={sliced_sig}: {names:?}"
        );
        assert!(
            low(&gg, 64, 1, &dev)
                .steps
                .iter()
                .any(|s| s.kernel.name() == sunk)
        );
    }
}

#[test]
fn cuda_decode_entries() {
    let src = cuda_decode_source();
    for entry in dec_entries() {
        assert!(src.contains(&entry), "missing {entry}");
    }
    assert!(src.contains("cuda_dec_verify_tc_128_fp8"), "missing tc");
}

#[test]
fn cuda_decode_selection() {
    check_selection(test_platform("cuda", "sm_120", 48 * 1024), "cuda_decode");
}

#[test]
fn cuda_decode_arch_fallback() {
    let gk = common::kept_graph(Mask::Causal, 512, 16);
    for (arch, want) in [
        ("sm_61", "rocm_dec_verify_128_fp8"),
        ("sm_70", "cuda_dec_verify_tc_128_fp8"),
        ("sm_75", "cuda_dec_verify_tc_128_fp8"),
    ] {
        let dev = Device::default()
            .on(test_platform("cuda", arch, 48 * 1024))
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().kept(FP8_FORM));
        let pk = lower(&gk, 0, &[(Context, 512), (Rows, 8)], &dev).unwrap();
        let step = pk
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("cuda_decode"))
            .unwrap_or_else(|| panic!("missing cuda_decode on {arch}"));
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want, "{arch}");
    }
}

#[test]
fn rocm_decode_selection() {
    check_selection(test_platform("rocm", "gfx1151", 64 * 1024), "rocm_decode");
    check_selection(test_platform("rocm", "gfx1201", 64 * 1024), "rocm_decode");
}

fn gpu_live(backend: Backend) -> Option<(Settings, Platform)> {
    if picked() != Some(backend) {
        return None;
    }
    let settings = runs().into_iter().find(|s| s.gpu() == Some(backend))?;
    let c = Case(1, 64, 4, 2, 64, Mask::Causal, 0, 0, false);
    let probe = lower(
        &decode_graph(c, false),
        0,
        &[(Context, 64), (Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    Some((settings, platform))
}

fn cuda_bf16_live() -> Option<(Settings, Platform)> {
    gpu_live(Backend::Cuda).filter(|(_, p)| p.fp16_tile().is_some())
}

fn check_gpu_parity(backend: Backend, prefix: &str) {
    let Some((settings, platform)) = gpu_live(backend) else {
        return;
    };
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(9012);
    let tail = if backend == Backend::Cuda {
        (48, Case(6, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true))
    } else {
        (
            32,
            Case(6, 1024, 24, 8, 128, Mask::Back(767), 2, 1024, true),
        )
    };
    let cases = [
        (1usize, Case(2, 64, 24, 8, 128, Mask::Causal, 2, 1024, true)),
        (4, Case(2, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true)),
        (2, Case(2, 512, 24, 8, 128, Mask::Causal, 2, 128, false)),
        (2, Case(2, 300, 12, 2, 64, Mask::Causal, 1, 0, false)),
        (1, Case(2, 300, 8, 2, 256, Mask::Back(127), 0, 0, false)),
        (8, Case(2, 512, 24, 8, 128, Mask::Back(255), 2, 1024, true)),
        (6, Case(2, 512, 24, 8, 128, Mask::Causal, 2, 128, false)),
        (8, Case(2, 512, 24, 2, 256, Mask::Causal, 0, 0, false)),
        tail,
    ];
    for (rows, c) in cases {
        let Case(seqs_u, ctx_u, h_u, kh_u, w_u, _, sink_mode, rw_u, fused_rel) = c;
        let (seqs, ctx, heads) = (seqs_u as usize, ctx_u as usize, h_u as usize);
        let (kv_heads, dim, rel_win) = (kh_u as usize, w_u as usize, rw_u as usize);
        let g = decode_graph(c, false);
        let plan = lower(&g, 0, &[(Context, ctx_u), (Rows, rows as u64)], &dev).unwrap();
        assert!(
            plan.steps[0].kernel.name().starts_with(prefix),
            "unexpected kernel {}",
            plan.steps[0].kernel.name()
        );
        // `rows=8` / `rows=48` test shared-slot verify, `rows=6` tests mixed-slot.
        let (slots, positions): (Vec<u32>, Vec<u32>) = if rows == 8 || rows == 48 {
            (
                (0..rows).map(|r| ((r / 8) % seqs) as u32).collect(),
                (0..rows).map(|r| (ctx - 10 + (r % 8)) as u32).collect(),
            )
        } else {
            (
                (0..rows).map(|r| (r % seqs) as u32).collect(),
                (0..rows)
                    .map(|r| ((ctx - 1).saturating_sub(r * 17)) as u32)
                    .collect(),
            )
        };
        let mut inputs = vec![
            draw_f32(vec![rows, heads, dim], &mut rng),
            draw_f32(vec![seqs, ctx, kv_heads, dim], &mut rng),
            draw_f32(vec![seqs, ctx, kv_heads, dim], &mut rng),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], positions),
        ];
        if sink_mode > 0 || rel_win > 0 {
            let sh = if sink_mode == 1 {
                vec![heads]
            } else {
                vec![rows, heads]
            };
            let n: usize = sh.iter().product();
            let mut sv: Vec<f32> = (0..n).map(|_| rng.draw() * 2.0).collect();
            sv[n - 1] = f32::NEG_INFINITY;
            inputs.push(Tensor::f32(sh, sv));
        }
        if rel_win > 0 {
            let rw = if fused_rel { 16 } else { rel_win };
            inputs.push(draw_f32(vec![rows, heads, rw], &mut rng));
        }
        let weights = if fused_rel {
            vec![draw_f32(vec![rel_win, 16], &mut rng)]
        } else {
            vec![]
        };
        let (cos, diff) = common::compare(&g, plan, &settings, &weights, &inputs);
        // ROCm verify rows run f16 WMMA tiles.
        let f16 = backend == Backend::Rocm && rows > 4 && dim <= 128;
        let (min_cos, max_diff) = if f16 { (0.9999, 2e-3) } else { (0.99999, 1e-4) };
        assert!(
            cos >= min_cos && diff < max_diff,
            "rows={rows} ctx={ctx} h={heads}/{kv_heads} d={dim}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Multi-step kept KV parity on ring and causal layouts.
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let dev_int4 = dev.clone().pinned(Pins::default().kept(INT4_FORM));
    for (tag, d, rows, tol) in [
        ("f32", &dev, 2usize, 1e-4f32),
        ("fp8", &dev_fp8, 8usize, 6e-2f32),
        ("int4", &dev_int4, 2usize, 1.5e-1f32),
        ("int4", &dev_int4, 8usize, 1.5e-1f32),
    ] {
        for mask in [Mask::Back(63), Mask::Causal] {
            let gk = common::kept_graph(mask, 512, 16);
            let mut store = Store::default();
            let plan = lower(&gk, 0, &[(Context, 512), (Rows, rows as u64)], d).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            let steps = if rows == 8 { 4u32 } else { 8u32 };
            for step in 0..steps {
                let (slots, positions) = if rows == 8 {
                    (
                        vec![0u32; rows],
                        (0..rows as u32).map(|r| step * 8 + r).collect(),
                    )
                } else {
                    (vec![0, 1], vec![step, step])
                };
                let inputs = [
                    draw_f32(vec![rows, 24, 128], &mut rng),
                    draw_f32(vec![rows, 8, 128], &mut rng),
                    draw_f32(vec![rows, 8, 128], &mut rng),
                    Tensor::u32(vec![rows], slots),
                    Tensor::u32(vec![rows], positions),
                ];
                let want = run_kept(&gk, &[], &mut store, 0, &inputs).unwrap();
                let got = run_step(runner.as_mut(), &inputs);
                let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    diff < tol,
                    "kept kv={tag} rows={rows} {mask:?} step={step}: {diff:.3e}"
                );
            }
        }
    }

    // Gated split-K decode parity (sliced sigmoid and plain mul).
    for (sliced_sig, rows) in [(true, 1usize), (false, 2usize)] {
        let (ctx, heads, kv_heads, dim) = (512usize, 16usize, 2usize, 256usize);
        let gg = gated_graph(
            ctx as u64,
            heads as u64,
            kv_heads as u64,
            dim as u64,
            sliced_sig,
        );
        let plan = lower(&gg, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name() == format!("{prefix}merge"))
        );
        assert!(!plan.steps.iter().any(|s| s.kernel.name() == "map"));
        let g_w = if sliced_sig { dim * 2 } else { dim };
        let ins = vec![
            draw_f32(vec![rows, heads, dim], &mut rng),
            draw_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            draw_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            Tensor::u32(vec![rows], (0..rows as u32).collect()),
            Tensor::u32(vec![rows], vec![ctx as u32 - 1; rows]),
            draw_f32(vec![rows, heads, g_w], &mut rng),
        ];
        let (cos, diff) = common::compare(&gg, plan, &settings, &[], &ins);
        assert!(
            cos >= 0.99999 && diff < 1e-4,
            "gated sliced_sig={sliced_sig} rows={rows}: cos={cos:.6} diff={diff:.3e}"
        );
    }
}

#[test]
fn cuda_decode_parity() {
    check_gpu_parity(Backend::Cuda, "cuda_decode_");
}

#[test]
fn cuda_verify_tc_parity() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let base = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16);
    let dev_fp8 = base.clone().pinned(Pins::default().kept(FP8_FORM));
    let dev_fp8_bf16 = base.pinned(Pins::all(BF16_FORM).kept(FP8_FORM));
    let mut rng = Noise(12345);
    let draw_fp8 = |shape: Vec<usize>, scale: f32, rng: &mut Noise| {
        let n: usize = shape.iter().product();
        let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
        Tensor::f32(shape, FP8_FORM.unpack_all(&FP8_FORM.pack(&raw)))
    };

    let tc = |ctx, mask, rw, fr| Case(2, ctx, 24, 8, 128, mask, 2, rw, fr);
    let tc_cases = [
        (true, false, 8usize, tc(128, Mask::Causal, 1024, true)),
        (true, false, 8, tc(512, Mask::Causal, 1024, true)),
        (true, false, 8, tc(2048, Mask::Back(1023), 1024, true)),
        (true, false, 5, tc(512, Mask::Causal, 1024, true)),
        (true, false, 2, tc(512, Mask::Causal, 1024, true)),
        (true, false, 8, tc(2048, Mask::Causal, 1024, false)),
        (true, true, 8, tc(512, Mask::Causal, 1024, true)),
        (
            false,
            false,
            6,
            Case(2, 512, 16, 2, 128, Mask::Causal, 2, 0, false),
        ),
    ];
    for (bf16_w, mixed, rows, c) in tc_cases {
        let Case(_, ctx, heads, kv_heads, _, mask, sink_mode, rel_win, fused_rel) = c;
        let dev_use = if bf16_w { &dev_fp8_bf16 } else { &dev_fp8 };
        let g = decode_graph(c, true);
        let plan = lower(&g, 0, &[(Context, ctx), (Rows, rows as u64)], dev_use).unwrap();
        let entries = fixed_entries(&plan.steps);
        assert!(entries.contains(&"cuda_dec_verify_tc_128_fp8"));
        let weights = if rel_win > 0 && fused_rel {
            vec![draw_f32(vec![rel_win as usize, 16], &mut rng)]
        } else {
            vec![]
        };
        let mut store = Store::default();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in weights.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let steps = if ctx >= 512 { 16u32 } else { 12u32 };
        for step in 0..steps {
            let slots: Vec<u32> = if mixed {
                (0..rows).map(|r| (r % 2) as u32).collect()
            } else {
                vec![0u32; rows]
            };
            let positions: Vec<u32> = (0..rows as u32)
                .map(|r| {
                    let p = if mixed {
                        step * (rows as u32 / 2) + r / 2
                    } else {
                        step * rows as u32 + r
                    };
                    p % (ctx as u32)
                })
                .collect();
            let s_sh = if sink_mode == 1 {
                vec![heads as usize]
            } else {
                vec![rows, heads as usize]
            };
            let mut inputs = vec![
                draw_scaled(vec![rows, heads as usize, 128], 1.5, &mut rng),
                draw_fp8(vec![rows, kv_heads as usize, 128], 1.5, &mut rng),
                draw_fp8(vec![rows, kv_heads as usize, 128], 1.5, &mut rng),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], positions),
                draw_scaled(s_sh, 4.0, &mut rng),
            ];
            if rel_win > 0 {
                let rw = if fused_rel { 16 } else { rel_win as usize };
                inputs.push(draw_scaled(vec![rows, heads as usize, rw], 1.5, &mut rng));
            }
            let want = run_kept(&g, &weights, &mut store, 0, &inputs).unwrap();
            let got = run_step(runner.as_mut(), &inputs);
            let (gv, wv) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (diff, cos) = (max_abs_diff(gv, wv), cosine_f32(gv, wv));
            assert!(
                diff < 2e-2 && cos > 0.999,
                "mixed={mixed} rows={rows} ctx={ctx} h={heads}/{kv_heads} {mask:?} step={step}: cos={cos:.6} diff={diff:.3e}"
            );
        }
    }
}

fn fixed_entries(steps: &[Step]) -> Vec<&str> {
    steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            _ => None,
        })
        .collect()
}

fn kv_inputs(
    rows: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    slots: Vec<u32>,
    pos: Vec<u32>,
) -> [Tensor; 5] {
    [
        Tensor::f32(vec![rows, 24, 128], q),
        Tensor::f32(vec![rows, 8, 128], k),
        Tensor::f32(vec![rows, 8, 128], v),
        Tensor::u32(vec![rows], slots),
        Tensor::u32(vec![rows], pos),
    ]
}

#[test]
fn cuda_decode_cancel_exact() {
    let g = common::kept_graph(Mask::Causal, 64, 16);
    let dev_exact = Device::default()
        .on(test_platform("cuda", "sm_120", 48 * 1024))
        .with_compute(Compute::Exact)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 2)], &dev_exact).unwrap();
    assert!(fixed_entries(&plan.steps).contains(&"rocm_dec_sunk_128_fp8"));
    let plan8 = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev_exact).unwrap();
    assert!(fixed_entries(&plan8.steps).contains(&"rocm_dec_verify_128_fp8"));

    let Some((settings, platform)) = gpu_live(Backend::Cuda) else {
        return;
    };
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Exact)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 2)], &dev).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    let mut store = Store::default();

    let (rows, heads, kv_heads, dim) = (2usize, 24usize, 8usize, 128usize);
    let (mut q, mut k, mut v) = (
        vec![0.0f32; rows * heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
    );
    for i in 0..(rows * heads) {
        for p in 0..(dim / 2) {
            q[i * dim + 2 * p] = 1.0 + 2.0f32.powi(-12);
            q[i * dim + 2 * p + 1] = 1.0;
        }
    }
    for h in 0..kv_heads {
        for p in 0..(dim / 2) {
            k[h * dim + 2 * p] = 448.0;
            k[h * dim + 2 * p + 1] = -448.0;
        }
    }
    v[..kv_heads * dim].fill(1.0);
    let inputs = kv_inputs(rows, q, k, v, vec![0, 0], vec![0, 1]);
    let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
    let got = run_step(runner.as_mut(), &inputs);
    let (g1, w1) = (
        got.floats().unwrap()[heads * dim],
        want[0].floats().unwrap()[heads * dim],
    );
    assert!(
        (w1 - 0.649_927).abs() < 1e-3 && (g1 - w1).abs() < 1e-4,
        "cancellation mismatch: got={g1} want={w1}"
    );
}

#[test]
fn cuda_decode_bf16_range() {
    let g = common::kept_graph(Mask::Causal, 64, 16);
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g, 0, &[(Context, 64), (Rows, 8)], &dev).unwrap();
    assert!(fixed_entries(&plan.steps).contains(&"cuda_dec_verify_tc_128_fp8"));
    let mut runner = open(plan, &settings).unwrap();

    let (rows, heads, kv_heads, dim) = (8usize, 24usize, 8usize, 128usize);
    let slots = vec![0u32, 0, 1, 1, 1, 1, 1, 1];
    let pos = vec![0u32, 1, 0, 1, 2, 3, 4, 5];
    let (mut q, mut k, mut v) = (
        vec![0.0f32; rows * heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
    );
    for i in 0..(rows * heads) {
        q[i * dim] = 65_536.0;
    }
    for i in 0..(rows * kv_heads) {
        k[i * dim] = 1.0;
    }
    v[kv_heads * dim..2 * kv_heads * dim].fill(1.0);
    let inputs = kv_inputs(rows, q, k, v, slots.clone(), pos.clone());
    let g1 = run_step(runner.as_mut(), &inputs).floats().unwrap()[heads * dim];
    assert!(
        g1.is_finite() && (g1 - 0.5).abs() < 1e-3,
        "BF16 large-Q: {g1}"
    );

    // Mixed magnitudes in one half-row: Q=(2^26, 1), K0=(0, 16).
    let (mut qm, mut km, mut vm) = (
        vec![0.0f32; rows * heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
    );
    for i in 0..(rows * heads) {
        qm[i * dim] = 67_108_864.0;
        qm[i * dim + 1] = 1.0;
    }
    for h in 0..kv_heads {
        km[h * dim + 1] = 16.0;
    }
    vm[..kv_heads * dim].fill(1.0);
    let mix = kv_inputs(rows, qm, km, vm, slots, pos);
    let m1 = run_step(runner.as_mut(), &mix).floats().unwrap()[heads * dim];
    assert!(
        m1.is_finite() && (m1 - 0.804_43).abs() < 1e-3,
        "BF16 mix: {m1}"
    );
}

#[test]
fn cuda_decode_bf16_tail() {
    let Some((settings, platform)) = cuda_bf16_live() else {
        return;
    };
    let (ctx, rows, heads, kv_heads, dim) = (32_768usize, 8usize, 24usize, 8usize, 128usize);
    let g = common::kept_graph(Mask::Causal, ctx as u64, rows as u64);
    let mut dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().kept(FP8_FORM));
    dev.knobs.parse("cuda_decode_sunk:splits=1").unwrap();
    let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
    let entries = fixed_entries(&plan.steps);
    assert!(entries.contains(&"cuda_dec_verify_tc_128_fp8"));
    assert!(!entries.contains(&"rocm_dec_merge"));
    let (k_slot, v_slot) = (plan.kept[0].1, plan.kept[1].1);
    let mut runner = open(plan, &settings).unwrap();

    // Preload 32,768 FP8 KV rows: K0=V0=0, tail K=(-160,0..), V=448.
    let (k_neg160, v_448) = (FP8_FORM.pack(&[-160.0])[0], FP8_FORM.pack(&[448.0])[0]);
    let mut k_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    let mut v_bytes = vec![0u8; 2 * ctx * kv_heads * dim];
    for t in 1..ctx {
        for h in 0..kv_heads {
            let off = (t * kv_heads + h) * dim;
            k_bytes[off] = k_neg160;
            v_bytes[off..off + dim].fill(v_448);
        }
    }
    runner.held_mut().upload(k_slot, &k_bytes).unwrap();
    runner.held_mut().upload(v_slot, &v_bytes).unwrap();

    let (mut q, mut k) = (
        vec![0.0f32; rows * heads * dim],
        vec![0.0f32; rows * kv_heads * dim],
    );
    for i in 0..(rows * heads) {
        q[i * dim] = 1.25;
    }
    for i in 0..(rows * kv_heads) {
        k[i * dim] = -160.0;
    }
    let v = vec![448.0f32; rows * kv_heads * dim];
    let pos: Vec<u32> = ((ctx - rows)..ctx).map(|p| p as u32).collect();
    let inputs = kv_inputs(rows, q, k, v, vec![0u32; rows], pos);
    let got = run_step(runner.as_mut(), &inputs);
    let g_last = got.floats().unwrap()[(rows - 1) * heads * dim];
    assert!(
        g_last.is_finite() && (g_last - 0.308_39).abs() < 2e-3,
        "BF16 tail underflow mismatch: got={g_last}, want~0.30839"
    );
}

#[test]
fn rocm_decode_parity() {
    check_gpu_parity(Backend::Rocm, "rocm_decode_");
}
