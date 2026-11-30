//! Selection and ROCm GPU parity tests for `flash_sunk_rocm`.

use tessera_attention as _;

mod common;
use tessera_cuda_rocm_attention::{cuda_sunk_source, rocm_sunk_source};
use tessera_gpukit::{
    backend::{Backend, picked},
    platform::{Asked, Platform},
};
use tessera_graph::{
    DType, Dim, DimName,
    DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs},
    EntryKind, Graph, Mask, PathSeg, Port, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, Pins};
use tessera_lower::{Device, Limits, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Weights};

const REL_DIM: DimName = DimName::named("RelDim");
const REL_WIN: DimName = DimName::named("RelWin");

fn rocm_rdna3() -> Platform {
    let mut p = Platform::assumed(Limits {
        group_bytes: 64 * 1024,
        ..Limits::assumed()
    });
    p.backend = "rocm".into();
    p.arch = "gfx1151".into();
    p.name = "gfx1151".into();
    p.units = 40;
    p
}

fn fill_f32(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * 0.35).collect())
}

/// Ragged prefill attention with sinks and relative bias.
fn sunk_graph(
    ctx: u64,
    heads: u64,
    kv_heads: u64,
    width: u64,
    mask: Mask,
    rel_win: u64,
    fused_rel: bool,
) -> Graph {
    let mut dims = vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, 512),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if rel_win > 0 {
        dims.push(Dim::fixed(REL_WIN, rel_win));
        if fused_rel {
            dims.push(Dim::fixed(REL_DIM, 16));
        }
    }
    let m = Model::new(dims);
    let tok = |shape: Vec<tessera_graph::DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    };
    let u32_row = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let q_p = tok(vec![Rows.into(), Heads.into(), HeadDim.into()]);
    let kv_p = tok(vec![
        Seqs.into(),
        Context.into(),
        KvHeads.into(),
        HeadDim.into(),
    ]);
    let si_p = tok(vec![Rows.into(), Heads.into()]);
    let scale = (width as f32).sqrt().recip();

    let out = if rel_win == 0 {
        let [q, k, v, sl, po, si] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                u32_row(Role::Slots),
                u32_row(Role::Positions),
                si_p,
            ],
        );
        m.attend_rows_biased(
            mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [Some(&si), None],
        )
    } else {
        let r_dim = if fused_rel { REL_DIM } else { REL_WIN };
        let r_p = tok(vec![Rows.into(), Heads.into(), r_dim.into()]);
        let [q, k, v, sl, po, si, r_in] = m.entry(
            EntryKind::Step,
            [
                q_p,
                kv_p.clone(),
                kv_p,
                u32_row(Role::Slots),
                u32_row(Role::Positions),
                si_p,
                r_p,
            ],
        );
        let rb = if fused_rel {
            let mut path = vec![PathSeg::Field("rel_proj".into())];
            let proj = Linear::declare(&m, &mut path, &[REL_DIM.into(), REL_WIN.into()]);
            r_in.matmul(&proj)
        } else {
            r_in
        };
        m.attend_rows_biased(
            mask,
            scale,
            [&q, &k, &v],
            [&sl, &po],
            None,
            [Some(&si), Some(&rb)],
        )
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_sunk_entries() {
    let src = rocm_sunk_source();
    for entry in [
        "rocm_flash_sunk_64_f32",
        "rocm_flash_sunk_64_bf16",
        "rocm_flash_sunk_64_fp8",
        "rocm_flash_sunk_128_f32",
        "rocm_flash_sunk_128_bf16",
        "rocm_flash_sunk_128_fp8",
        "rocm_flash_sunk_256_f32",
        "rocm_flash_sunk_256_bf16",
        "rocm_flash_sunk_256_fp8",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn rocm_sunk_selection() {
    let dev = Device::guess(&Settings::default()).on(rocm_rdna3());
    let g_fused = sunk_graph(512, 24, 8, 128, Mask::Back(1023), 1024, true);
    for rows in [16u64, 64, 384] {
        let plan = lower(&g_fused, 0, &[(Context, 512), (Rows, rows)], &dev).unwrap();
        assert_eq!(
            plan.steps.len(),
            1,
            "rows={rows}: fused rel_proj single step"
        );
        assert_eq!(plan.steps[0].kernel.name(), "flash_sunk_rocm");
    }

    // Unfused rel_bias and width=64 win under Device::guess.
    for (rows, ctx, heads, kv_heads, dim, mask, rel_win) in [
        (36u64, 128u64, 12u64, 4u64, 64u64, Mask::Back(31), 64u64),
        (20, 64, 8, 2, 128, Mask::Causal, 0),
        (64, 256, 24, 2, 256, Mask::Causal, 0),
    ] {
        let g = sunk_graph(ctx, heads, kv_heads, dim, mask, rel_win, false);
        let plan = lower(&g, 0, &[(Context, ctx), (Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "flash_sunk_rocm");
    }

    // FP8 kept KV picks the fp8 entry.
    let g_kept = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let dev_fp8 = dev.clone().pinned(Pins::default().kept(FP8_FORM));
    let plan = lower(&g_kept, 0, &[(Context, 256), (Rows, 128)], &dev_fp8).unwrap();
    let hit = plan.steps.iter().find(|s| s.rule == "flash_sunk_rocm");
    assert_eq!(
        &*hit.expect("flash_sunk_rocm").kernel.entry(),
        "rocm_flash_sunk_128_fp8"
    );

    // Decode rows < 16 must pick rocm_decode, not flash_sunk_rocm.
    let plan_dec = lower(&g_fused, 0, &[(Context, 512), (Rows, 4)], &dev).unwrap();
    assert!(
        plan_dec
            .steps
            .iter()
            .all(|s| s.kernel.name() != "flash_sunk_rocm"),
        "decode must not pick flash_sunk_rocm"
    );
}

fn run_sunk_parity(
    backend: Backend,
    want_name: &str,
    min_cos: f32,
    max_diff: f32,
    kept_forms: &[(&'static dyn Load, f32, f32)],
) {
    if picked() != Some(backend) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(backend)) else {
        return;
    };
    let probe = lower(
        &sunk_graph(64, 4, 2, 64, Mask::Causal, 0, false),
        0,
        &[(Context, 64), (Rows, 16)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    if backend == Backend::Cuda && platform.bf16_tile().is_none() {
        return;
    }
    let dev = Device::guess(&settings).on(platform);
    let mut rng = Noise(4242);

    // (rows, ctx, heads, kv_heads, dim, mask, rel_win, fused_rel, mixed_slots)
    let off = if backend == Backend::Cuda { 48 } else { 0 };
    let mut cases = vec![
        (
            80usize,
            128usize,
            24usize,
            8usize,
            128usize,
            Mask::Causal,
            1024usize,
            true,
            false,
        ),
        (130, 256, 24, 8, 128, Mask::Back(63), 1024, true, false),
        (48 + off, 128, 24, 8, 128, Mask::Causal, 128, true, true),
        (36 + off, 128, 12, 4, 64, Mask::Back(31), 64, false, true),
        (20 + off, 128, 8, 2, 128, Mask::Causal, 0, false, false),
    ];
    if backend == Backend::Rocm {
        cases.push((48, 128, 24, 2, 256, Mask::Causal, 0, false, false));
    }
    for (rows, ctx, heads, kv_heads, dim, mask, rel_win, fused_rel, mixed) in cases {
        let g = sunk_graph(
            ctx as u64,
            heads as u64,
            kv_heads as u64,
            dim as u64,
            mask,
            rel_win as u64,
            fused_rel,
        );
        let plan = lower(&g, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), want_name);

        let (slots, positions): (Vec<u32>, Vec<u32>) = if mixed {
            let s: Vec<u32> = (0..rows).map(|r| (r & 1) as u32).collect();
            let p: Vec<u32> = (0..rows).map(|r| (r / 2) as u32).collect();
            (s, p)
        } else {
            (vec![0u32; rows], (0..rows as u32).collect())
        };
        let mut sv: Vec<f32> = (0..rows * heads).map(|_| rng.draw() * 2.0).collect();
        sv[rows * heads - 1] = f32::NEG_INFINITY;
        let mut inputs = vec![
            fill_f32(vec![rows, heads, dim], &mut rng),
            fill_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            fill_f32(vec![2, ctx, kv_heads, dim], &mut rng),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows], positions),
            Tensor::f32(vec![rows, heads], sv),
        ];
        if rel_win > 0 {
            let r_shape = if fused_rel {
                vec![rows, heads, 16]
            } else {
                vec![rows, heads, rel_win]
            };
            inputs.push(fill_f32(r_shape, &mut rng));
        }
        let weights = if fused_rel {
            vec![fill_f32(vec![rel_win, 16], &mut rng)]
        } else {
            vec![]
        };
        let (cos, diff) = common::compare(&g, plan, &settings, &weights, &inputs);
        assert!(
            cos >= min_cos && diff < max_diff,
            "{want_name} rows={rows} d={dim} rw={rel_win} fr={fused_rel} mix={mixed}: cos={cos:.6} diff={diff:.3e}"
        );
    }

    // Kept KV prefill parity on Ring (SWA) and Causal layouts.
    let kept_sunk = backend == Backend::Cuda;
    let krows = if kept_sunk { 72usize } else { 40usize };
    let kctx = if kept_sunk { 160u64 } else { 128u64 };
    for &(kv_form, k_cos, k_diff) in kept_forms {
        let kdev = dev.clone().pinned(Pins::default().kept(kv_form));
        for mask in [Mask::Back(31), Mask::Causal] {
            let gk = common::kept_graph_sunk(mask, kctx, krows as u64, kept_sunk);
            let plan = lower(&gk, 0, &[(Context, kctx), (Rows, krows as u64)], &kdev).unwrap();
            assert!(plan.steps.iter().any(|s| s.kernel.name() == want_name));
            let mut store = Store::default();
            let mut runner = open(plan, &settings).unwrap();
            for chunk in 0..2u32 {
                let pos: Vec<u32> = (0..krows as u32)
                    .map(|i| chunk * krows as u32 + i)
                    .collect();
                let mut inputs = vec![
                    fill_f32(vec![krows, 24, 128], &mut rng),
                    fill_f32(vec![krows, 8, 128], &mut rng),
                    fill_f32(vec![krows, 8, 128], &mut rng),
                    Tensor::u32(vec![krows], vec![0u32; krows]),
                    Tensor::u32(vec![krows], pos),
                ];
                if kept_sunk {
                    inputs.push(fill_f32(vec![krows, 24], &mut rng));
                }
                let want = run_kept(&gk, &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    cos >= k_cos && diff < k_diff,
                    "{want_name} kept {} {mask:?} chunk={chunk}: cos={cos:.6} diff={diff:.3e}",
                    kv_form.name()
                );
            }
        }
    }
}

#[test]
fn rocm_sunk_parity() {
    run_sunk_parity(
        Backend::Rocm,
        "flash_sunk_rocm",
        0.9999,
        2e-3,
        &[(F32_FORM, 0.9999, 2e-3)],
    );
}

fn cuda_gpu(arch: &str) -> Platform {
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits {
            group_bytes: 96 * 1024,
            ..Limits::assumed()
        },
        units: 128,
        bandwidth: 1500e9,
        integrated: false,
        memory: 32 << 30,
    })
}

#[test]
fn cuda_sunk_entries() {
    let src = cuda_sunk_source();
    for entry in [
        "cuda_flash_sunk_64_f32",
        "cuda_flash_sunk_64_bf16",
        "cuda_flash_sunk_64_fp8",
        "cuda_flash_sunk_128_f32",
        "cuda_flash_sunk_128_bf16",
        "cuda_flash_sunk_128_fp8",
    ] {
        assert!(src.contains(entry), "missing {entry}");
    }
}

#[test]
fn cuda_sunk_selection() {
    let g = common::kept_graph_sunk(Mask::Back(127), 256, 256, true);
    let sizes = [(Context, 256), (Rows, 128)];
    let cases: [(&str, &'static dyn Load, &str); 4] = [
        ("sm_120", F32_FORM, "cuda_flash_sunk_128_f32"),
        ("sm_120", BF16_FORM, "cuda_flash_sunk_128_bf16"),
        ("sm_120", FP8_FORM, "cuda_flash_sunk_128_fp8"),
        ("sm_80", BF16_FORM, "cuda_flash_sunk_128_bf16"),
    ];
    for (arch, kv_form, want_entry) in cases {
        let dev = Device::guess(&Settings::default())
            .on(cuda_gpu(arch))
            .pinned(Pins::default().kept(kv_form));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let hit = plan
            .steps
            .iter()
            .find(|s| s.rule == "flash_sunk_cuda")
            .unwrap_or_else(|| panic!("expected flash_sunk_cuda on {arch} kv={}", kv_form.name()));
        assert_eq!(&*hit.kernel.entry(), want_entry);
    }

    // sm_75 lacks BF16 MMA tiles.
    let dev75 = Device::guess(&Settings::default())
        .on(cuda_gpu("sm_75"))
        .pinned(Pins::default().kept(BF16_FORM));
    let plan75 = lower(&g, 0, &sizes, &dev75).unwrap();
    assert!(plan75.steps.iter().all(|s| s.rule != "flash_sunk_cuda"));
}

#[test]
fn cuda_sunk_parity() {
    run_sunk_parity(
        Backend::Cuda,
        "flash_sunk_cuda",
        0.9995,
        2e-2,
        &[(BF16_FORM, 0.9995, 2e-2), (FP8_FORM, 0.995, 8e-2)],
    );
}
