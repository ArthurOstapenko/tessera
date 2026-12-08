//! Entry and GPU edge tests for split-K sunk decode attention.

use tessera_attention as _;
use tessera_kernels as _;

mod common;
use common::{RaggedCase as Case, ragged_graph, run_step};
use tessera_cuda_rocm_attention::{cuda_decode_source, rocm_decode_source};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{Graph, Mask};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::FP8_FORM;
use tessera_lower::{Compute, Device, Pins, Settings, Source, Step, lower};
use tessera_run::open;

fn decode_graph(c: Case, kept: bool) -> Graph {
    ragged_graph(c, kept, if kept { 16 } else { 128 })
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
        "rocm_dec_grp_256_nvfp4",
        "rocm_dec_sunk_256_int4",
        "rocm_dec_sunk_256_nvfp4",
        "rocm_dec_verify_256_nvfp4",
    ];
    for entry in dec_entries().iter().map(String::as_str).chain(grp) {
        assert!(src.contains(entry), "missing {entry}");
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

fn gpu_live(backend: Backend) -> Option<(Settings, Platform)> {
    let settings = common::live(backend)?;
    let g = decode_graph(Case(1, 64, 4, 2, 64, Mask::Causal, 0, 0, false), false);
    let platform = common::live_platform(&settings, &g, &[(Context, 64), (Rows, 1)]);
    Some((settings, platform))
}

fn cuda_bf16_live() -> Option<(Settings, Platform)> {
    gpu_live(Backend::Cuda).filter(|(_, p)| p.fp16_tile().is_some())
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
    let g = common::kept_graph_seqs(2, Mask::Causal, 64, 16, 128, false);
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
    let g = common::kept_graph_seqs(2, Mask::Causal, 64, 16, 128, false);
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
    let g = common::kept_graph_seqs(2, Mask::Causal, ctx as u64, rows as u64, 128, false);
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
