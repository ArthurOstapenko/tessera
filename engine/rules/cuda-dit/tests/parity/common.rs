//! Helpers shared by the parity tests.

use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{DType, DimExpr, DimName, Graph, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, Load, Weight, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{Linear, Model, PathSeg, Port, Role};

pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next_f32(&mut self, scale: f32) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((((x >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0) * scale
    }

    pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

pub(crate) fn pt(shape: &[usize], vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape.to_vec(), DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape.to_vec(), vals.to_vec())
    }
}

pub(crate) fn as_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// Knobs that turn on the opt-in rules, as `kernel:knob`.
pub(crate) const FUSED: &str = "cuda_adaln:enable cuda_dual_swiglu_mxfp8:enable cuda_flash_d512:enable \
    cuda_group_norm:enable cuda_mm_mxfp8_128_multi:fused_readers \
    cuda_nvfp4_dual:enable cuda_nvfp4_tiled:enable \
    cuda_qkv_norm_mrope:enable cuda_swiglu_mxfp8:enable fast_mm_mxfp8_mx8:tile_rereads \
    near_narrow_cuda:enable";

/// `dev` with every opt-in knob at `value`.
pub(crate) fn opted(mut dev: Device, value: u8) -> Device {
    for spot in FUSED.split_whitespace() {
        dev.knobs.parse(&format!("{spot}={value}")).unwrap();
    }
    dev
}

pub(crate) fn test_dev(gpu: Option<&Settings>, form: &'static dyn Load) -> Device {
    let pins = Pins::default().activations(form).outputs(form);
    let dev = gpu.map_or_else(
        || Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
        Device::guess,
    );
    let bars = "adaln group_norm group_norm_merge group_norm_silu group_norm_stats";
    let dev = bars.split_whitespace().fold(dev, Device::without);
    let mut dev = dev.pinned(pins).with_compute(Compute::Bf16);
    // The shared SwiGLU prep would win over the fused one.
    let shared = "cuda_mm_mxfp8_prefill:swiglu_prep=0";
    dev.knobs.parse(shared).unwrap();
    opted(dev, 1)
}

pub(crate) fn kp(shape: Vec<DimExpr>, dt: DType) -> Port {
    Port {
        role: Role::Keys,
        ty: TT::new(shape, dt),
    }
}

pub(crate) fn lower_has(g: &Graph, dims: &[(DimName, u64)], dev: &Device, want: &str) -> Plan {
    // Other models lack the knobs and keep the default rules.
    let plain = lower(g, 0, dims, &opted(dev.clone(), 0)).unwrap();
    let gates = FUSED
        .split_whitespace()
        .filter_map(|s| s.strip_suffix(":enable"));
    let opted: Vec<_> = (plain.steps.iter())
        .filter(|s| gates.clone().any(|k| s.rule.starts_with(k)))
        .collect();
    assert!(opted.is_empty(), "{want}: opt-in rules ran unasked");
    let plan = lower(g, 0, dims, dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(names.contains(&want), "expected {want}, got {names:?}");
    plan
}

pub(crate) fn check_close(got: &[f32], want: &[f32], min_cos: f32, max_rel: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch");
    let cos = cosine_f32(got, want);
    let max_abs = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len().max(1) as f32).sqrt();
    let rel = max_abs / rms.max(1e-3);
    assert!(
        cos >= min_cos && rel <= max_rel,
        "{tag}: cos={cos:.6} max_abs={max_abs:.4e} rel={rel:.4e}"
    );
}

pub(crate) fn mxfp8_dev(
    gpu: Option<&Settings>,
    form: &'static dyn Load,
) -> Option<(Device, &'static dyn Load)> {
    let mx8 = named("mxfp8")?;
    let pins = Pins::all(mx8).activations(form).outputs(form);
    let dev = test_dev(gpu, form).pinned(pins);
    mx_tiles(&dev).then_some((dev, mx8))
}

pub(crate) fn has(plan: &Plan, kernel: &str) -> bool {
    plan.steps.iter().any(|s| s.kernel.name() == kernel)
}

/// Warp-specialized GEMMs under `rule`, on small tiles too.
pub(crate) fn ws_dev(mut dev: Device, rule: &str, dense_max_k: usize) -> Device {
    let kvs = format!("ws:min_rows=128 ws:attn_out=1 ws:dense_max_k={dense_max_k}");
    for kv in kvs.split(' ').chain(["prefill:min_groups_128=1"]) {
        dev.knobs.parse(&format!("cuda_mm_mxfp8_{kv}")).unwrap();
    }
    dev.favoring(rule)
}

pub(crate) fn mx_tiles(dev: &Device) -> bool {
    let ok = dev.platform.mxfp8_tile().is_some();
    if !ok {
        eprintln!("skip: the device has no MXFP8 tiles");
    }
    ok
}

pub(crate) fn check_out(got: &[Tensor], want: &[Tensor], i: usize, cos: f32, rel: f32, tag: &str) {
    let (g, w) = (as_f32(&got[i]), want[i].floats().unwrap());
    check_close(&g, w, cos, rel, tag);
    // One wrong MX scale byte shows in its own row.
    let width = *want[i].shape.last().unwrap();
    let rows = g.chunks_exact(width).zip(w.chunks_exact(width));
    let worst = rows.map(|(a, b)| cosine_f32(a, b)).fold(1.0, f32::min);
    assert!(worst >= 0.99, "{tag}: worst row cos={worst:.5}");
}
pub(crate) fn run_gpu(plan: Plan, s: &Settings, ins: &[Tensor]) -> Vec<Tensor> {
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    open(plan, s).unwrap().run(&views).unwrap()
}

/// `plan`'s outputs with `ws` packed as `form` weights.
pub(crate) fn run_with(
    plan: Plan,
    s: &Settings,
    form: &'static dyn Load,
    ws: &[&[f32]],
    ins: &[Tensor],
) -> Vec<Tensor> {
    let mut r = open(plan, s).unwrap();
    for (i, v) in ws.iter().enumerate() {
        r.load_weight(i as u32, &Weight::Packed(form, form.pack(v)))
            .unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    r.run(&views).unwrap()
}

/// Reference weights with the MXFP8 kernels' rounding.
pub(crate) fn mx_ref(mx8: &dyn Load, shape: &[usize], v: &[f32]) -> Tensor {
    Tensor::f32(shape.to_vec(), mx8.roundtrip(v))
}

pub(crate) fn lin(m: &Model, nm: &str, r: usize, c: usize, dt: DType) -> Linear {
    Linear::of(m.weight(
        &[PathSeg::Field(nm.into())],
        TT::new(vec![(r as u64).into(), (c as u64).into()], dt),
    ))
}

pub(crate) fn cuda_run() -> Option<Settings> {
    runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda) && picked() == Some(Cuda))
}
