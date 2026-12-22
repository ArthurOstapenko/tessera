//! NVFP4 picks, and GPU runs against host-quantized references.

use tessera_cuda_nvfp4 as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::{Act, Bf16, DType, Dim, DimName::Rows, E4M3, Graph, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::{Device, Pins, Plan, Platform, form, form::BF16_FORM as BF16, lower};
use tessera_mem::form::Form;
use tessera_mem::nvfp4::{NVFP4_MMA, e2m1, e2m1_value, fit_block};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Norm, PathSeg, Port, Role, Vector};

fn amax(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

/// The nearest scale for 16 values, and their codes.
fn rtn(blk: &[f32], ls: f32) -> (u8, [u8; 8]) {
    let s = E4M3::from(amax(blk) / (6.0 * ls)).0 * u8::from(amax(blk) > 0.0 && ls > 0.0);
    let mut codes = [0u8; 8];
    for (j, v) in blk.iter().enumerate().filter(|_| s > 0) {
        codes[j / 2] |= e2m1(v * (1.0 / (E4M3(s).to_f32() * ls))) << (4 * (j % 2));
    }
    (s, codes)
}

/// Rows quantized as the GPU quantizes, then dequantized.
fn quant_ref(x: &[f32], k: usize, chunk: usize) -> Vec<f32> {
    let dual = chunk < k;
    let pow2 = |c: &[f32]| f32::from_bits((amax(c) / 2688.0).to_bits().next_multiple_of(1 << 23));
    let mut out = vec![0.0f32; x.len()];
    for (row, o) in x.chunks(k).zip(out.chunks_mut(k)) {
        let top = row.chunks(chunk).map(pow2).fold(0.0, f32::max);
        for (c, oc) in row.chunks(chunk).zip(o.chunks_mut(chunk)) {
            // The dual GEMM rounds on powers of two. Others search.
            let ls = if dual { pow2(c) } else { amax(row) / 2688.0 };
            let fit: fn(&[f32], f32) -> (u8, [u8; 8]) = if dual { rtn } else { fit_block };
            for (blk, ob) in c.chunks(16).zip(oc.chunks_mut(16)) {
                let (s, codes) = fit(blk, ls);
                let d = E4M3(s).to_f32() * ls;
                let up = E4M3::from(d / top.max(f32::MIN_POSITIVE)).to_f32() * top;
                let d = [d, up][usize::from(dual)];
                for (j, q) in ob.iter_mut().enumerate() {
                    *q = e2m1_value(codes[j / 2] >> (4 * (j % 2))) * d;
                }
            }
        }
    }
    out
}

fn mm(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    let dot = |r: &[f32]| {
        w.chunks(k)
            .map(|c| c.iter().zip(r).map(|(a, b)| a * b).sum::<f32>())
            .collect::<Vec<_>>()
    };
    x.chunks(k).flat_map(dot).collect()
}

/// Matmul or SwiGLU MLP. Mode 1: bf16. Mode 2: AdaLN.
fn graph(k: usize, n: usize, ffn: Option<usize>, mode: u8) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let dt = if mode > 0 { DType::Bf16 } else { DType::F32 };
    let ty = |shape: Vec<tessera_graph::DimExpr>| TT::new(shape, dt);
    let lin = |nm: &str, r: usize, c: usize| {
        let path = [PathSeg::Field(nm.into())];
        Linear::of(m.weight(&path, ty(vec![(r as u64).into(), (c as u64).into()])))
    };
    let vecs = || Port {
        role: Role::Keys,
        ty: ty(vec![(k as u64).into()]),
    };
    let rows = Port {
        role: Role::Logits,
        ty: ty(vec![Rows.into(), (k as u64).into()]),
    };
    let [mut x, w_pre, scale] = m.entry(Forward, [rows, vecs(), vecs()]);
    if mode == 2 {
        let n1 = x.rms_norm(&Norm::of(w_pre), 1e-5);
        x = n1.mul_vector(&Vector::of(scale)).add(&n1);
    }
    let y = match ffn {
        Some(f) => {
            let (w1, w3, w2) = (lin("w1", f, k), lin("w3", f, k), lin("w2", n, f));
            x.matmul(&w1).act(Act::Silu).mul(&x.matmul(&w3)).matmul(&w2)
        }
        None => x.matmul(&lin("w", n, k)),
    };
    m.finish([(Role::Logits, &y)])
}

/// `dev` with the opt-in NVFP4 and AdaLN rules on.
fn opted(mut dev: Device, stages: u32) -> Device {
    let on = ["cuda_adaln", "cuda_nvfp4_dual", "cuda_nvfp4_tiled"].map(|k| format!("{k}:enable=1"));
    let st = format!("cuda_nvfp4_tiled:stages={stages}");
    for kv in on.iter().chain((stages != 3).then_some(&st)) {
        dev.knobs.parse(kv).unwrap();
    }
    dev
}

#[test]
fn nvfp4_mm_cuda() {
    let pins = Pins::all(form::named("nvfp4_mma").unwrap());
    let g = graph(512, 256, Some(256), 2);
    let want = [
        "cuda_adaln_nvfp4_prep_pre",
        "cuda_nvfp4_dual",
        "cuda_nvfp4_fix",
        "cuda_nvfp4_tiled",
    ];
    for (arch, on) in [("sm_121", true), ("sm_89", false)] {
        let d = Device::default().on(Platform::preset("cuda", arch).unwrap());
        let d = d.pinned(pins.clone().activations(BF16));
        let opt_in = |p: Plan| p.steps.iter().any(|s| s.rule.contains("nvfp4"));
        let ran = lower(&g, 0, &[(Rows, 300)], &d).is_ok_and(opt_in);
        assert!(!ran, "{arch}: NVFP4 rules ran without their knobs");
        let steps = lower(&g, 0, &[(Rows, 300)], &opted(d, 3)).map(|p| p.steps);
        let names: Vec<_> = steps.iter().flatten().map(|s| s.kernel.name()).collect();
        assert_eq!(names == want, on, "{arch}: {names:?}");
    }
    tessera_gpukit::testing::require_gpu();
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    if picked() != Some(Backend::Cuda) || Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    let mut rng = Noise(4711);
    // Partial tiles, pipeline wrap, fused MLP, 2 stages, NaN rows.
    for (m, n, k, ffn, mode, stages) in [
        (300, 144, 512, None, 1, 3),
        (129, 128, 768, None, 0, 3),
        (40, 400, 1024, Some(512), 1, 3),
        (300, 256, 256, Some(1280), 0, 2),
        (300, 144, 512, None, 2, 3),
        (200, 256, 256, Some(512), 2, 3),
    ] {
        let mut draw = |n: usize, s: &[f32]| -> Vec<f32> {
            (0..n)
                .map(|i| Bf16::from(rng.draw() * s[(i / k) % s.len()]).to_f32())
                .collect()
        };
        let mut x: Vec<f32> = draw(m * k, &[0.01, 1.0, 30.0, 0.0]);
        x[3] = f32::NAN;
        let shapes = ffn.map_or(vec![(n, k)], |f| vec![(f, k), (f, k), (n, f)]);
        let ws: Vec<_> = shapes
            .iter()
            .map(|&(r, c)| NVFP4_MMA.pack_shape(&[r, c], &draw(r * c, &[0.05])))
            .collect();
        let wd: Vec<_> = ws.iter().map(|w| NVFP4_MMA.unpack_all(w)).collect();
        let v: Vec<f32> = (0..k)
            .map(|i| Bf16::from(0.5 + (i % 7) as f32 * 0.1).to_f32())
            .collect();
        // The AdaLN pre-norm: `rms_norm(x) w_pre (1 + scale)`.
        let mut h = x.clone();
        for r in h.chunks_mut(k).filter(|_| mode == 2) {
            let inv = 1.0 / (r.iter().map(|a| a * a).sum::<f32>() / k as f32 + 1e-5).sqrt();
            r.iter_mut()
                .zip(&v)
                .for_each(|(a, w)| *a *= inv * w * (1.0 + w));
        }
        let xq = quant_ref(&h, k, k);
        let want = match ffn {
            Some(f) => {
                let (gate, up) = (mm(&xq, &wd[0], k), mm(&xq, &wd[1], k));
                let h: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                mm(&quant_ref(&h, f, 64), &wd[2], f)
            }
            None => mm(&xq, &wd[0], k),
        };
        let p = [pins.clone(), pins.clone().activations(BF16)][usize::from(mode > 0)].clone();
        let plan = lower(
            &graph(k, n, ffn, mode),
            0,
            &[(Rows, m as u64)],
            &opted(Device::guess(&s).pinned(p), stages),
        )
        .unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let prep = ["cuda_nvfp4_quant", "cuda_adaln_nvfp4_prep"][usize::from(mode == 2)];
        assert!(
            names[0].starts_with(prep) && names.last() == Some(&"cuda_nvfp4_tiled"),
            "{names:?}"
        );
        let used = plan.inputs.len();
        let mut r = tessera_run::open(plan, &s).unwrap();
        for (i, w) in ws.iter().enumerate() {
            r.load_weight(i as u32, &form::Weight::Packed(&NVFP4_MMA, w.clone()))
                .unwrap();
        }
        let t = |shape: Vec<usize>, v: &[f32]| match mode {
            0 => Tensor::f32(shape, v.to_vec()),
            _ => Tensor::from_bytes(shape, DType::Bf16, &BF16.pack(v)),
        };
        let ins = [t(vec![m, k], &x), t(vec![k], &v), t(vec![k], &v)];
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = r.run(&views[..used]).unwrap()[0].view().to_f32().unwrap();
        assert!(got[..n].iter().all(|v| v.is_nan()), "{m}x{n}x{k}");
        let (got, want) = (&got[n..], &want[n..]);
        let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
        let norm: f32 = want.iter().map(|b| b * b).sum();
        // GPU sums before a quantizer may flip its choices.
        let tol = [5e-3, 1e-2, 3e-2][(usize::from(mode) + 2 * usize::from(ffn.is_some())).min(2)];
        assert!(
            err.sqrt() <= tol * norm.sqrt(),
            "{m}x{n}x{k} {ffn:?}: {err} of {norm}"
        );
    }
}
