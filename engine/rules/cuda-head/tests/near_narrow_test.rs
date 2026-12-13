//! Selection and live CUDA parity tests for `near_narrow_out` and `near_narrow_in`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Seqs;
use tessera_graph::{DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, Weight};
use tessera_lower::{Device, Pins, Platform, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, PathSeg, Port, Role::Logits, Vector};

const TAPS: u64 = 9;

fn near_conv_graph(pixels: u64, cin: u64, cout: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 1)]);
    let px = Port {
        role: Logits,
        ty: TT::new(vec![Seqs.into(), pixels.into(), cin.into()], dt),
    };
    let pids = Port {
        role: Logits,
        ty: TT::new(vec![pixels.into(), TAPS.into()], DType::U32),
    };
    let [x, ids] = m.entry(Forward, [px, pids]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TT::new(vec![cout.into(), (TAPS * cin).into()], dt),
    ));
    let b = Vector::of(m.weight(
        &[PathSeg::Field("b".into())],
        TT::new(vec![cout.into()], dt),
    ));
    let near = x.permute(&[1, 0, 2]).gather(&ids).permute(&[2, 0, 1, 3]);
    let flat = near.reshape(vec![Seqs.into(), pixels.into(), (TAPS * cin).into()]);
    let y = flat.matmul(&w).add_vector(&b);
    m.finish([(Logits, &y)])
}

fn neighbours(h: usize, w: usize) -> Vec<u32> {
    let sent = (h * w) as u32;
    let mut out = Vec::with_capacity(h * w * 9);
    for r in 0..h {
        for c in 0..w {
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nr < h as isize && nc >= 0 && nc < w as isize {
                        out.push((nr as usize * w + nc as usize) as u32);
                    } else {
                        out.push(sent);
                    }
                }
            }
        }
    }
    out
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn as_tensor(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if !bf16 {
        return Tensor::f32(shape, vals.to_vec());
    }
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

fn as_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        return t.floats().unwrap().to_vec();
    }
    t.bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16))
        .collect()
}

#[test]
fn near_narrow_parity() {
    let gpu = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda));
    // 50 rows: half-warps of the last warp straddle the end.
    let (h, w) = (10usize, 5usize);
    let pixels = h * w;
    let ids = Tensor::u32(vec![pixels, 9], neighbours(h, w));

    for (cin, cout, want_name) in [
        (128usize, 3usize, "near_narrow_out"),
        (3usize, 128usize, "near_narrow_in"),
    ] {
        for bf16 in [false, true] {
            let dt = if bf16 { DType::Bf16 } else { DType::F32 };
            let mut pins = if bf16 {
                Pins::default().activations(BF16_FORM).outputs(BF16_FORM)
            } else {
                Pins::default()
            };
            if bf16 {
                pins = pins.pin("w", BF16_FORM).pin("b", BF16_FORM);
            }
            let mut dev = gpu
                .as_ref()
                .map_or_else(
                    || Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
                    Device::guess,
                )
                .pinned(pins);
            dev.knobs.parse("near_narrow_cuda:enable=1").unwrap();
            // The 64x64 `fast_mm_bf16_near` tile also takes these sizes.
            let dev = dev.favoring("near_narrow_cuda");
            let g = near_conv_graph(pixels as u64, cin as u64, cout as u64, dt);
            let plan = lower(&g, 0, &[(Seqs, 1)], &dev).unwrap();
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == want_name),
                "expected {want_name} for cin={cin} cout={cout} bf16={bf16}, got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );

            let Some(s) = &gpu else { continue };
            let xv: Vec<f32> = (0..(pixels * cin))
                .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                .collect();
            let wv: Vec<f32> = (0..(cout * 9 * cin))
                .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.02)
                .collect();
            let bv: Vec<f32> = (0..cout).map(|i| (i as f32 - 1.0) * 0.1).collect();

            let x_f32 = Tensor::f32(vec![1, pixels, cin], xv.clone());
            let w_f32 = Tensor::f32(vec![cout, 9 * cin], wv.clone());
            let b_f32 = Tensor::f32(vec![cout], bv.clone());
            let want = interp_run(
                &near_conv_graph(pixels as u64, cin as u64, cout as u64, DType::F32),
                &[w_f32, b_f32],
                0,
                &[x_f32, ids.clone()],
            )
            .unwrap();

            let mut run = open(plan, s).unwrap();
            let (ww, bw) = if bf16 {
                (
                    Weight::Packed(BF16_FORM, BF16_FORM.pack(&wv)),
                    Weight::Packed(BF16_FORM, BF16_FORM.pack(&bv)),
                )
            } else {
                (
                    Weight::Floats(Tensor::f32(vec![cout, 9 * cin], wv)),
                    Weight::Floats(Tensor::f32(vec![cout], bv)),
                )
            };
            run.load_weight(0, &ww).unwrap();
            run.load_weight(1, &bw).unwrap();
            let xt = as_tensor(vec![1, pixels, cin], &xv, bf16);
            let got = run.run(&[xt.view(), ids.view()]).unwrap();
            let (af, bf) = (as_f32(&got[0]), want[0].floats().unwrap());
            let cos = cosine_f32(&af, bf);
            let rel = af
                .iter()
                .zip(bf)
                .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let tol = if bf16 { 2e-2 } else { 1e-5 };
            assert!(
                rel <= tol && cos > 0.9999,
                "{want_name} bf16={bf16}: max_rel={rel} max_abs={} cos={cos}",
                max_abs_diff(&af, bf)
            );
        }
    }
}
