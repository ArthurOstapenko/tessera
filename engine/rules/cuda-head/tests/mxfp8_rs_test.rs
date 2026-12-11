//! Live CUDA parity of row-scaled MXFP8 weights in DiT GEMMs.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, TensorType as TT};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, Load, Weight, named};
use tessera_lower::{Compute, Device, Pins, Platform, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::cosine_f32;
use tessera_trace::{EntryKind::Forward, Linear, Model, PathSeg, Port, Role};

const K_IN: usize = 768;
const N_FFN: usize = 1536;
const N_OUT: usize = 272;
const ROWS: usize = 193;

/// SwiGLU MLP: `w1` and `w3` from `x`, then `w2`.
fn mlp(dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 512)]);
    let lin = |name: &str, r: usize, c: usize| {
        let ty = TT::new(vec![(r as u64).into(), (c as u64).into()], dt);
        Linear::of(m.weight(&[PathSeg::Field(name.into())], ty))
    };
    let (w1, w3, w2) = (
        lin("w1", N_FFN, K_IN),
        lin("w3", N_FFN, K_IN),
        lin("w2", N_OUT, N_FFN),
    );
    let ty = TT::new(vec![Rows.into(), (K_IN as u64).into()], dt);
    let [x] = m.entry(
        Forward,
        [Port {
            role: Role::Keys,
            ty,
        }],
    );
    let y = x.matmul(&w1).act(Act::Silu).mul(&x.matmul(&w3)).matmul(&w2);
    m.finish([(Role::Logits, &y)])
}

/// Rows of very different sizes, so row scales matter.
fn weight(seed: &mut u64, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let size = 0.02 * (1 + r % 13) as f32;
        for _ in 0..cols {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            out.push(((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * size);
        }
    }
    out
}

#[test]
fn row_scaled_mlp_parity() {
    let run = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let gpu = run.filter(|_| picked() == Some(Cuda));
    // Plain 128x128 kernels, then warp-specialized dense and copied rows.
    for (form, ws) in [
        ("mxfp8_rs", None),
        ("mxfp8_rs", Some(8192)),
        ("mxfp8_rs", Some(0)),
        ("mxfp8_tile_rs", Some(0)),
    ] {
        let rs: &'static dyn Load = named(form).unwrap();
        let pins = Pins::all(rs).activations(BF16_FORM).outputs(BF16_FORM);
        let gb10 = || Device::default().on(Platform::preset("cuda", "sm_121").unwrap());
        let dev = gpu.as_ref().map_or_else(gb10, Device::guess);
        let mut dev = dev.pinned(pins).with_compute(Compute::Bf16);
        // The Ideogram recipes turn these on.
        for kv in [
            "cuda_dual_swiglu_mxfp8:enable",
            "cuda_mm_mxfp8_128_multi:fused_readers",
        ] {
            dev.knobs.parse(&format!("{kv}=1")).unwrap();
        }
        if dev.platform.mxfp8_tile().is_none() {
            eprintln!("skip: the device has no MXFP8 tiles");
            return;
        }
        if let Some(dense) = ws {
            for kv in ["ws:min_rows=128", "prefill:min_groups_128=1"] {
                dev.knobs.parse(&format!("cuda_mm_mxfp8_{kv}")).unwrap();
            }
            let kv = format!("cuda_mm_mxfp8_ws:dense_max_k={dense}");
            dev.knobs.parse(&kv).unwrap();
            dev = dev.favoring("cuda_dual_swiglu_mxfp8");
        }
        let plan = lower(&mlp(DType::Bf16), 0, &[(Rows, ROWS as u64)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
        let want_ws = ws.is_some();
        let dual = ["cuda_dual_swiglu_mxfp8", "cuda_dual_swiglu_mxfp8_ws"][usize::from(want_ws)];
        let mm = ["cuda_mm_mxfp8_128", "cuda_mm_mxfp8_ws"][usize::from(want_ws)];
        assert!(names.contains(&dual), "{names:?}");
        assert!(names.iter().any(|n| n.starts_with(mm)), "{names:?}");
        let Some(s) = &gpu else {
            eprintln!("skip: no CUDA device, plans only");
            continue;
        };
        let mut seed = 0x5EED_F8F8;
        let shapes = [[N_FFN, K_IN], [N_FFN, K_IN], [N_OUT, N_FFN]];
        let packed: Vec<_> = (shapes.iter())
            .map(|&[r, c]| rs.pack_shape(&[r, c], &weight(&mut seed, r, c)))
            .collect();
        let refs: Vec<_> = (shapes.iter().zip(&packed))
            .map(|(sh, b)| Tensor::f32(sh.to_vec(), rs.unpack_all(b)))
            .collect();
        let x: Vec<f32> = BF16_FORM.roundtrip(&weight(&mut seed, ROWS, K_IN));
        let want = interp_run(
            &mlp(DType::F32),
            &refs,
            0,
            &[Tensor::f32(vec![ROWS, K_IN], x.clone())],
        );
        let want = want.unwrap().remove(0).view().to_f32().unwrap();
        let mut r = open(plan, s).unwrap();
        for (at, b) in packed.into_iter().enumerate() {
            r.load_weight(at as u32, &Weight::Packed(rs, b)).unwrap();
        }
        let x_in = Tensor::from_bytes(vec![ROWS, K_IN], DType::Bf16, &BF16_FORM.pack(&x));
        let got = r
            .run(&[x_in.view()])
            .unwrap()
            .remove(0)
            .view()
            .to_f32()
            .unwrap();
        let cos = cosine_f32(&got, &want);
        assert!(cos >= 0.996, "ws={ws:?}: cos={cos:.6}");
        let rows = got
            .as_chunks::<N_OUT>()
            .0
            .iter()
            .zip(want.as_chunks::<N_OUT>().0);
        let worst = rows.map(|(a, b)| cosine_f32(a, b)).fold(1.0, f32::min);
        assert!(worst >= 0.99, "ws={ws:?}: worst row cos={worst:.5}");
    }
}
