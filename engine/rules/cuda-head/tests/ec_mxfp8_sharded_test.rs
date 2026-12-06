//! Sharded upload and raw-fallback CUDA parity tests for `cuda_ec_mxfp8`.

use tessera_cuda_head as _;
use tessera_rules as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_lower::form::{Weight, named};
use tessera_lower::{Device, Pins, Share, lower};
use tessera_mem::block::MXFP8;
use tessera_mem::ec_mxfp8::{EcMxfp8, pack_matrix, pack_mxfp8};
use tessera_mem::form::Form;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::linear;

#[test]
fn ec_sharded_raw() {
    tessera_gpukit::testing::require_gpu();
    let Some(s) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (m, whole_n, k) = (1usize, 128usize, 512usize);
    let mut noise = Noise(4242);
    let x: Vec<f32> = (0..m * k).map(|_| noise.draw() * 0.1).collect();
    let w: Vec<f32> = (0..whole_n * k).map(|_| noise.draw() * 0.1).collect();
    let whole_ec = pack_matrix(&w, whole_n, k);
    let all_w = EcMxfp8.unpack_all(&whole_ec);
    let w_ref = Tensor::f32(vec![64, k], all_w[64 * k..128 * k].to_vec());
    let xt = Tensor::f32(vec![m, k], x);
    let g = linear(&[Dim::bounded(Rows, 64)], 64, k as u64);
    let want = tessera_interp::run(&g, &[w_ref], 0, std::slice::from_ref(&xt)).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let ec = named("ec_mxfp8").unwrap();
    let dev = Device::guess(&s).pinned(Pins::default().pin("w", ec));
    let mut plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
    plan.weights[0].share = Some(Share {
        axis: 0,
        first: 64,
        count: 64,
        whole: whole_n,
        inner: k,
        outer_axis: None,
    });
    let mut runner = open(plan, &s).unwrap();
    runner
        .load_weight(0, &Weight::Packed(ec, whole_ec))
        .unwrap();
    let got = runner.run(&[xt.view()]).unwrap()[0]
        .view()
        .to_f32()
        .unwrap();
    for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4,
            "sharded @{i}"
        );
    }

    let mut raw = vec![0u8; 64 * (k / 32) * 33];
    for (bi, blk) in raw.as_chunks_mut::<33>().0.iter_mut().enumerate() {
        blk[0] = 127;
        for (j, b) in blk[1..].iter_mut().enumerate() {
            let v = ((bi * 37 + j * 13) & 0xFF) as u8;
            *b = if (v & 0x7F) == 0x7F { v ^ 1 } else { v };
        }
    }
    let w_raw = Tensor::f32(vec![64, k], MXFP8.unpack_all(&raw));
    let want_raw = tessera_interp::run(&g, &[w_raw], 0, std::slice::from_ref(&xt)).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let mut r2 = open(lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap(), &s).unwrap();
    r2.load_packed(0, &pack_mxfp8(&raw, 64, k)).unwrap();
    let got_raw = r2.run(&[xt.view()]).unwrap()[0].view().to_f32().unwrap();
    for (i, (&a, &b)) in want_raw.iter().zip(&got_raw).enumerate() {
        let rel = (a - b).abs() / a.abs().max(1.0);
        assert!(a.is_finite() && b.is_finite() && rel <= 1e-4, "raw @{i}");
    }
}
