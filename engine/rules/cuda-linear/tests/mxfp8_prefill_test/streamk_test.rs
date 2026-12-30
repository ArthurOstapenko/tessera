//! Persistent Stream-K MXFP8 prefill lowering and GPU parity tests.

use super::super::*;
use tessera_cuda_linear as _;

#[test]
fn streamk_lowering_and_parity() {
    let sm120 = cuda_plat("sm_120", 188, 1792e9, 99 * 1024);
    let dev = dev_on(sm120, pins_mx8(BF16_FORM, BF16_FORM), Compute::Bf16).favoring(K128);
    for (m, n, k, want) in [
        (2048u64, 3072u64, 1536u64, "cuda_mxfp8_128_streamk_full"),
        (1024, 3072, 16384, "cuda_mxfp8_128_streamk_full"),
        (2048, 2960, 1024, "cuda_mxfp8_128_streamk"),
        (2048, 16384, 3072, "cuda_mxfp8_128_plain"),
        (2048, 576, 3072, "cuda_mxfp8_128_plain"),
        (2048, 1024, 3072, "cuda_mxfp8_128_plain"),
    ] {
        let p = low(&bf_mm(n, k), m, &dev);
        assert!(has_entry(&p, want), "{m}x{n}x{k}: {:?}", names(&p));
        let p0 = low(&bf_mm(n, k), m, &pf_knobs(dev.clone(), &["stream_k=0"]));
        assert!(!has_prefix(&p0, "cuda_mxfp8_128_streamk"));
    }
    let Some(s) = cuda_settings().filter(|s| Device::guess(s).platform.mxfp8_tile().is_some())
    else {
        return;
    };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let units = Device::guess(&s).platform.units;
    let nt = if units >= 32 { 16usize } else { 4usize };
    let mt = units.div_ceil(nt).max(2);
    let (m_full, m_tail) = (mt * 128, (mt - 1) * 128 + 1);
    let (n_full, n_tail) = (nt * 128, (nt - 1) * 128 + 16);
    let (full, part) = ("cuda_mxfp8_128_streamk_full", "cuda_mxfp8_128_streamk");
    for &(bf16, m, n, k, want) in &[
        (true, m_full, n_full, 1024usize, full),
        (true, m_tail, n_tail, 1024, part),
        (false, m_tail, n_full, 1024, full),
        (false, m_tail, n_tail, 512, part),
    ] {
        let (act, dt) = act_form(bf16);
        let base = live_dev(&s, pins_mx8(act, act), Compute::Bf16).favoring(K128);
        // sm_121 gives wide mid-batch shapes to mx8. Keep them here.
        let on = pf_knobs(base, &["min_groups_128=1", "wide_min_rows_128=16"]);
        let off = pf_knobs(on.clone(), &["stream_k=0"]);
        let g = mm_graph(n as u64, k as u64, false, dt);
        let (ps, pb) = (low(&g, m as u64, &on), low(&g, m as u64, &off));
        assert!(has_entry(&ps, want), "{m}x{n}x{k}: {:?}", names(&ps));
        let mut rng = Noise(0x57EA_0001 ^ (m as u64 * 13) ^ (n as u64 * 7) ^ k as u64);
        let w = rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
        let x: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.4).collect();
        let x_in = act_in(vec![m, k], &x, bf16);
        let ys = gpu_out(ps, &s, &[&w], std::slice::from_ref(&x_in));
        let yb = gpu_out(pb, &s, &[&w], &[x_in]);
        let cos = tessera_testkit::cosine_f32(&ys, &yb);
        assert!(cos >= 0.9999, "streamk {m}x{n}x{k} bf16={bf16}: cos={cos}");
    }
}
