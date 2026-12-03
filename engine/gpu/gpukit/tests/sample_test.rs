//! Parity tests for on-GPU F32 logit sampling.

use tessera_gpukit::sample::SampleRow;

/// The host sampler's argmax and kept `(id, weight)` pairs.
fn cpu_weights(logits: &[f32], p: SampleRow) -> (u32, Vec<(u32, f32)>) {
    let mut best_id = 0u32;
    let mut best = f32::NEG_INFINITY;
    let mut found = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (!found || v > best || (v == best && (i as u32) < best_id)) {
            best = v;
            best_id = i as u32;
            found = true;
        }
    }
    if p.temp <= 0.0 || !best.is_finite() {
        return (best_id, Vec::new());
    }
    let mut floor = best - 20.0 * p.temp;
    if p.min_p > 0.0 {
        floor = floor.max(best + p.temp * p.min_p.ln());
    }
    let mut cands: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v.is_finite() && v >= floor).then_some((i as u32, v)))
        .collect();
    if cands.len() <= 1 {
        return (best_id, Vec::new());
    }
    let by_logit = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if p.top_k > 0 && cands.len() > p.top_k as usize {
        cands.sort_unstable_by(by_logit);
        cands.truncate(p.top_k as usize);
    }
    if p.top_p < 1.0 && cands.len() > 1 {
        cands.sort_unstable_by(by_logit);
        let total: f32 = cands
            .iter()
            .map(|&(_, v)| ((v - best) / p.temp).exp())
            .sum();
        let limit = p.top_p * total;
        let mut acc = 0.0f32;
        let mut keep = cands.len();
        for (i, &(_, v)) in cands.iter().enumerate() {
            acc += ((v - best) / p.temp).exp();
            if acc >= limit {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let weights = cands
        .into_iter()
        .map(|(id, v)| (id, ((v - best) / p.temp).exp()))
        .collect();
    (best_id, weights)
}

fn cpu_sample_row(logits: &[f32], p: SampleRow) -> u32 {
    let (best_id, weights) = cpu_weights(logits, p);
    let total: f32 = weights.iter().map(|c| c.1).sum();
    let target = p.unit * total;
    let mut acc = 0.0f32;
    for &(id, w) in &weights {
        acc += w;
        if target < acc {
            return id;
        }
    }
    weights.last().map_or(best_id, |c| c.0)
}

#[test]
fn sample_row_layout() {
    assert_eq!(std::mem::size_of::<SampleRow>(), 20);
    assert_eq!(std::mem::align_of::<SampleRow>(), 4);
    let p = SampleRow {
        temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        unit: 0.5,
        top_k: 0,
    };
    assert_eq!(cpu_sample_row(&[-1.0, 3.0, 3.0, f32::NAN], p), 1);
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod device {
    use super::{SampleRow, cpu_sample_row, cpu_weights};
    use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
    use tessera_gpukit::launch::Launch;
    use tessera_gpukit::sample::DeviceSampler;
    use tessera_gpukit::testing;

    const VOCAB: usize = 200_058;

    fn row(temp: f32, top_p: f32, min_p: f32, unit: f32, top_k: u32) -> SampleRow {
        SampleRow {
            temp,
            top_p,
            min_p,
            unit,
            top_k,
        }
    }

    /// The device context, or `None` where tests may skip.
    fn opened<D: Device + Launch<Kernel = <D as Device>::Kernel>>() -> Option<&'static D> {
        testing::require_gpu();
        let ctx = match cached_context::<D>() {
            Ok(ctx) => ctx,
            Err(e) => {
                let required = testing::gpu_required(D::BACKEND);
                assert!(!required, "the required GPU did not open: {e}");
                return None;
            }
        };
        if !DeviceSampler::<D>::supported(ctx) {
            let mut sampler = DeviceSampler::<D>::open().unwrap();
            let refused = sampler.draw(ctx, 0, 1, &[row(1.0, 1.0, 0.0, 0.5, 0)]);
            assert!(refused.is_err(), "a 64-lane device drew");
            return None;
        }
        Some(ctx)
    }

    pub(super) fn parity<D: Device + Launch<Kernel = <D as Device>::Kernel>>() {
        let Some(ctx) = opened::<D>() else {
            return;
        };
        let vocab = VOCAB;
        let mut logits = vec![-100.0f32; 12 * vocab];
        // Row 0: greedy with ties and NaN.
        logits[17] = 5.0;
        logits[12345] = f32::NAN;
        logits[199_999] = 5.0;
        // Row 1: exact <= 256 candidates with top_k + top_p.
        for k in 0..80 {
            logits[vocab + k * 2500] = 10.0 - k as f32 * 0.15;
        }
        // Row 2: min_p filtering.
        for k in 0..40 {
            logits[2 * vocab + 3 + k * 4000] = 8.0 - k as f32 * 0.25;
        }
        // Row 3: > 256 candidates, pure temperature draw.
        for k in 0..600 {
            logits[3 * vocab + k * 333] = 4.0 - (k % 20) as f32 * 0.1;
        }
        // Row 4: > 256 candidates with top_k + top_p.
        for k in 0..600 {
            logits[4 * vocab + k * 333] = 6.0 - (k as f32) * 0.01;
        }
        // Rows 5 and 6: top_p meets equal weights exactly.
        for k in 0..300 {
            logits[5 * vocab + 7 + k * 600] = 5.0;
            logits[6 * vocab + 7 + k * 600] = 5.0;
        }
        // Row 7: `total_cmp` puts +0 above -0.
        logits[7 * vocab + 10] = -0.0;
        logits[7 * vocab + 20] = 0.0;
        // Row 8: an unfused `20 * temp` drops the first logit.
        logits[8 * vocab + 3] = -(2.0f32.powi(-27));
        logits[8 * vocab + 9] = 1.0;
        // Row 9: a tail before the max takes low units.
        for k in 0..128 {
            logits[9 * vocab + 1 + 2 * k] = -17.0;
        }
        logits[9 * vocab + 300] = 0.0;
        // Row 10: a top_k cutting nothing draws in id order.
        logits[10 * vocab + 3] = -20.0;
        logits[10 * vocab + 9] = 0.0;
        // Row 11: F32 prefixes round the top-p cut.
        logits[11 * vocab] = 0.0;
        logits[11 * vocab + 1] = -(2.0f32.powi(-24));
        logits[11 * vocab + 2] = -(2.0f32.powi(-24));
        for k in 3..257 {
            logits[11 * vocab + k] = -1.0;
        }
        let params = [
            row(0.0, 1.0, 0.0, 0.5, 0),
            row(0.7, 0.9, 0.0, 0.42, 40),
            row(0.8, 1.0, 0.05, 0.73, 0),
            row(1.0, 1.0, 0.0, 0.37, 0),
            row(0.9, 0.9, 0.0, 0.25, 50),
            row(1.0, 0.1, 0.0, 0.99, 10),
            row(1.0, 0.1, 0.0, 0.99, 0),
            row(1.0, 1.0, 0.0, 0.5, 1),
            row(0.05, 1.0, 0.0, 0.0, 0),
            row(1.0, 1.0, 0.0, 3.0e-6, 129),
            row(1.0, 1.0, 0.0, 0.0, 2),
            row(1.0, 2.0 / 3.0, 0.0, 0.9, 3),
        ];
        let buf = DeviceBuffer::alloc(ctx, logits.len() * 4).unwrap();
        buf.write_f32(&logits).unwrap();
        let mut sampler = DeviceSampler::<D>::open().unwrap();
        let got = sampler.draw(ctx, buf.device_ptr(), vocab, &params).unwrap();
        // Host and device draw these rows in the same order.
        for (r, &p) in params.iter().enumerate() {
            let want = cpu_sample_row(&logits[r * vocab..(r + 1) * vocab], p);
            assert_eq!(got[r], want, "row {r} mismatch");
        }
    }

    /// A seeded row: peaked head, normal tail, rounded to `step`.
    fn tail_row(step: f32) -> Vec<f32> {
        let mut state = 0x5eed_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut logits = Vec::with_capacity(VOCAB);
        for _ in 0..VOCAB {
            let (a, b) = (next().max(1e-12), next());
            let z = (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
            let v = (2.0 * z) as f32;
            logits.push(if step > 0.0 {
                (v / step).round() * step
            } else {
                v
            });
        }
        for k in 0..24 {
            logits[(k * 7919 + 101) % VOCAB] = 14.0 - 0.4 * k as f32;
        }
        logits
    }

    /// One thousand equal logits over a floor-cut rest.
    fn flat_row() -> Vec<f32> {
        let mut logits = vec![-100.0f32; VOCAB];
        for k in 0..1000 {
            logits[k * 199 + 7] = 5.0;
        }
        logits
    }

    /// Draws stratified units per setting and bounds each token's count.
    pub(super) fn spread<D: Device + Launch<Kernel = <D as Device>::Kernel>>() {
        let Some(ctx) = opened::<D>() else {
            return;
        };
        let batch = 128usize;
        let settings = [
            row(1.0, 1.0, 0.0, 0.0, 0),
            row(0.6, 1.0, 0.05, 0.0, 0),
            row(0.7, 0.95, 0.0, 0.0, 0),
            row(0.8, 1.0, 0.0, 0.0, 40),
            row(0.9, 0.9, 0.0, 0.0, 50),
        ];
        let mut sampler = DeviceSampler::<D>::open().unwrap();
        let mut worst = Vec::new();
        // Coarse and flat rows hold equal logits at each cut.
        let rows = [
            ("smooth", tail_row(0.0), 4_096usize),
            ("coarse", tail_row(0.25), 4_096),
            ("flat", flat_row(), 32_768),
        ];
        for (name, logits, n) in rows {
            let copies: Vec<f32> = (0..batch).flat_map(|_| logits.iter().copied()).collect();
            let buf = DeviceBuffer::alloc(ctx, copies.len() * 4).unwrap();
            buf.write_f32(&copies).unwrap();
            for p in settings {
                let (best, weights) = cpu_weights(&logits, p);
                let mut want = vec![0f64; VOCAB];
                let total: f64 = weights.iter().map(|c| c.1 as f64).sum();
                for &(id, w) in &weights {
                    want[id as usize] = w as f64 / total;
                }
                if weights.is_empty() {
                    want[best as usize] = 1.0;
                }
                let mut count = vec![0f64; VOCAB];
                for start in (0..n).step_by(batch) {
                    let rows: Vec<SampleRow> = (start..start + batch)
                        .map(|j| SampleRow {
                            unit: ((j as f64 + 0.5) / n as f64) as f32,
                            ..p
                        })
                        .collect();
                    for id in sampler.draw(ctx, buf.device_ptr(), VOCAB, &rows).unwrap() {
                        count[id as usize] += 1.0;
                    }
                }
                let mut dev = 0f64;
                let mut tv = 0f64;
                for (c, w) in count.iter().zip(&want) {
                    dev = dev.max((c - w * n as f64).abs());
                    tv += (c / n as f64 - w).abs() / 2.0;
                    assert!(
                        *w > 0.0 || *c == 0.0,
                        "{name} {p:?}: draw outside the support"
                    );
                }
                eprintln!(
                    "{name} {p:?}: {} kept, max count error {dev:.2}, tv {tv:.2e}",
                    weights.len()
                );
                worst.push((dev, name, p));
            }
        }
        // One unit interval per token: counts miss by under one.
        for (dev, name, p) in worst {
            assert!(dev < 2.0, "{name} {p:?}: count error {dev}");
        }
    }
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_sample_parity() {
    device::parity::<tessera_gpukit::rocm::Context>();
    device::spread::<tessera_gpukit::rocm::Context>();
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_sample_parity() {
    device::parity::<tessera_gpukit::cuda::Context>();
    device::spread::<tessera_gpukit::cuda::Context>();
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_lane_probe() {
    use tessera_gpukit::Error;
    use tessera_gpukit::rocm::lanes_checked;
    let failed = Error::Rocm("hiprtc: bad target".into());
    let text = lanes_checked(Err(failed)).unwrap_err().to_string();
    assert!(text.contains("warpSize read failed"), "{text}");
    assert!(text.contains("bad target"), "{text}");
    assert!(lanes_checked(Ok(0)).is_err());
    assert_eq!(lanes_checked(Ok(32)).unwrap(), 32);
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_gcn_arch_parse() {
    use std::ffi::c_char;
    use tessera_gpukit::rocm::parse_arch;

    let c_buf = |text: &str| {
        let mut buf = [0 as c_char; 256];
        for (dst, &b) in buf.iter_mut().zip(text.as_bytes()) {
            *dst = b as c_char;
        }
        buf
    };
    assert_eq!(
        parse_arch(&c_buf("gfx1151")),
        Some(("gfx1151".into(), "gfx1151".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx1201")),
        Some(("gfx1201".into(), "gfx1201".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx942:sramecc+:xnack-")),
        Some(("gfx942".into(), "gfx942:sramecc+:xnack-".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx90a:sramecc+:xnack+")),
        Some(("gfx90a".into(), "gfx90a:sramecc+:xnack+".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx11-generic")),
        Some(("gfx11-generic".into(), "gfx11-generic".into()))
    );
    let full = [b'a' as c_char; 4];
    assert_eq!(parse_arch(&full), Some(("aaaa".into(), "aaaa".into())));
    for bad in ["", "   ", ":xnack-", "gfx1151:", "../gfx1151", "1151"] {
        assert_eq!(parse_arch(&c_buf(bad)), None, "bad={bad:?}");
    }
    assert_eq!(parse_arch(&[0xffu8 as c_char, 0]), None);
}
