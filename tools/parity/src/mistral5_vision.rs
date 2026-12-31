//! Reference forward and runner parity for Mistral 5 Pixtral vision.

use crate::ds41_vision::{ref_mm, ref_rms};
use std::collections::HashMap;
use tessera_engine::mistral5::vision::{MERGED, VisionConfig, vision_program};
use tessera_graph::{PathSeg, verify};
use tessera_interp::{Tensor, run};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
use tessera_trace::Linear;

fn apply_rope_adj(x: &mut [f32], cos: &[f32], sin: &[f32], p: usize, heads: usize, hd: usize) {
    let half = hd / 2;
    for t in 0..p {
        for hi in 0..heads {
            let b = (t * heads + hi) * hd;
            for k in 0..half {
                let (x0, x1) = (x[b + 2 * k], x[b + 2 * k + 1]);
                let (c, s) = (cos[t * half + k], sin[t * half + k]);
                x[b + 2 * k] = x0 * c - x1 * s;
                x[b + 2 * k + 1] = x1 * c + x0 * s;
            }
        }
    }
}

fn pixtral_rope(coords: &[(usize, usize)], hd: usize, theta: f32) -> [Vec<f32>; 2] {
    let (half, qtr) = (hd / 2, hd / 4);
    let inv: Vec<f64> = (0..half)
        .map(|k| 1.0 / (theta as f64).powf((2 * k) as f64 / hd as f64))
        .collect();
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for &(r, q) in coords {
        for j in 0..qtr {
            let (s, c) = (r as f64 * inv[2 * j]).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
        for j in 0..qtr {
            let (s, c) = (q as f64 * inv[2 * j + 1]).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    [cos, sin]
}

fn ref_forward(
    c: &VisionConfig,
    wm: &HashMap<String, Vec<f32>>,
    patches: &[f32],
    [cos, sin]: [&[f32]; 2],
    bounds: &[[u32; 2]],
    merged: usize,
) -> Vec<f32> {
    let (area, h, f) = (
        (c.merge_size * c.merge_size) as usize,
        c.hidden as usize,
        c.intermediate as usize,
    );
    let (p, heads, hd, oh) = (
        merged * area,
        c.heads as usize,
        c.head_dim() as usize,
        c.out_hidden as usize,
    );
    let g = |k: &str| wm[k].as_slice();
    let mut x = ref_rms(
        &ref_mm(patches, c.patch_dim() as usize, g("patch_conv"), None),
        h,
        g("ln_pre"),
        c.eps,
    );
    let scale = (hd as f32).powf(-0.5);
    for l in 0..c.depth as usize {
        let lp = format!("layers.{l}");
        let hn = ref_rms(&x, h, g(&format!("{lp}.attn_norm")), c.eps);
        let mut q = ref_mm(&hn, h, g(&format!("{lp}.wq")), None);
        let mut k = ref_mm(&hn, h, g(&format!("{lp}.wk")), None);
        let v = ref_mm(&hn, h, g(&format!("{lp}.wv")), None);
        apply_rope_adj(&mut q, cos, sin, p, heads, hd);
        apply_rope_adj(&mut k, cos, sin, p, heads, hd);
        let mut ao = vec![0.0f32; p * h];
        for (qi, &[b0, b1]) in bounds.iter().enumerate() {
            for hi in 0..heads {
                let qr = &q[(qi * heads + hi) * hd..][..hd];
                let mut scores: Vec<f32> = (b0..b1)
                    .map(|ki| {
                        let kr = &k[(ki as usize * heads + hi) * hd..][..hd];
                        qr.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let den: f32 = scores
                    .iter_mut()
                    .map(|s| {
                        *s = (*s - mx).exp();
                        *s
                    })
                    .sum();
                let dst = &mut ao[(qi * heads + hi) * hd..][..hd];
                for (i, &w) in scores.iter().enumerate() {
                    let vr = &v[((b0 as usize + i) * heads + hi) * hd..][..hd];
                    for (d, &vv) in dst.iter_mut().zip(vr) {
                        *d += (w / den) * vv;
                    }
                }
            }
        }
        let proj = ref_mm(&ao, h, g(&format!("{lp}.wo")), None);
        x.iter_mut().zip(proj).for_each(|(a, b)| *a += b);
        let fi = ref_rms(&x, h, g(&format!("{lp}.ffn_norm")), c.eps);
        let w1 = ref_mm(&fi, h, g(&format!("{lp}.w1")), None);
        let w3 = ref_mm(&fi, h, g(&format!("{lp}.w3")), None);
        let inn: Vec<f32> = w1
            .into_iter()
            .zip(w3)
            .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
            .collect();
        let mlp = ref_mm(&inn, f, g(&format!("{lp}.w2")), None);
        x.iter_mut().zip(mlp).for_each(|(a, b)| *a += b);
    }
    if c.pre_projector_norm {
        x = ref_rms(&x, h, g("pre_projector_norm"), c.eps);
    }
    let mut unf = vec![0.0f32; merged * area * h];
    for m in 0..merged {
        for ch in 0..h {
            for s in 0..area {
                unf[m * h * area + ch * area + s] = x[(m * area + s) * h + ch];
            }
        }
    }
    let merged_out = ref_mm(&unf, h * area, g("patch_merger"), None);
    let in_b = c.adapter_bias.then(|| g("adapter_in_bias"));
    let mut hid = ref_mm(&merged_out, h, g("adapter_in"), in_b);
    let gk = (2.0f32 / std::f32::consts::PI).sqrt();
    for v in &mut hid {
        *v = if c.gelu_tanh {
            0.5 * *v * (1.0 + (gk * (*v + 0.044_715 * *v * *v * *v)).tanh())
        } else {
            0.5 * *v * (1.0 + tessera_graph::erf(*v * std::f32::consts::FRAC_1_SQRT_2))
        };
    }
    let out_b = c.adapter_bias.then(|| g("adapter_out_bias"));
    ref_mm(&hid, oh, g("adapter_out"), out_b)
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    let base: f32 = want.iter().map(|b| b * b).sum();
    err.sqrt() / base.sqrt().max(1e-12)
}

/// Verifies Pixtral vision math against scalar reference and lowered runners.
pub fn check() {
    let grids = [(1usize, 2usize), (2, 1)];
    let (mut coords, mut bounds, mut off) = (Vec::new(), Vec::new(), 0u32);
    for (mh, mw) in grids {
        let np = (mh * mw * 4) as u32;
        for bh in 0..mh {
            for bw in 0..mw {
                for dr in 0..2 {
                    for dc in 0..2 {
                        coords.push((bh * 2 + dr, bw * 2 + dc));
                        bounds.push([off, off + np]);
                    }
                }
            }
        }
        off += np;
    }
    let mut alt = VisionConfig::small();
    (alt.pre_projector_norm, alt.adapter_bias, alt.gelu_tanh) = (false, true, false);
    for cfg in [VisionConfig::small(), alt] {
        let g = vision_program::<Linear>(&cfg);
        verify(&g).unwrap();
        let ws = weights(&g, &mut Noise(42));
        let wm: HashMap<_, _> = g
            .weights
            .iter()
            .zip(&ws)
            .map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap().to_vec()))
            .collect();
        let (pd, half) = (cfg.patch_dim() as usize, (cfg.head_dim() / 2) as usize);
        let [cos, sin] = pixtral_rope(&coords, cfg.head_dim() as usize, cfg.rope_theta);
        let patches: Vec<f32> = (0..16 * pd)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let bf: Vec<u32> = bounds.iter().flat_map(|b| *b).collect();
        let mk = |p: Vec<f32>| {
            [
                Tensor::f32(vec![4, 4, pd], p),
                Tensor::f32(vec![4, 4, half], cos.clone()),
                Tensor::f32(vec![4, 4, half], sin.clone()),
                Tensor::u32(vec![4, 4, 2], bf.clone()),
            ]
        };
        let ins = mk(patches.clone());
        let interp = run(&g, &ws, 0, &ins).unwrap()[0].floats().unwrap().to_vec();
        let want = ref_forward(&cfg, &wm, &patches, [&cos, &sin], &bounds, 4);
        assert!(rel_l2(&interp, &want) < 1e-4 && cosine_f32(&interp, &want) > 0.99999);

        // Mutating image 1 must not alter image 0 outputs.
        let mut p2 = patches;
        p2[8 * pd..].iter_mut().for_each(|v| *v = -*v + 0.35);
        let iso = run(&g, &ws, 0, &mk(p2)).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let cut = 2 * cfg.out_hidden as usize;
        assert_eq!(max_abs_diff(&interp[..cut], &iso[..cut]), 0.0);
        assert!(max_abs_diff(&interp[cut..], &iso[cut..]) > 1e-3);

        // Lowered runner matches interpreter on every available backend.
        for settings in &runs() {
            let dev = Device::guess(settings).pinned(Pins::all(F32_FORM));
            let plan = lower(&g, 0, &[(MERGED, 4)], &dev).unwrap();
            let mut runner = open(plan, settings).unwrap();
            for (at, w) in ws.iter().enumerate() {
                runner.load(at as u32, w.view()).unwrap();
            }
            let feeds: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = runner.run(&feeds).unwrap().remove(0);
            let got = got.floats().unwrap();
            assert!(rel_l2(got, &interp) < 1e-4 && cosine_f32(got, &interp) > 0.99999);
        }
    }
}
