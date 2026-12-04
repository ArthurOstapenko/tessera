//! Inkling-2 vision tower parity and lowering checks.

use serde_json::json;
use std::collections::HashMap;
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, View, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::inkling2_vision::{MERGED, TOKENS, VisionConfig, vision_program};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
use tessera_trace::{DimName, Graph, Linear, PathSeg};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn lin_bias(w: &[f32], b: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let n = w.len() / x.len();
    (0..n)
        .map(|r| dot(&w[r * x.len()..(r + 1) * x.len()], x) + b.map_or(0.0, |v| v[r]))
        .collect()
}

fn layernorm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / x.len() as f32;
    let inv = (var + eps).sqrt().recip();
    x.iter()
        .zip(w)
        .zip(b)
        .map(|((&v, &gw), &gb)| (v - mean) * inv * gw + gb)
        .collect()
}

fn gelu(x: f32) -> f32 {
    let s = (x * std::f32::consts::FRAC_1_SQRT_2) as f64;
    let e = tessera_interp_erf(s);
    (0.5 * f64::from(x) * (1.0 + e)) as f32
}

fn tessera_interp_erf(x: f64) -> f64 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - p * (-a * a).exp();
    if x >= 0.0 { y } else { -y }
}

fn axial_rope_adj(head: &mut [f32], w_pos: u32, h_pos: u32, theta: f32) {
    let pairs = head.len() / 2;
    let half = pairs / 2;
    for p in 0..pairs {
        let (pos, sp, denom) = if p < half {
            (w_pos as f32, p, 2 * half)
        } else {
            (h_pos as f32, p - half, 2 * half)
        };
        let angle = pos * theta.powf(-((2 * sp) as f32) / denom as f32);
        let (c, s) = (angle.cos(), angle.sin());
        let (x0, x1) = (head[2 * p], head[2 * p + 1]);
        head[2 * p] = x0 * c - x1 * s;
        head[2 * p + 1] = x0 * s + x1 * c;
    }
}

fn ref_vision(c: &VisionConfig, g: &Graph, ws: &[Tensor], inputs: &[Tensor]) -> Vec<f32> {
    let mut wmap: HashMap<String, Vec<f32>> = HashMap::new();
    for (w, t) in g.weights.iter().zip(ws) {
        let name: Vec<String> = w
            .path
            .iter()
            .map(|p| match p {
                PathSeg::Field(f) => f.to_string(),
                PathSeg::Index(i) => i.to_string(),
            })
            .collect();
        wmap.insert(name.join("."), t.floats().unwrap().to_vec());
    }
    let wt = |k: &str| {
        wmap.get(k)
            .unwrap_or_else(|| panic!("missing {k}"))
            .as_slice()
    };
    let patches = inputs[0].floats().unwrap();
    let pos_ids = inputs[1].indices().unwrap();
    let pos_w = inputs[2].floats().unwrap();
    let is_cls = inputs[3].floats().unwrap();
    let rot = inputs[4].indices().unwrap();
    let bounds = inputs[5].indices().unwrap();
    let patch_idx = inputs[6].indices().unwrap();
    let h = c.hidden as usize;
    let nh = c.heads as usize;
    let hd = c.head_dim() as usize;
    let pdim = c.patch_dim() as usize;
    let s = patches.len() / pdim;

    let cls_base: Vec<f32> = wt("class_embed")
        .iter()
        .zip(wt("cls_pos"))
        .map(|(a, b)| a + b)
        .collect();
    let mut x: Vec<Vec<f32>> = (0..s)
        .map(|i| {
            let pe = wt("pos_embed");
            let mut row = lin_bias(wt("patch_proj"), None, &patches[i * pdim..(i + 1) * pdim]);
            for k in 0..4 {
                let id = pos_ids[i * 4 + k];
                let pw = pos_w[i * 4 + k];
                for d in 0..h {
                    row[d] += pw * pe[id * h + d];
                }
            }
            if is_cls[i] != 0.0 {
                for d in 0..h {
                    row[d] += is_cls[i] * cls_base[d];
                }
            }
            layernorm(&row, wt("ln_pre"), wt("ln_pre_bias"), c.eps)
        })
        .collect();

    let scale = (hd as f32).sqrt().recip();
    for l in 0..c.depth as usize {
        let pfx = |n: &str| wt(&format!("layers.{l}.{n}"));
        let h_ln1: Vec<Vec<f32>> = x
            .iter()
            .map(|r| layernorm(r, pfx("ln1"), pfx("ln1_bias"), c.eps))
            .collect();
        let mut qs = Vec::with_capacity(s);
        let mut ks = Vec::with_capacity(s);
        let mut vs = Vec::with_capacity(s);
        for i in 0..s {
            let mut q = lin_bias(pfx("q"), Some(pfx("q_bias")), &h_ln1[i]);
            let mut k = lin_bias(pfx("k"), Some(pfx("k_bias")), &h_ln1[i]);
            let v = lin_bias(pfx("v"), Some(pfx("v_bias")), &h_ln1[i]);
            for head in 0..nh {
                axial_rope_adj(
                    &mut q[head * hd..(head + 1) * hd],
                    rot[i * 3] as u32,
                    rot[i * 3 + 1] as u32,
                    c.rope_theta,
                );
                axial_rope_adj(
                    &mut k[head * hd..(head + 1) * hd],
                    rot[i * 3] as u32,
                    rot[i * 3 + 1] as u32,
                    c.rope_theta,
                );
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let mut attn_rows = vec![vec![0.0f32; h]; s];
        for i in 0..s {
            let (b0, b1) = (bounds[i * 2], bounds[i * 2 + 1]);
            let mut o = vec![0.0f32; h];
            for head in 0..nh {
                let scores: Vec<f32> = (b0..b1)
                    .map(|j| {
                        dot(
                            &qs[i][head * hd..(head + 1) * hd],
                            &ks[j][head * hd..(head + 1) * hd],
                        ) * scale
                    })
                    .collect();
                let top = scores.iter().copied().fold(f32::MIN, f32::max);
                let exps: Vec<f32> = scores.iter().map(|v| (v - top).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (off, j) in (b0..b1).enumerate() {
                    let w = exps[off] / sum;
                    for d in 0..hd {
                        o[head * hd + d] += w * vs[j][head * hd + d];
                    }
                }
            }
            let proj = lin_bias(pfx("o"), Some(pfx("o_bias")), &o);
            for d in 0..h {
                attn_rows[i][d] = x[i][d] + proj[d] * pfx("ls1")[d];
            }
        }
        for i in 0..s {
            let h_ln2 = layernorm(&attn_rows[i], pfx("ln2"), pfx("ln2_bias"), c.eps);
            let fc1: Vec<f32> = lin_bias(pfx("fc1"), Some(pfx("fc1_bias")), &h_ln2)
                .into_iter()
                .map(gelu)
                .collect();
            let fc2 = lin_bias(pfx("fc2"), Some(pfx("fc2_bias")), &fc1);
            for d in 0..h {
                x[i][d] = attn_rows[i][d] + fc2[d] * pfx("ls2")[d];
            }
        }
    }

    let area = c.merge_area() as usize;
    let nm = patch_idx.len() / area;
    let mut out = Vec::with_capacity(nm * c.out_hidden as usize);
    for m in 0..nm {
        let mut cat = Vec::with_capacity(area * h);
        for sub in 0..area {
            cat.extend_from_slice(&x[patch_idx[m * area + sub]]);
        }
        let mid: Vec<f32> = lin_bias(wt("proj_in"), None, &cat)
            .into_iter()
            .map(gelu)
            .collect();
        out.extend_from_slice(&lin_bias(wt("proj_out"), None, &mid));
    }
    out
}

#[test]
fn inkling2_vision_runs() {
    let json_cfg = json!({
        "text_config": {"hidden_size": 96},
        "vision_config": {
            "hidden_size": 64,
            "mlp_ratio": 2.0,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "native_patch_size": 4,
            "adapter_merge_size": 2,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 128,
            "projector_bias": false,
            "layer_norm_eps": 1e-5
        }
    });
    let offers = [Offered::value("cfg", json_cfg)];
    let mut k = Keys::new(&offers);
    let cfg = VisionConfig::read(&mut k, 16).unwrap();
    k.finish().unwrap();
    assert_eq!(cfg, VisionConfig::small());

    let g = vision_program::<Linear>(&cfg);
    let mut rng = Noise(42);
    let ws = weights(&g, &mut rng);

    // Pack two images with 1x2 and 1x1 merged blocks.
    let (m_tot, s_tot, pdim) = (3usize, 14usize, cfg.patch_dim() as usize);
    let mut patches = vec![0.0f32; s_tot * pdim];
    let mut pos_ids = vec![0u32; s_tot * 4];
    let mut pos_w = vec![0.0f32; s_tot * 4];
    let mut is_cls = vec![0.0f32; s_tot];
    let mut rot = vec![0u32; s_tot * 3];
    let mut bounds = vec![0u32; s_tot * 2];
    let mut patch_idx = Vec::with_capacity(m_tot * 4);
    let segs = [(0usize, 8usize, 2usize), (9usize, 4usize, 1usize)];
    for (base, np, mw) in segs {
        let end = (base + 1 + np) as u32;
        is_cls[base] = 1.0;
        for row in base..base + 1 + np {
            bounds[row * 2] = base as u32;
            bounds[row * 2 + 1] = end;
        }
        for p in 0..np {
            let row = base + 1 + p;
            patch_idx.push(row as u32);
            for f in 0..pdim {
                patches[row * pdim + f] = rng.draw() * 0.5;
            }
            for t in 0..4 {
                pos_ids[row * 4 + t] = ((p + t) % 16) as u32;
                pos_w[row * 4 + t] = 0.25;
            }
            let r = (p / (2 * mw)) as u32;
            let c = (p % (2 * mw)) as u32;
            rot[row * 3] = c + 1;
            rot[row * 3 + 1] = r + 1;
        }
    }
    let inputs = vec![
        Tensor::f32(vec![s_tot, pdim], patches),
        Tensor::u32(vec![s_tot, 4], pos_ids),
        Tensor::f32(vec![s_tot, 4], pos_w),
        Tensor::f32(vec![s_tot, 1], is_cls),
        Tensor::u32(vec![s_tot, 3], rot),
        Tensor::u32(vec![s_tot, 2], bounds),
        Tensor::u32(vec![m_tot, 4], patch_idx),
    ];

    let want = ref_vision(&cfg, &g, &ws, &inputs);
    let interp = run(&g, &ws, 0, &inputs).unwrap();
    let got_interp = interp[0].floats().unwrap();
    assert_eq!(interp[0].shape, vec![m_tot, cfg.out_hidden as usize]);
    let ref_cos = cosine_f32(got_interp, &want);
    let ref_diff = max_abs_diff(got_interp, &want);
    assert!(
        ref_cos > 0.99999 && ref_diff < 5e-3,
        "cos={ref_cos} diff={ref_diff}"
    );

    let sizes: Vec<(DimName, u64)> = vec![(MERGED, m_tot as u64), (TOKENS, s_tot as u64)];
    let views: Vec<View<'_>> = inputs.iter().map(Tensor::view).collect();
    for settings in runs() {
        let plan = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        let out = runner.run(&views).unwrap();
        let got_f = out[0].floats().unwrap();
        let cos = cosine_f32(got_f, got_interp);
        let gpu_diff = max_abs_diff(got_f, got_interp);
        assert!(
            cos > 0.99999 && gpu_diff < 2e-3,
            "cos={cos} diff={gpu_diff}"
        );
    }
}
