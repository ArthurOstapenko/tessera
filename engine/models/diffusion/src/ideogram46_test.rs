use crate::ideogram46::*;
use std::collections::HashMap;
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Knobs, Pick, Recipe, Settings, View, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_rules as _;
use tessera_testkit::{Noise, weights_with};
use tessera_trace::{Graph, PathSeg, Size};

#[test]
fn builds_cond_step() {
    let cfg = Config::small();
    let cond = cond_program(&cfg, 16, 8);
    assert_eq!(cond.entries.len(), 1);
    assert_eq!(cond.entries[0].outputs.len(), 3);
    let adaln = adaln_program(&cfg, 16);
    assert_eq!(adaln.entries.len(), 1);
    assert_eq!(adaln.entries[0].outputs.len(), (cfg.layers + 1) as usize);
    let step = step_program(&cfg);
    assert_eq!(step.entries.len(), 1);
    assert_eq!(step.entries[0].outputs.len(), 1);
}

#[test]
fn sinusoidal_matches_reference_bounds() {
    let s0 = sinusoidal(0.0, 8);
    assert_eq!(&s0[..4], &[0.0; 4]);
    assert_eq!(&s0[4..], &[1.0; 4]);
    let s1 = sinusoidal(1.0, 8);
    assert!((s1[0] - 1e4_f32.sin()).abs() < 1e-5);
    assert!((s1[3] - 1.0_f32.sin()).abs() < 1e-5);
    assert!((s1[7] - 1.0_f32.cos()).abs() < 1e-5);
}

fn read(json: &str) -> Result<Config, String> {
    let offer = Offered::parse("config.json", json)?;
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let config = Config::read(&mut keys, 1, 1);
    keys.finish().map_err(|e| e.to_string())?;
    Ok(config)
}

#[test]
fn config_needs_keys() {
    let full = r#"{"num_attention_heads":18,"attention_head_dim":256,"num_layers":34,
        "intermediate_size":12288,"adaln_dim":512,"in_channels":128,"ref_in_channels":512,
        "llm_features_dim":53248,"mrope_section":[24,20,20],"rope_theta":5000000,"norm_eps":1e-5}"#;
    assert_eq!(read(full).unwrap().mrope_section, [88, 20, 20]);
    let err = read(&full.replace(r#","rope_theta":5000000"#, "")).unwrap_err();
    assert!(err.contains("rope_theta"), "{err}");
    let err = read(&full.replace("[24,20,20]", "[24,100,40]")).unwrap_err();
    assert!(err.contains("mrope_section"), "{err}");
}

/// Text, reference, pad and image rows of the test step.
const TEXT: usize = 3;
const REFS: usize = 6;
const PAD: usize = 7;
const IMG: usize = 12;
/// A 512-term f32 dot product errs below 512 * 2^-24.
const TOL: f64 = 256.0 * f32::EPSILON as f64;

/// Test weights by path: the stored last dimension and values.
type Params = HashMap<String, (usize, Vec<f64>)>;

fn wide(t: &Tensor) -> Vec<f64> {
    t.floats().unwrap().iter().map(|&v| f64::from(v)).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `x` times the stored `[n, k]` matrix `name`.
fn linear(p: &Params, x: &[f64], name: &str) -> Vec<f64> {
    let (k, w) = &p[name];
    let mut out = Vec::new();
    for row in x.chunks(*k) {
        out.extend(w.chunks(*k).map(|col| dot(row, col)));
    }
    out
}

/// Each value with `f` of its channel in `by`.
fn channels(x: &[f64], by: &[f64], f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let at = x.iter().enumerate();
    at.map(|(i, &v)| f(v, by[i % by.len()])).collect()
}

/// Row RMS norm over `width`.
fn rms(x: &[f64], width: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let ms = dot(row, row) / width as f64;
        out.extend(row.iter().map(|v| v / (ms + eps).sqrt()));
    }
    out
}

fn silu(x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| v / (1.0 + (-v).exp())).collect()
}

/// Interleaved MRoPE on the halves of each head.
fn mrope(x: &mut [f64], pos: &[[u32; 3]], c: &Config, bf16: bool) {
    let (d, half) = (c.head_dim as usize, c.head_dim as usize / 2);
    let [_, h_end, w_end] = c.mrope_section.map(|s| 3 * s as usize);
    for (row, p) in x.chunks_mut(c.hidden as usize).zip(pos) {
        for head in row.chunks_mut(d) {
            for i in 0..half {
                let axis = match i % 3 {
                    1 if i < h_end => 1,
                    2 if i < w_end => 2,
                    _ => 0,
                };
                let inv = f64::from(c.rope_theta).powf(-2.0 * i as f64 / d as f64);
                let (s, co) = (f64::from(p[axis]) * inv).sin_cos();
                let round = |v: f64| f64::from(BF16_FORM.roundtrip(&[v as f32])[0]);
                let [s, co] = [s, co].map(|v| if bf16 { round(v) } else { v });
                let (a, b) = (head[i], head[i + half]);
                head[i] = a * co - b * s;
                head[i + half] = b * co + a * s;
            }
        }
    }
}

/// Softmax attention of every row over all rows.
fn attend(q: &[f64], k: &[f64], v: &[f64], c: &Config) -> Vec<f64> {
    let (d, heads) = (c.head_dim as usize, c.heads as usize);
    let at = |r: usize, h: usize| (r * heads + h) * d;
    let mut out = vec![0.0; q.len()];
    for (h, i) in (0..heads).flat_map(|h| (0..q.len() / (heads * d)).map(move |i| (h, i))) {
        let qi = &q[at(i, h)..][..d];
        let s: Vec<f64> = k[h * d..]
            .chunks(heads * d)
            .map(|kj| dot(qi, &kj[..d]))
            .collect();
        let top = s.iter().copied().fold(f64::MIN, f64::max);
        let e: Vec<f64> = s
            .iter()
            .map(|s| ((s - top) / (d as f64).sqrt()).exp())
            .collect();
        let sum: f64 = e.iter().sum();
        for (j, w) in e.iter().enumerate() {
            for ch in 0..d {
                out[at(i, h) + ch] += w / sum * v[at(j, h) + ch];
            }
        }
    }
    out
}

/// Rows, image indicator and modulations before the layers.
fn embed(c: &Config, p: &Params, [llm, refs, img, t]: [Vec<f64>; 4]) -> [Vec<f64>; 3] {
    let (v, add) = (|n: &str| &p[n].1[..], |a: f64, b: f64| a + b);
    let affine = |x: &[f64], n: &str| channels(&linear(p, x, n), v(&format!("{n}_bias")), add);
    let row = |n: &str, i: usize| &v(n)[i * c.hidden as usize..][..c.hidden as usize];
    // Image indicator row `a` plus reference row `b`.
    let ind = |a, b| channels(row("img_indicator", a), row("ref_indicator", b), add);
    let width = c.llm_features_dim as usize;
    let normed = channels(&rms(&llm, width, 1e-6), v("llm_cond_norm"), |a, g| a * g);
    let text = channels(&affine(&normed, "llm_cond_proj"), &ind(0, 0), add);
    let refs = channels(&affine(&refs, "ref_latent_proj"), &ind(0, 1), add);
    let img = channels(&affine(&img, "input_proj"), &ind(1, 0), add);
    let t = affine(&silu(&affine(&t, "t_in")), "t_out");
    let adaln = silu(&affine(&t, "adaln_proj"));
    let mut mods = Vec::new();
    for l in 0..c.layers {
        mods.extend(affine(&adaln, &format!("layers.{l}.adaln_mod")));
    }
    mods.extend(affine(&silu(&adaln), "final_adaln"));
    [[text, refs, img].concat(), ind(1, 0), mods]
}

/// The image rows' velocity from the reference forward.
fn velocity(
    c: &Config,
    p: &Params,
    rows: &[f64],
    mods: &[f64],
    pos: &[[u32; 3]],
    bf16: bool,
) -> Vec<f64> {
    let (h, d) = (c.hidden as usize, c.head_dim as usize);
    let scale = |v: f64, s: f64| v * (1.0 + s);
    let gate = |v: f64, g: f64| v * g.tanh();
    let mut x = rows.to_vec();
    for l in 0..c.layers as usize {
        let w = |n: &str| format!("layers.{l}.{n}");
        let gain = |x: &[f64], n: &str| channels(x, &p[&w(n)].1, |a, g| a * g);
        let norm = |x: &[f64], n: &str| gain(&rms(x, h, f64::from(c.norm_eps)), n);
        let m = |i: usize| &mods[(4 * l + i) * h..(4 * l + i + 1) * h];
        let qkv = linear(
            p,
            &channels(&norm(&x, "attn_norm1"), m(0), scale),
            &w("qkv"),
        );
        let part = |i: usize| -> Vec<f64> {
            qkv.chunks(3 * h)
                .flat_map(|r| &r[i * h..][..h])
                .copied()
                .collect()
        };
        let mut q = gain(&rms(&part(0), d, 1e-5), "q_norm");
        let mut k = gain(&rms(&part(1), d, 1e-5), "k_norm");
        mrope(&mut q, pos, c, bf16);
        mrope(&mut k, pos, c, bf16);
        let o = linear(p, &attend(&q, &k, &part(2), c), &w("o"));
        let a = channels(&norm(&o, "attn_norm2"), m(1), gate);
        x.iter_mut().zip(a).for_each(|(v, a)| *v += a);
        let n2 = channels(&norm(&x, "ffn_norm1"), m(2), scale);
        let (g, u) = (linear(p, &n2, &w("w1")), linear(p, &n2, &w("w3")));
        let gu: Vec<f64> = silu(&g).iter().zip(&u).map(|(g, u)| g * u).collect();
        let f = channels(&norm(&linear(p, &gu, &w("w2")), "ffn_norm2"), m(3), gate);
        x.iter_mut().zip(f).for_each(|(v, f)| *v += f);
    }
    let mut centered = Vec::new();
    for r in x[(TEXT + REFS) * h..].chunks(h) {
        centered.extend(r.iter().map(|v| v - r.iter().sum::<f64>() / h as f64));
    }
    let f_scale = &mods[4 * c.layers as usize * h..];
    let out = linear(
        p,
        &channels(&rms(&centered, h, 1e-6), f_scale, scale),
        "final_linear",
    );
    channels(&out, &p["final_linear_bias"].1, |a, b| a + b)
}

/// Random weights for `g`, also kept by path in `p`.
fn random(g: &Graph, seed: u64, p: &mut Params) -> Vec<Tensor> {
    let ws = weights_with(g, &mut Noise(seed), |w| match PathSeg::dotted(&w.path) {
        n if n.contains("norm") => (1.0, 0.25),
        _ if w.ty.shape.0.len() == 2 => (0.0, 0.05),
        _ => (0.0, 0.25),
    });
    for (w, t) in g.weights.iter().zip(&ws) {
        let k = *t.shape.last().unwrap();
        p.insert(PathSeg::dotted(&w.path), (k, wide(t)));
    }
    ws
}

/// Runs `g` on the host CPU backend at its bounds.
fn on_host(g: &Graph, weights: &[Tensor], inputs: &[Tensor], shape: Knobs) -> Vec<Vec<f64>> {
    let mut sizes = Vec::new();
    for d in &g.dims {
        if let Size::Bounded(n) = d.size {
            sizes.push((d.name, n));
        }
    }
    let settings = Settings {
        backend: Pick::Cpu,
        ..tessera_run::testing::host()
    };
    let recipe = Recipe {
        shape,
        ..Recipe::default()
    };
    let device = Device::guess(&settings).with(&recipe);
    let mut runner = tessera_run::open(lower(g, 0, &sizes, &device).unwrap(), &settings).unwrap();
    for (at, w) in weights.iter().enumerate() {
        runner.load(at as u32, w.view()).unwrap();
    }
    let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap().iter().map(wide).collect()
}

/// `got` is finite and within `TOL` of `want`.
fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    assert!(got.iter().all(|v| v.is_finite()), "{what}");
    let top = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let off = got.iter().zip(want).map(|(a, b)| (a - b).abs() / top);
    let off = off.fold(0.0, f64::max);
    assert!(off < TOL, "{what}: {off:e} of {top:e}");
}

#[test]
fn graphs_match_f64() {
    let c = Config {
        hidden: 512,
        head_dim: 256,
        mrope_section: [88, 20, 20],
        max_cond: (PAD + TEXT + REFS) as u64,
        max_img: IMG as u64,
        ..Config::small()
    };
    let h = c.hidden as usize;
    let mut p = Params::new();
    let cond = cond_program(&c, TEXT as u64, REFS as u64);
    let graphs = [cond, adaln_program(&c, 1), step_program(&c)];
    let [cw, aw, sw] = [0, 1, 2].map(|i| random(&graphs[i], i as u64 + 1, &mut p));
    let widths = [c.llm_features_dim, c.ref_in_channels, c.in_channels];
    let mut noise = Noise(4);
    let [llm, refs, img] =
        [0, 1, 2].map(|i| noise.tensor(vec![[TEXT, REFS, IMG][i], widths[i] as usize]));
    let t_sin = Tensor::f32(vec![1, h], sinusoidal(0.7, h));
    let [rows, ind, mods] = embed(&c, &p, [&llm, &refs, &img, &t_sin].map(wide));
    let ids = Tensor::u32(vec![2], vec![0, 1]);
    let got = on_host(&graphs[0], &cw, &[llm, refs, ids], Knobs::default());
    let n = (TEXT + REFS) * h;
    close(&got[..2].concat(), &rows[..n], "conditioning");
    close(&got[2], &ind, "indicator");
    let mut mod_all = on_host(&graphs[1], &aw, &[t_sin], Knobs::default()).concat();
    close(&mod_all, &mods, "modulation");
    // Gates are tanh of the second and fourth quarters.
    for q in (1..4 * c.layers as usize).step_by(2) {
        mod_all[q * h..(q + 1) * h]
            .iter_mut()
            .for_each(|g| *g = g.tanh());
    }
    // Axes far apart expose any MRoPE section error.
    let mut pos = vec![[0u32; 3]; PAD];
    pos.extend((0..TEXT as u32).map(|i| [i; 3]));
    for (s, gh, gw, step) in [(10, 2, 2, 5), (30, 1, 2, 5), (64, 3, 4, 40)] {
        for i in 0..gh * gw {
            pos.push([s, s + step * (i / gw), s + 2 * step * (i % gw)]);
        }
    }
    let total = pos.len() as u32;
    // Pad rows see only pad rows. The reference has none.
    let mut bounds = [0, PAD as u32].repeat(PAD);
    bounds.extend([PAD as u32, total].repeat(total as usize - PAD));
    let flat = |v: &[f64]| v.iter().map(|&v| v as f32).collect::<Vec<_>>();
    let cond_h = [vec![0.0; PAD * h], got[0].clone(), got[1].clone()].concat();
    let inputs = [
        Tensor::f32(vec![PAD + TEXT + REFS, h], flat(&cond_h)),
        img,
        Tensor::f32(vec![h], flat(&got[2])),
        Tensor::f32(vec![mod_all.len()], flat(&mod_all)),
        Tensor::u32(vec![pos.len(), 3], pos.concat()),
        Tensor::u32(vec![pos.len(), 2], bounds),
    ];
    // `rope:bf16` rounds cosines and sines as the reference does.
    for bf16 in [0, 1] {
        let mut knobs = Knobs::default();
        knobs.set("rope:bf16", bf16).unwrap();
        let got = on_host(&graphs[2], &sw, &inputs, knobs);
        let want = velocity(&c, &p, &rows, &mods, &pos[PAD..], bf16 == 1);
        close(&got[0], &want, "velocity");
    }
}
