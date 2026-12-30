//! Rectangular FLUX.2 / FLUX.3 VAE transpose-equivariance and neighbour tests.

use tessera_interp::{Tensor, run};
use tessera_models_diffusion::vae::{
    Config, STRIP_ELEMS, TAPS, TOKEN, down_neighbours, encode_program, neighbours, program,
};
use tessera_testkit::{Noise, max_abs_diff, weights_with};

fn flip_patch(src: &[f32], dst: &mut [f32]) {
    for ch in 0..32 {
        for (py, px) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            dst[(ch * 2 + px) * 2 + py] = src[(ch * 2 + py) * 2 + px];
        }
    }
}

fn flip_weight(name: &str, t: &Tensor) -> Tensor {
    let (f, s) = (t.floats().unwrap(), &t.shape);
    if matches!(
        name,
        "bn.running_mean" | "bn.std" | "bn.neg_mean" | "bn.inv_std"
    ) {
        let mut out = vec![0.0; f.len()];
        flip_patch(f, &mut out);
        return Tensor::f32(s.clone(), out);
    }
    let skip = ["post_quant", "quant_conv", "shortcut", "to_"]
        .iter()
        .any(|k| name.contains(k));
    if s.len() != 2 || !name.ends_with(".weight") || skip {
        return t.clone();
    }
    let (cout, cin, mut out) = (s[0], s[1] / 9, vec![0.0; f.len()]);
    for o in 0..cout {
        for (r, c) in (0..3).flat_map(|r| (0..3).map(move |c| (r, c))) {
            let (a, b) = ((o * 9 + r * 3 + c) * cin, (o * 9 + c * 3 + r) * cin);
            out[b..b + cin].copy_from_slice(&f[a..a + cin]);
        }
    }
    Tensor::f32(s.clone(), out)
}

#[test]
fn rectangular_neighbours() {
    for [h, w] in [[0, 0], [1, 5], [5, 1], [2, 4], [4, 2], [3, 5], [5, 3]] {
        let mut want = Vec::with_capacity(h * w * 9);
        for (r, c) in (0..h as isize).flat_map(|r| (0..w as isize).map(move |c| (r, c))) {
            for (dr, dc) in (-1..=1).flat_map(|dr| (-1..=1).map(move |dc| (dr, dc))) {
                let (rr, cc) = (r + dr, c + dc);
                let ok = (0..h as isize).contains(&rr) && (0..w as isize).contains(&cc);
                want.push(if ok {
                    (rr * w as isize + cc) as u32
                } else {
                    (h * w) as u32
                });
            }
        }
        assert_eq!(neighbours([h, w]), want, "{h}x{w}");
    }
}

fn eval_vae(c: &Config, g: &tessera_trace::Graph, ws: &[Tensor], x: Tensor, enc: bool) -> Vec<f32> {
    let sides: Vec<[usize; 2]> = c
        .sides()
        .into_iter()
        .map(|s| s.map(|v| v as usize))
        .collect();
    let mut ins = vec![x];
    for &s in &sides {
        ins.push(Tensor::u32(vec![s[0] * s[1], TAPS as usize], neighbours(s)));
    }
    if enc {
        for &s in sides[1..].iter().rev() {
            let out = (s[0] / 2) * (s[1] / 2);
            ins.push(Tensor::u32(vec![out, TAPS as usize], down_neighbours(s)));
        }
    }
    run(g, ws, 0, &ins)
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec()
}

/// Rectangular decode and encode are transpose-equivariant to `[w, h]`.
#[test]
fn rectangular_transpose_equivariance() {
    let (h, w) = (2usize, 3usize);
    let mk = |g, strip_elems| Config {
        grid: g,
        widths: vec![32; 4],
        depth: 2,
        bn_eps: 1e-4,
        max_seqs: 1,
        strip_elems,
    };
    let (c1, c2) = (
        mk([h as u64, w as u64], STRIP_ELEMS),
        mk([w as u64, h as u64], 32 * TAPS * 32),
    );
    let [oh, ow] = c1.sides().last().unwrap().map(|v| v as usize);
    let flip_tok = |src: &[f32]| {
        let mut dst = vec![0.0; src.len()];
        for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
            flip_patch(
                &src[(y * w + x) * 128..][..128],
                &mut dst[(x * h + y) * 128..][..128],
            );
        }
        dst
    };
    let flip_px = |src: &[f32]| {
        let mut dst = vec![0.0; src.len()];
        for (r, c) in (0..oh).flat_map(|r| (0..ow).map(move |c| (r, c))) {
            dst[(c * oh + r) * 3..][..3].copy_from_slice(&src[(r * ow + c) * 3..][..3]);
        }
        dst
    };
    let pair = |enc: bool, rows: [usize; 2], ch: usize, x1: Vec<f32>, x2: Vec<f32>| {
        let (g1, g2) = if enc {
            (encode_program(&c1), encode_program(&c2))
        } else {
            (program(&c1), program(&c2))
        };
        let w1 = weights_with(&g1, &mut Noise(77), |_| (0.0, 0.05));
        let w2: Vec<_> = g1
            .weights
            .iter()
            .zip(&w1)
            .map(|(m, t)| flip_weight(&tessera_trace::PathSeg::dotted(&m.path), t))
            .collect();
        let y1 = eval_vae(&c1, &g1, &w1, Tensor::f32(vec![1, rows[0], ch], x1), enc);
        let y2 = eval_vae(&c2, &g2, &w2, Tensor::f32(vec![1, rows[1], ch], x2), enc);
        (y1, y2)
    };
    let mut rng = Noise(99);
    let x1: Vec<f32> = (0..h * w * TOKEN as usize)
        .map(|_| rng.draw() * 0.5)
        .collect();
    let (yd1, yd2) = pair(
        false,
        [h * w, w * h],
        TOKEN as usize,
        x1.clone(),
        flip_tok(&x1),
    );
    assert!(max_abs_diff(&yd2, &flip_px(&yd1)) < 2e-5);
    let r1: Vec<f32> = (0..oh * ow * 3).map(|_| rng.draw() * 0.5).collect();
    let (ye1, ye2) = pair(true, [oh * ow, ow * oh], 3, r1.clone(), flip_px(&r1));
    assert!(max_abs_diff(&ye2, &flip_tok(&ye1)) < 2e-5);
}
