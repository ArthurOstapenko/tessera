//! Nemotron-3.5-Transcribe audio, Sortformer diarizer, projector, and CTC tests.

use std::collections::HashMap;
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Settings, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::nemotron_transcribe::{
    AsrConfig, AudioConfig, CtcConfig, DiarConfig, FRAMES, ProjConfig, asr_program, ctc_program,
    diar_program, proj_program, speaker_table, subpixel_inputs,
};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::{Graph, Linear, PathSeg};

type WMap = HashMap<String, Vec<f32>>;

fn wmap(g: &Graph, ws: &[Tensor]) -> WMap {
    let mut out = HashMap::new();
    for (w, t) in g.weights.iter().zip(ws) {
        out.insert(PathSeg::dotted(&w.path), t.floats().unwrap().to_vec());
    }
    out
}

fn matvec(w: &[f32], b: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let cols = x.len();
    let mut out = Vec::with_capacity(w.len() / cols);
    for r in 0..w.len() / cols {
        let mut s = b.map_or(0.0, |v| v[r]);
        for c in 0..cols {
            s += w[r * cols + c] * x[c];
        }
        out.push(s);
    }
    out
}

fn ln(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let inv = (var + eps).sqrt().recip();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        out.push((x[i] - mean) * inv * w[i] + b[i]);
    }
    out
}

fn rope(head: &mut [f32], pos: u32, theta: f32, rot: usize) {
    let half = rot / 2;
    for j in 0..half {
        let ang = pos as f32 * theta.powf(-((2 * j) as f32) / rot as f32);
        let (s, c) = ang.sin_cos();
        let (a, b) = (head[j], head[j + half]);
        head[j] = a * c - b * s;
        head[j + half] = a * s + b * c;
    }
}

fn gelu(x: f32) -> f32 {
    let s = (x * std::f32::consts::FRAC_1_SQRT_2) as f64;
    let a = s.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = (1.0 - p * (-a * a).exp()).copysign(s);
    (0.5 * f64::from(x) * (1.0 + erf)) as f32
}

fn add_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(u, v)| u + v).collect()
}

fn ref_stack(
    m: &WMap,
    mut x: Vec<Vec<f32>>,
    dims: [usize; 4],
    theta: f32,
    eps: f32,
    qk: bool,
) -> Vec<Vec<f32>> {
    let [layers, heads, hd, rot] = dims;
    let (n, h, scale) = (x.len(), heads * hd, (hd as f32).sqrt().recip());
    for l in 0..layers {
        let w = |k: &str| m[&format!("layers.{l}.{k}")].as_slice();
        let mut qs = vec![vec![0.0; h]; n];
        let mut ks = vec![vec![0.0; h]; n];
        let mut vs = vec![vec![0.0; h]; n];
        for t in 0..n {
            let xn = ln(&x[t], w("norm1"), w("norm1_bias"), eps);
            let qkv = matvec(w("qkv"), None, &xn);
            qs[t].copy_from_slice(&qkv[..h]);
            ks[t].copy_from_slice(&qkv[h..2 * h]);
            vs[t].copy_from_slice(&qkv[2 * h..]);
            for hi in 0..heads {
                let r = hi * hd..(hi + 1) * hd;
                if qk {
                    let qn = ln(&qs[t][r.clone()], w("q_norm"), w("q_norm_bias"), eps);
                    let kn = ln(&ks[t][r.clone()], w("k_norm"), w("k_norm_bias"), eps);
                    qs[t][r.clone()].copy_from_slice(&qn);
                    ks[t][r.clone()].copy_from_slice(&kn);
                }
                rope(&mut qs[t][r.clone()], t as u32, theta, rot);
                rope(&mut ks[t][r], t as u32, theta, rot);
            }
        }
        let mut next = Vec::with_capacity(n);
        for t in 0..n {
            let mut ctx = vec![0.0f32; h];
            for hi in 0..heads {
                let o = hi * hd;
                let mut sc = vec![0.0f32; n];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n {
                    let mut d = 0.0f32;
                    for k in 0..hd {
                        d += qs[t][o + k] * ks[j][o + k];
                    }
                    sc[j] = d * scale;
                    mx = mx.max(sc[j]);
                }
                let ex: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
                let inv = ex.iter().sum::<f32>().recip();
                for j in 0..n {
                    let p = ex[j] * inv;
                    for k in 0..hd {
                        ctx[o + k] += p * vs[j][o + k];
                    }
                }
            }
            let r1 = add_vec(&x[t], &matvec(w("out_proj"), Some(w("out_bias")), &ctx));
            let n2 = ln(&r1, w("norm2"), w("norm2_bias"), eps);
            let mut f1 = matvec(w("fc1"), Some(w("fc1_bias")), &n2);
            for v in &mut f1 {
                *v = gelu(*v);
            }
            next.push(add_vec(&r1, &matvec(w("fc2"), Some(w("fc2_bias")), &f1)));
        }
        x = next;
    }
    x
}

#[test]
fn config_parses_checkpoint() {
    let text = concat!(
        r#"{"audio_token_id":131072,"text_config":{"hidden_size":2688},"#,
        r#""audio_config":{"speaker_activity_threshold":0.5,"asr_config":{"#,
        r#""hidden_size":1280,"num_hidden_layers":32,"num_attention_heads":10,"#,
        r#""intermediate_size":5120,"num_mel_bins":128,"subsampling_factor":8,"#,
        r#""hidden_act":"gelu","rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5}},"#,
        r#""diarization_config":{"chunk_length":500,"chunk_left_context":50,"chunk_right_context":50,"#,
        r#""fifo_length":40,"speaker_cache_update_period":300,"audio_config":{"#,
        r#""hidden_size":512,"num_hidden_layers":31,"num_attention_heads":8,"#,
        r#""intermediate_size":2048,"num_mel_bins":128,"subsampling_factor":8,"#,
        r#""hidden_act":"gelu","rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":1.0}},"#,
        r#""head_config":{"hidden_size":192,"num_speakers":8,"subsampling_factor":8},"#,
        r#""streaming_config":{"speaker_cache_length":188}}},"#,
        r#""ctc_timestamps":{"decoder_config":{"feat_in":1280,"num_classes":23862,"n_heads":16,"#,
        r#""n_layers":2,"ff_expansion":0.5,"rope_base":10000.0,"rotary_fraction":0.5,"#,
        r#""residual_scale":0.1,"upsampling_factor":2}}}"#
    );
    let offered = [Offered::parse("config.json", text).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = AudioConfig::read(&mut keys, 600);
    keys.finish().unwrap();
    assert_eq!(cfg.asr, AsrConfig::release(600));
    assert_eq!(cfg.diar, DiarConfig::release(600));
    assert_eq!(cfg.proj, ProjConfig::release(600));
    assert_eq!(cfg.ctc, CtcConfig::release(600));
    assert_eq!(cfg.audio_token_id, 131_072);
}

#[test]
fn encoders_match_reference() {
    let mut rng = Noise(42);
    let frames = 4usize;
    let pos: Vec<u32> = (0..frames as u32).collect();
    let bounds: Vec<u32> = (0..frames).flat_map(|_| [0, frames as u32]).collect();
    let (ac, dc) = (AsrConfig::small(), DiarConfig::small());
    let (pc, cc) = (ProjConfig::small(), CtcConfig::small());
    let (ag, dg) = (asr_program::<Linear>(&ac), diar_program::<Linear>(&dc));
    let (pg, cg) = (proj_program::<Linear>(&pc), ctc_program::<Linear>(&cc));
    let dev = Device::guess(&Settings::default());
    for g in [&ag, &dg, &pg, &cg] {
        assert!(lower(g, 0, &[(FRAMES, frames as u64)], &dev).is_ok());
    }

    // ASR encoder parity.
    let aws = weights(&ag, &mut Noise(1));
    let sub_in = (ac.subsampling * ac.mel_bins) as usize;
    let stacked: Vec<f32> = (0..frames * sub_in).map(|_| rng.draw() * 0.2).collect();
    let ain = [
        Tensor::f32(vec![frames, sub_in], stacked.clone()),
        Tensor::u32(vec![frames], pos.clone()),
        Tensor::u32(vec![frames, 2], bounds.clone()),
    ];
    let aout = run(&ag, &aws, 0, &ain).unwrap();
    let am = wmap(&ag, &aws);
    let mut ax = Vec::with_capacity(frames);
    for r in stacked.chunks(sub_in) {
        let p = matvec(&am["pre_proj"], None, r);
        ax.push(ln(&p, &am["embed_norm"], &am["embed_norm_bias"], ac.eps));
    }
    let ahd = ac.head_dim() as usize;
    let ad = [ac.layers as usize, ac.heads as usize, ahd, ahd / 2];
    let ax = ref_stack(&am, ax, ad, ac.rope_theta, ac.eps, true);
    let mut aref = Vec::new();
    for r in &ax {
        aref.extend(ln(r, &am["final_norm"], &am["final_norm_bias"], ac.eps));
    }
    assert!(max_abs_diff(aout[0].floats().unwrap(), &aref) < 1e-4);

    // Sortformer diarizer parity.
    let dws = weights(&dg, &mut Noise(2));
    let (cids, cmask) = subpixel_inputs(frames);
    let de = &dc.encoder;
    let demb: Vec<f32> = (0..frames * de.hidden as usize)
        .map(|_| rng.draw() * 0.2)
        .collect();
    let din = [
        Tensor::f32(vec![frames, de.hidden as usize], demb.clone()),
        Tensor::u32(vec![frames], pos),
        Tensor::u32(vec![frames, 2], bounds),
        Tensor::u32(vec![frames, 3], cids),
        Tensor::f32(vec![frames, 3, 1], cmask),
    ];
    let dout = run(&dg, &dws, 0, &din).unwrap();
    let dm = wmap(&dg, &dws);
    let mut dx = Vec::with_capacity(frames);
    for r in demb.chunks(de.hidden as usize) {
        dx.push(ln(r, &dm["embed_norm"], &dm["embed_norm_bias"], de.eps));
    }
    let dhd = de.head_dim() as usize;
    let dd = [de.layers as usize, de.heads as usize, dhd, dhd];
    let dx = ref_stack(&dm, dx, dd, de.rope_theta, de.eps, false);
    let hh = dc.head_hidden as usize;
    let mut dproj = Vec::with_capacity(frames);
    for r in &dx {
        let n = ln(r, &dm["final_norm"], &dm["final_norm_bias"], de.eps);
        dproj.push(matvec(
            &dm["encoder_proj"],
            Some(&dm["encoder_proj_bias"]),
            &n,
        ));
    }
    let mut dref = Vec::new();
    for t in 0..frames {
        let mut win = vec![0.0f32; hh * 3];
        for ic in 0..hh {
            win[ic * 3] = if t > 0 { dproj[t - 1][ic] } else { 0.0 };
            win[ic * 3 + 1] = dproj[t][ic];
            win[ic * 3 + 2] = if t + 1 < frames {
                dproj[t + 1][ic]
            } else {
                0.0
            };
        }
        let upv = matvec(&dm["subpixel"], Some(&dm["subpixel_bias"]), &win);
        for sub in upv.chunks(hh) {
            let r1: Vec<f32> = sub.iter().map(|v| v.max(0.0)).collect();
            let mut f1 = matvec(&dm["head_fc1"], Some(&dm["head_fc1_bias"]), &r1);
            for v in &mut f1 {
                *v = v.max(0.0);
            }
            dref.extend(matvec(&dm["head_out"], Some(&dm["head_out_bias"]), &f1));
        }
    }
    assert!(max_abs_diff(dout[0].floats().unwrap(), &dref) < 1e-4);

    // Speaker fusion projector parity.
    let pws = weights(&pg, &mut Noise(3));
    let (ns, hd) = (pc.num_speakers as usize, pc.hidden as usize);
    let act: Vec<f32> = (0..frames * ns)
        .map(|i| f32::from(u8::from(i % 3 == 0)))
        .collect();
    let tab = speaker_table(ns, hd);
    let pin = [
        Tensor::f32(vec![frames, hd], aref.clone()),
        Tensor::f32(vec![frames, ns], act.clone()),
        Tensor::f32(vec![ns, hd], tab.clone()),
    ];
    let pout = run(&pg, &pws, 0, &pin).unwrap();
    let pm = wmap(&pg, &pws);
    let mut pref = Vec::new();
    for t in 0..frames {
        let sp = ln(
            &act[t * ns..(t + 1) * ns],
            &pm["diar_norm"],
            &pm["diar_norm_bias"],
            pc.eps,
        );
        let mut fused = ln(
            &aref[t * hd..(t + 1) * hd],
            &pm["asr_norm"],
            &pm["asr_norm_bias"],
            pc.eps,
        );
        for s in 0..ns {
            for d in 0..hd {
                fused[d] += sp[s] * tab[s * hd + d];
            }
        }
        pref.extend(matvec(&pm["proj"], Some(&pm["proj_bias"]), &fused));
    }
    assert!(max_abs_diff(pout[0].floats().unwrap(), &pref) < 1e-4);

    // CTC word timestamp head parity.
    let (cws, up, ch) = (
        weights(&cg, &mut Noise(4)),
        frames * cc.upsample as usize,
        cc.hidden as usize,
    );
    let cpos: Vec<u32> = (0..up as u32).collect();
    let cbounds: Vec<u32> = (0..up).flat_map(|_| [0, up as u32]).collect();
    let cin = [
        Tensor::f32(vec![frames, ch], aref.clone()),
        Tensor::u32(vec![up], cpos),
        Tensor::u32(vec![up, 2], cbounds),
    ];
    let cout = run(&cg, &cws, 0, &cin).unwrap();
    let cm = wmap(&cg, &cws);
    let mut cup = Vec::with_capacity(up);
    for r in aref.chunks(ch) {
        let y = matvec(&cm["upsample"], None, r);
        for s in y.chunks(ch) {
            cup.push(add_vec(s, &cm["upsample_bias"]));
        }
    }
    let mut cx = Vec::with_capacity(up);
    for r in &cup {
        cx.push(ln(r, &cm["embed_norm"], &cm["embed_norm_bias"], cc.eps));
    }
    let chd = cc.head_dim() as usize;
    let cd = [cc.layers as usize, cc.heads as usize, chd, chd / 2];
    let cx = ref_stack(&cm, cx, cd, cc.rope_theta, cc.eps, true);
    let mut cref = Vec::new();
    for (u, h) in cup.iter().zip(&cx) {
        let f = ln(h, &cm["final_norm"], &cm["final_norm_bias"], cc.eps);
        let res: Vec<f32> = u
            .iter()
            .zip(&f)
            .map(|(a, b)| a + cc.residual_scale * b)
            .collect();
        cref.extend(matvec(&cm["head"], Some(&cm["head_bias"]), &res));
    }
    assert!(max_abs_diff(cout[0].floats().unwrap(), &cref) < 1e-4);
}
