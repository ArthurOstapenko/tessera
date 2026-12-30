//! KFly melding parity and zero-drift tests.

use tessera_graph::{PathSeg, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models_core::shared::{Stack, Steps};
use tessera_models_moe::hy4::{Config, KflyMeldConfig, KflyMeldMode, PlainLatent, stepper};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn kfly_small_cfg(mode: Option<KflyMeldMode>) -> Config {
    let mut c = Config::hy4_small();
    // Hidden=256 (2x128), latent=256 (2x128) so H_128 block
    c.stack = Stack::sized([64, 256, 2, 4, 32, 64], 2, 16);
    c.stack.steps = Steps::Plain;
    c.stack.taps = vec![2 + 2 + 1, 2 + 1]; // Layer 1 KV tap + hidden tap.
    c.dense_layers = 1; // layer 0 dense, layer 1 MoE
    c.swa_heads = 4;
    c.swa_pattern = vec![false, true];
    c.nope = 16;
    c.rope = 16;
    c.q_latent = 32;
    c.latent = 256;
    c.routed_hidden = 32;
    c.experts = 4;
    c.top_k = 2;
    c.kfly_meld = mode.map(|m| KflyMeldConfig {
        mode: m,
        tap_layers: vec![1],
    });
    c
}

fn hadamard_128() -> Vec<f32> {
    let inv = (1.0 / 128.0f64.sqrt()) as f32;
    let sign = |i: u32| (-1.0f32).powi(((i / 128) & (i % 128)).count_ones() as i32);
    (0..128 * 128).map(|i| sign(i) * inv).collect()
}

fn apply_h128_cpu(x: &[f32], h128: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (k, o) in out.iter_mut().enumerate() {
        let xb = &x[k / 128 * 128..][..128];
        *o = (0..128).map(|i| xb[i] * h128[i * 128 + k % 128]).sum();
    }
    out
}

#[test]
fn kfly_all_modes_verify() {
    for mode in [
        KflyMeldMode::Step0Linear,
        KflyMeldMode::L3HidOnly,
        KflyMeldMode::L3DualK2,
        KflyMeldMode::L3DualK2Anchor1,
        KflyMeldMode::L3DualK2SignKv,
    ] {
        let cfg = kfly_small_cfg(Some(mode));
        let g = stepper::<PlainLatent>(&cfg);
        verify(&g).unwrap_or_else(|e| panic!("verify failed for {mode:?}: {e:?}"));
    }
}

#[test]
fn kfly_l3_exact_taps() {
    let mut cfg_plain = kfly_small_cfg(None);
    // Also capture layer 1 router top1 (2*2
    cfg_plain.stack.taps = vec![5, 7, 3];
    let g_plain = stepper::<PlainLatent>(&cfg_plain);
    verify(&g_plain).expect("plain verify");
    let cfg_meld = kfly_small_cfg(Some(KflyMeldMode::L3DualK2));
    let g_meld = stepper::<PlainLatent>(&cfg_meld);
    verify(&g_meld).expect("meld verify");
    let w_plain = weights(&g_plain, &mut Noise(42));
    let plain_by_name: std::collections::HashMap<String, &Tensor> = g_plain
        .weights
        .iter()
        .map(|w| PathSeg::dotted(&w.path))
        .zip(&w_plain)
        .collect();
    // Deterministic Lock-2 s_head in {-1, +1}^256 and
    let every = |m: usize| -> Vec<f32> {
        let sign = |i: usize| if i.is_multiple_of(m) { -1.0 } else { 1.0 };
        (0..256).map(sign).collect()
    };
    let [s_head, signs_hid, signs_kv] = [3, 5, 7].map(every);
    let h128 = hadamard_128();
    // Experts [0, 2] -> bucket 0, [1,
    let bmap: [usize; 4] = [0, 1, 0, 1];
    let swap_tbl: Vec<f32> = bmap
        .iter()
        .map(|&b| if b == 1 { 1.0 } else { 0.0 })
        .collect();
    let mut sign_tbl = Vec::with_capacity(4 * 256);
    for &b in &bmap {
        let s = if b == 0 { 1.0f32 } else { -1.0f32 };
        for blk in 0..2 {
            let bs = if blk == 0 { s } else { -s };
            for _ in 0..128 {
                sign_tbl.push(bs);
            }
        }
    }
    let mut w_meld: Vec<Tensor> = Vec::with_capacity(g_meld.weights.len());
    for i in 0..g_meld.weights.len() {
        let name = PathSeg::dotted(&g_meld.weights[i].path);
        let t = match name.as_str() {
            "norm" => {
                let orig = plain_by_name["norm"];
                let mut v = orig.floats().unwrap().to_vec();
                for (a, &s) in v.iter_mut().zip(&s_head) {
                    *a *= s;
                }
                Tensor::f32(orig.shape.to_vec(), v)
            }
            "head" => {
                // head shape in graph is [Hidden, Vocab]
                let orig = plain_by_name["head"];
                let sh = orig.shape.to_vec();
                let mut v = orig.floats().unwrap().to_vec();
                assert_eq!(sh[1], 256, "unexpected head shape {sh:?}");
                for (i, a) in v.iter_mut().enumerate() {
                    *a *= s_head[i % 256];
                }
                Tensor::f32(sh, v)
            }
            "kfly.h128" => Tensor::f32(vec![128, 128], h128.clone()),
            "kfly.hid_in_signs" => {
                let comb: Vec<f32> = s_head.iter().zip(&signs_hid).map(|(a, b)| a * b).collect();
                Tensor::f32(vec![256], comb)
            }
            "kfly.hid_swap_table" | "kfly.kv.0.swap_table" => {
                Tensor::f32(vec![4, 1], swap_tbl.clone())
            }
            "kfly.hid_sign_table" | "kfly.kv.0.sign_table" => {
                Tensor::f32(vec![4, 256], sign_tbl.clone())
            }
            "kfly.kv.0.in_signs" => Tensor::f32(vec![256], signs_kv.clone()),
            other => plain_by_name[other].clone(),
        };
        w_meld.push(t);
    }
    let ins = [vec![3, 17, 29, 41], vec![0, 1, 2, 3], vec![0; 4]].map(|v| Tensor::u32(vec![4], v));
    let run = |g: &_, w: &[Tensor]| run_kept(g, w, &mut Store::default(), 0, &ins).unwrap();
    let (out_plain, out_meld) = (run(&g_plain, &w_plain), run(&g_meld, &w_meld));
    // The melded target logits do not drift.
    let lp = out_plain[1].floats().unwrap();
    let lm = out_meld[1].floats().unwrap();
    assert_eq!(lp.len(), lm.len());
    let max_logit_diff = max_abs_diff(lp, lm);
    assert!(max_logit_diff < 1e-5, "logit drift {max_logit_diff}");
    // The emitted taps match the formula.
    let tp = out_plain[2].floats().unwrap();
    let tm = out_meld[2].floats().unwrap();
    let mut max_tap_diff = 0.0f32;
    for row in 0..4 {
        let p_row = &tp[row * 529..(row + 1) * 529];
        let m_row = &tm[row * 528..(row + 1) * 528];
        let lat_p = &p_row[0..256];
        let rope_p = &p_row[256..272];
        let r1 = p_row[272].round() as usize;
        let hid_p = &p_row[273..529];
        // RoPE part must be identical
        for j in 0..16 {
            max_tap_diff = max_tap_diff.max((rope_p[j] - m_row[256 + j]).abs());
        }
        // KV latent meld at 0, hidden meld at 272.
        for (plain, signs, at) in [(lat_p, &signs_kv, 0), (hid_p, &signs_hid, 272)] {
            let signed: Vec<f32> = plain.iter().zip(signs).map(|(a, b)| a * b).collect();
            let turned = apply_h128_cpu(&signed, &h128);
            for j in 0..256 {
                let src = if bmap[r1] == 1 { (j + 128) % 256 } else { j };
                let exp = turned[src] * sign_tbl[r1 * 256 + j];
                max_tap_diff = max_tap_diff.max((exp - m_row[at + j]).abs());
            }
        }
    }
    assert!(max_tap_diff < 1e-4, "KFly tap mismatch {max_tap_diff}");
}

#[test]
fn dfly_kfly_adapter_verify() {
    let mut cfg = tessera_models_moe::hy4::dfly::DflyConfig::small();
    cfg.kfly_hid_ffn = 32;
    cfg.kfly_kv_ffn = 32;
    let g = tessera_models_moe::hy4::dfly::stepper(&cfg);
    tessera_graph::verify(&g).expect("dfly kfly adapter graph verify");
}
