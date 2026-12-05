//! Qwen4 KFly melding parity and adapter tests.

use std::collections::HashMap;
use tessera_graph::{Graph, PathSeg, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models_core::Stack;
use tessera_models_dense::dflash::{self, TargetSpec};
use tessera_models_dense::qwen4_exp::{Config, KflyMeldConfig, KflyMeldMode, Moe, stepper};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

fn qwen4_kfly_cfg(with_kfly: bool) -> Config {
    let mut c = Config::tiny();
    // Hidden 256 uses two 128-element Hadamard blocks.
    c.stack = Stack::sized([64, 256, 2, 4, 64, 128], 2, 16);
    c.kv_heads = 2;
    c.rotary = 16;
    c.hc_rank = 32;
    c.shared_ffn = 128;
    c.ple = None;
    c.stack.taps = vec![2];
    if with_kfly {
        c.kfly_meld = Some(KflyMeldConfig {
            mode: KflyMeldMode::L3BijectiveK2,
            tap_layers: vec![1],
            head_lock: true,
        });
    }
    c
}

fn walsh_matrix(n: usize) -> Vec<f32> {
    let scale = (n as f64).sqrt().recip();
    (0..n * n)
        .map(|k| {
            let bits = ((k / n) & (k % n)).count_ones();
            (if bits.is_multiple_of(2) {
                scale
            } else {
                -scale
            }) as f32
        })
        .collect()
}

fn block_matmul(x: &[f32], mat: &[f32], blk: usize) -> Vec<f32> {
    x.chunks_exact(blk)
        .flat_map(|chunk| {
            (0..blk).map(move |col| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(row, &v)| v * mat[row * blk + col])
                    .sum::<f32>()
            })
        })
        .collect()
}

fn weight_name(g: &Graph, wi: usize) -> String {
    PathSeg::dotted(&g.weights[wi].path)
}

#[test]
fn qwen4_kfly_taps_parity() {
    let mut cfg_plain = qwen4_kfly_cfg(false);
    // Capture plain layer-1 tap and its top-1 router tap.
    cfg_plain.stack.taps = vec![2, 2002];
    let g_plain = stepper::<Moe>(&cfg_plain);
    verify(&g_plain).expect("plain verify");

    let cfg_meld = qwen4_kfly_cfg(true);
    let g_meld = stepper::<Moe>(&cfg_meld);
    verify(&g_meld).expect("meld verify");

    let w_plain = weights(&g_plain, &mut Noise(42));
    let plain_by_name: HashMap<String, &Tensor> = (0..g_plain.weights.len())
        .map(|i| (weight_name(&g_plain, i), &w_plain[i]))
        .collect();

    let n_exp = cfg_plain.experts as usize;
    let hid = cfg_plain.stack.hidden as usize;
    let head_signs: Vec<f32> = (0..hid)
        .map(|i| if i.is_multiple_of(3) { -1.0 } else { 1.0 })
        .collect();
    let in_signs: Vec<f32> = (0..hid)
        .map(|i| if i.is_multiple_of(5) { -1.0 } else { 1.0 })
        .collect();
    let h128 = walsh_matrix(128);
    let keep_tbl: Vec<f32> = (0..n_exp)
        .map(|e| if e.is_multiple_of(2) { 1.0 } else { 0.0 })
        .collect();
    let swap_tbl: Vec<f32> = (0..n_exp)
        .map(|e| if e % 2 == 1 { 1.0 } else { 0.0 })
        .collect();
    let mut sign_tbl = Vec::with_capacity(n_exp * hid);
    for e in 0..n_exp {
        let base = if e.is_multiple_of(2) { 1.0f32 } else { -1.0f32 };
        for d in 0..hid {
            sign_tbl.push(if d.is_multiple_of(7) { -base } else { base });
        }
    }

    let mut w_meld = Vec::with_capacity(g_meld.weights.len());
    for i in 0..g_meld.weights.len() {
        let name = weight_name(&g_meld, i);
        let t = match name.as_str() {
            "head" => {
                let orig = plain_by_name["head"];
                let sh = orig.shape.to_vec();
                let mut v = orig.floats().unwrap().to_vec();
                assert_eq!(sh[1], hid, "unexpected head shape {sh:?}");
                for r in 0..sh[0] {
                    for c in 0..hid {
                        v[r * hid + c] *= head_signs[c];
                    }
                }
                Tensor::f32(sh, v)
            }
            "kfly.h128" => Tensor::f32(vec![128, 128], h128.clone()),
            "kfly.head_signs" => Tensor::f32(vec![hid], head_signs.clone()),
            "kfly.tap.0.in_signs" => Tensor::f32(vec![hid], in_signs.clone()),
            "kfly.tap.0.keep_table" => Tensor::f32(vec![n_exp, 1], keep_tbl.clone()),
            "kfly.tap.0.swap_table" => Tensor::f32(vec![n_exp, 1], swap_tbl.clone()),
            "kfly.tap.0.sign_table" => Tensor::f32(vec![n_exp, hid], sign_tbl.clone()),
            other => plain_by_name[other].clone(),
        };
        w_meld.push(t);
    }

    let tokens = Tensor::u32(vec![4], vec![3, 17, 29, 41]);
    let positions = Tensor::u32(vec![4], vec![0, 1, 2, 3]);
    let slots = Tensor::u32(vec![4], vec![0, 0, 0, 0]);
    let ins = [tokens, positions, slots];

    let mut st_plain = Store::default();
    let out_plain = run_kept(&g_plain, &w_plain, &mut st_plain, 0, &ins).expect("run plain");
    let mut st_meld = Store::default();
    let out_meld = run_kept(&g_meld, &w_meld, &mut st_meld, 0, &ins).expect("run meld");

    // Verify exact zero target-logit drift.
    let lp = out_plain[1].floats().unwrap();
    let lm = out_meld[1].floats().unwrap();
    assert_eq!(lp.len(), lm.len());
    let max_logit_diff = lp
        .iter()
        .zip(lm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff < 1e-5,
        "target logit drift too high: {max_logit_diff}"
    );

    // Verify melded taps match the reference formula.
    let tp = out_plain[2].floats().unwrap();
    let tm = out_meld[2].floats().unwrap();
    assert_eq!(tp.len(), 4 * (hid + 1));
    assert_eq!(tm.len(), 4 * hid);
    let half = hid / 2;
    let mut max_tap_diff = 0.0f32;
    for row in 0..4 {
        let plain_row = &tp[row * (hid + 1)..row * (hid + 1) + hid];
        let e = tp[row * (hid + 1) + hid].round() as usize;
        let scaled: Vec<f32> = plain_row
            .iter()
            .zip(&in_signs)
            .map(|(a, b)| a * b)
            .collect();
        let xh = block_matmul(&scaled, &h128, 128);
        let meld_row = &tm[row * hid..(row + 1) * hid];
        for d in 0..hid {
            let sw = if d < half { xh[d + half] } else { xh[d - half] };
            let exp_val = (xh[d] * keep_tbl[e] + sw * swap_tbl[e]) * sign_tbl[e * hid + d];
            max_tap_diff = max_tap_diff.max((meld_row[d] - exp_val).abs());
        }
    }
    assert!(max_tap_diff < 1e-4, "melded tap mismatch: {max_tap_diff}");
}

#[test]
fn dflash_kfly_adapter() {
    let spec = TargetSpec {
        vocab: 64,
        hidden: 128,
        layers: 4,
        tied: false,
    };
    let mut c = dflash::Config::toy(&spec, 4, 0, 1, 16);
    c.kfly_tap_ffn = Some(128);
    let g = dflash::stepper::<Norm>(&c);
    verify(&g).expect("dflash kfly_tap_adapter verify");
    assert!(
        g.weights
            .iter()
            .any(|w| PathSeg::dotted(&w.path) == "kfly_ad.tap.0.gate"),
        "expected kfly_ad weights in dflash graph"
    );
}
