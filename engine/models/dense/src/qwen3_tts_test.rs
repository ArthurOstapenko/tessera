//! Synthetic graph and interpreter checks for Qwen3-TTS step graphs.

use crate::qwen3_tts::{
    CodePredictorConfig, Config, code_predictor_stepper, default_languages, talker_stepper,
};
use tessera_graph::{Role, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models_core::keys::{Keys, Offered};
use tessera_testkit::{Noise, weights};

#[test]
fn talker_traces_and_steps() {
    let cfg = Config::small();
    assert_eq!(cfg.talker.suppress_range(), (0, 64));
    assert_eq!(default_languages().get("english"), Some(&2050));
    let rel = Config::release_1b7(4, 2048);
    assert_eq!(rel.talker.stack.layers, 28);
    assert_eq!(rel.code_predictor.layers, 5);
    assert!(rel.code_predictor.needs_proj());
    assert_eq!(rel.code_predictor.max_steps(), 17);

    let g = talker_stepper(&cfg.talker);
    verify(&g).unwrap();
    let ws = weights(&g, &mut Noise(1337));
    let h = cfg.talker.stack.hidden as usize;
    let vocab = cfg.talker.stack.vocab as usize;
    let mut store = Store::default();
    let ple = Tensor::f32(vec![3, h], vec![0.05; 3 * h]);
    let pos = Tensor::u32(vec![3], vec![0, 1, 2]);
    let slots = Tensor::u32(vec![3], vec![0, 0, 0]);
    let outs = run_kept(&g, &ws, &mut store, 0, &[ple, pos, slots]).unwrap();
    assert_eq!(outs.len(), 2);
    assert_eq!(g.entries[0].outputs[0].role, Role::Taps);
    assert_eq!(g.entries[0].outputs[1].role, Role::Logits);
    assert_eq!(outs[0].shape, [3, h]);
    assert_eq!(outs[1].shape, [3, vocab]);
    assert!(outs[1].floats().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn code_predictor_steps() {
    let cfg = Config::small();
    let g = code_predictor_stepper(&cfg.code_predictor, 2, 16);
    verify(&g).unwrap();
    let groups = cfg.code_predictor.groups as usize;
    assert_eq!(g.entries.len(), 2 + groups);
    let ws = weights(&g, &mut Noise(42));
    let th = cfg.code_predictor.talker_hidden as usize;
    let h = cfg.code_predictor.hidden as usize;
    let vocab = cfg.code_predictor.vocab as usize;
    let mut store = Store::default();

    // Entry 1: prefill two tokens and gather row 1.
    let ple = Tensor::f32(vec![2, th], vec![0.04; 2 * th]);
    let out_ids = Tensor::u32(vec![2], vec![1, 1]);
    let pos = Tensor::u32(vec![2], vec![0, 1]);
    let slots = Tensor::u32(vec![2], vec![0, 0]);
    let out0 = run_kept(&g, &ws, &mut store, 1, &[ple, out_ids, pos, slots]).unwrap();
    assert_eq!(out0[0].shape, [2, vocab]);
    assert!(out0[0].floats().unwrap().iter().all(|v| v.is_finite()));

    // Entry 2: residual group 1 embedded directly from code.
    let code1 = Tensor::u32(vec![1], vec![3]);
    let pos1 = Tensor::u32(vec![1], vec![2]);
    let slot1 = Tensor::u32(vec![1], vec![0]);
    let out1 = run_kept(&g, &ws, &mut store, 2, &[code1, pos1, slot1]).unwrap();
    assert_eq!(out1[0].shape, [1, vocab]);
    assert!(out1[0].floats().unwrap().iter().all(|v| v.is_finite()));

    // Final `Forward` entry projects `[Rows, talker_hidden]` -> `[Rows, hidden]`.
    let raw = Tensor::f32(vec![4, th], vec![0.02; 4 * th]);
    let proj = run_kept(&g, &ws, &mut store, 1 + groups, &[raw]).unwrap();
    assert_eq!(proj[0].shape, [4, h]);
    assert!(proj[0].floats().unwrap().iter().all(|v| v.is_finite()));

    // Identity-projection variant (`talker_hidden == hidden`, e.g. 0.6B).
    let no_proj = CodePredictorConfig {
        talker_hidden: cfg.code_predictor.hidden,
        ..cfg.code_predictor
    };
    assert!(!no_proj.needs_proj());
    let g2 = code_predictor_stepper(&no_proj, 1, 8);
    verify(&g2).unwrap();
    assert_eq!(g2.entries.len(), 1 + groups);
}

#[test]
fn config_reads_json() {
    let raw = serde_json::json!({
        "im_start_token_id": 151644,
        "im_end_token_id": 151645,
        "assistant_token_id": 77091,
        "tts_bos_token_id": 151672,
        "tts_eos_token_id": 151673,
        "tts_pad_token_id": 151671,
        "speaker_encoder_config": { "enc_dim": 2048, "sample_rate": 24000 },
        "talker_config": {
            "hidden_act": "silu",
            "attention_bias": false,
            "vocab_size": 3072,
            "hidden_size": 2048,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "num_code_groups": 16,
            "text_vocab_size": 151936,
            "text_hidden_size": 2048,
            "code_predictor_config": {
                "hidden_act": "silu",
                "attention_bias": false,
                "vocab_size": 2048,
                "hidden_size": 1024,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 3072,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "num_code_groups": 16
            }
        }
    })
    .to_string();
    let offered = [Offered::parse("config.json", &raw).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = Config::read(&mut keys, 4, 4096);
    keys.finish().unwrap();
    assert_eq!(cfg.talker.stack.layers, 28);
    assert_eq!(cfg.code_predictor.groups, 15);
    assert_eq!(cfg.speaker_enc_dim, 2048);
    assert_eq!(cfg.speaker_sample_rate, 24_000);
}
