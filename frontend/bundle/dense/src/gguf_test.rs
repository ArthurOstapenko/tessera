use crate::gguf::{chat_text, config, tokenizer, unweave};
use tessera_checkpoint::{Gguf, Meta, write_gguf};
use tessera_tokenize::hf::Hf;

/// The rows of `hf` in the order llama.cpp `permute` stores.
fn permute(hf: &[u32], width: usize, heads: usize) -> Vec<u32> {
    let rows = hf.len() / width;
    let dim = rows / heads;
    let mut out = Vec::with_capacity(hf.len());
    for new in 0..rows {
        let (head, at) = (new / dim, new % dim);
        let old = head * dim + (at % 2) * dim / 2 + at / 2;
        out.extend_from_slice(&hf[old * width..(old + 1) * width]);
    }
    out
}

/// `unweave` undoes the q and k row order of llama.cpp.
#[test]
fn unweave_undoes_permute() {
    let hf: Vec<u32> = (0..48).collect();
    for (width, heads) in [(1, 1), (1, 4), (2, 3), (4, 2)] {
        let stored = permute(&hf, width, heads);
        assert_ne!(stored, hf);
        assert_eq!(unweave(&stored, hf.len() / width, heads), hf);
    }
}

/// Granite's multipliers become the decoder's scales.
#[test]
fn granite_scales() {
    let u = |k: &str, v| (format!("granite.{k}"), Meta::U32(v));
    let f = |k: &str, v| (format!("granite.{k}"), Meta::F32(v));
    let meta = vec![
        u("embedding_length", 64),
        u("attention.head_count", 4),
        u("attention.head_count_kv", 4),
        u("block_count", 1),
        u("feed_forward_length", 128),
        u("vocab_size", 32),
        f("rope.freq_base", 1e4),
        f("attention.layer_norm_rms_epsilon", 1e-5),
        f("embedding_scale", 12.0),
        f("attention.scale", 0.015625),
        f("residual_scale", 0.25),
        f("logit_scale", 8.0),
    ];
    let path = tessera_testkit::stage("granite.gguf", &write_gguf(&meta, &[]));
    let s = config(&Gguf::open(&path).unwrap(), "granite", 1, 64)
        .unwrap()
        .scales;
    assert_eq!(
        (s.embed, s.attention, s.residual, s.logits),
        (12.0, Some(0.015625), 0.25, 0.125)
    );
}

/// A tiny GGUF tokenizer that splits text as `pre` says.
fn tiny(pre: &str) -> Hf {
    tiny_with(pre, &[])
}

/// `tiny` with more metadata entries.
fn tiny_with(pre: &str, more: &[(&str, Meta)]) -> Hf {
    let strs = |v: &[&str]| Meta::Array(v.iter().map(|s| Meta::Str((*s).into())).collect());
    let types = Meta::Array([3, 1, 1, 1, 1, 1, 1, 1, 1].map(Meta::U32).to_vec());
    let meta = [
        (
            "tokenizer.ggml.tokens",
            strs(&["<|im_start|>", "a", "b", "ab", "1", "2", "12", "(", "(a"]),
        ),
        ("tokenizer.ggml.token_type", types),
        ("tokenizer.ggml.merges", strs(&["a b", "1 2", "( a"])),
        ("tokenizer.ggml.pre", Meta::Str(pre.into())),
    ];
    let meta = meta.into_iter().chain(more.iter().cloned());
    let meta: Vec<_> = meta.map(|(k, v)| (k.to_owned(), v)).collect();
    let path = tessera_testkit::stage("tokenizer.gguf", &write_gguf(&meta, &[]));
    tokenizer(&Gguf::open(&path).unwrap()).unwrap()
}

/// Keeps control token ids and splits digits per `pre`.
#[test]
fn tokenizer_follows_pre() {
    let text = "<|im_start|>ab12";
    assert_eq!(tiny("llama-bpe").encode(text).unwrap(), [0, 3, 6]);
    assert_eq!(tiny("smollm").encode(text).unwrap(), [0, 3, 4, 5]);
    assert_eq!(tiny("qwen2").encode(text).unwrap(), [0, 3, 4, 5]);
    // Granite's `refact` splits like smollm, not like Qwen2.
    assert_eq!(tiny("qwen2").encode("(a").unwrap(), [8]);
    assert_eq!(tiny("refact").encode("(a").unwrap(), [7, 1]);
}

/// Raw prompts start with BOS when the file asks.
#[test]
fn tokenizer_adds_bos() {
    let bos = |add| {
        [
            ("tokenizer.ggml.add_bos_token", Meta::Bool(add)),
            ("tokenizer.ggml.bos_token_id", Meta::U32(0)),
        ]
    };
    assert_eq!(
        tiny_with("llama-bpe", &bos(true))
            .encode_special("ab")
            .unwrap(),
        [0, 3]
    );
    assert_eq!(
        tiny_with("llama-bpe", &bos(false))
            .encode_special("ab")
            .unwrap(),
        [3]
    );
    assert_eq!(tiny("llama-bpe").encode_special("ab").unwrap(), [3]);
}

/// The chat config names the file's BOS and EOS tokens.
#[test]
fn chat_text_names_tokens() {
    let tokens = Meta::Array(["<s>", "</s>", "a"].map(|s| Meta::Str(s.into())).to_vec());
    let meta = [
        ("tokenizer.ggml.tokens", tokens),
        ("tokenizer.ggml.bos_token_id", Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id", Meta::U32(1)),
    ];
    let meta: Vec<_> = meta.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let path = tessera_testkit::stage("chat.gguf", &write_gguf(&meta, &[]));
    let text = chat_text(&Gguf::open(&path).unwrap(), "t");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        (v["bos_token"].as_str(), v["eos_token"].as_str()),
        (Some("<s>"), Some("</s>"))
    );
}
