use crate::gguf::{chat_text, unweave};
use tessera_checkpoint::{Gguf, Meta, write_gguf};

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
