use crate::gguf::{tokenizer, unweave};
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

/// A tiny GGUF tokenizer that splits text as `pre` says.
fn tiny(pre: &str) -> Hf {
    let strs = |v: &[&str]| Meta::Array(v.iter().map(|s| Meta::Str((*s).into())).collect());
    let types = Meta::Array([3, 1, 1, 1, 1, 1, 1].map(Meta::U32).to_vec());
    let meta = [
        (
            "tokenizer.ggml.tokens",
            strs(&["<|im_start|>", "a", "b", "ab", "1", "2", "12"]),
        ),
        ("tokenizer.ggml.token_type", types),
        ("tokenizer.ggml.merges", strs(&["a b", "1 2"])),
        ("tokenizer.ggml.pre", Meta::Str(pre.into())),
    ];
    let meta: Vec<_> = meta.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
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
}
