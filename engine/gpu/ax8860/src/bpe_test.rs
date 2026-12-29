use super::bpe::{Vocab, byte_to_char, char_to_byte, drain_utf8};

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn build_gguf(tokens: &[String], merges: &[&str], types: &[u32]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    let n_kv = 3u64 + u64::from(!types.is_empty());
    buf.extend_from_slice(&n_kv.to_le_bytes());
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen4");
    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        push_str(&mut buf, t);
    }
    push_str(&mut buf, "tokenizer.ggml.merges");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
    for m in merges {
        push_str(&mut buf, m);
    }
    if !types.is_empty() {
        push_str(&mut buf, "tokenizer.ggml.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for &t in types {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    buf
}

fn base_tokens() -> Vec<String> {
    (0..=255u8).map(|b| byte_to_char(b).to_string()).collect()
}

#[test]
fn byte_bijection() {
    let mut seen = std::collections::HashSet::new();
    for b in 0..=255u8 {
        let ch = byte_to_char(b);
        assert!(seen.insert(ch));
        assert_eq!(char_to_byte(ch), Some(b));
        let cp = ch as u32;
        let identity =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if identity {
            assert_eq!(cp, u32::from(b));
        } else {
            assert!((256..=323).contains(&cp));
        }
    }
    assert_eq!(byte_to_char(b'\t'), '\u{0109}');
    assert_eq!(byte_to_char(b'\n'), '\u{010a}');
    assert_eq!(byte_to_char(b' '), '\u{0120}');
    assert_eq!(byte_to_char(0x00), '\u{0100}');
    assert_eq!(byte_to_char(0xAD), '\u{0143}');
}

#[test]
fn bpe_merge_order() {
    let mut toks = base_tokens();
    toks.extend(
        [
            "bc",
            "ab",
            "Ex",
            "pl",
            "ai",
            "ain",
            "plain",
            "Explain",
            "\u{0120}\u{0120}",
            "\u{0120}d",
            "\u{0120}de",
            "\u{0120}def",
        ]
        .into_iter()
        .map(String::from),
    );
    let merges = [
        "b c",
        "a b",
        "E x",
        "p l",
        "a i",
        "ai n",
        "pl ain",
        "Ex plain",
        "\u{0120} \u{0120}",
        "\u{0120} d",
        "\u{0120}d e",
        "\u{0120}de f",
    ];
    let gguf = build_gguf(&toks, &merges, &[]);
    let vocab = Vocab::from_reader(&gguf[..]).unwrap();
    // Rank 0 ("b c") wins over rank 1 ("a b").
    assert_eq!(vocab.encode("abc"), vec![u32::from(b'a'), 256]);
    assert_eq!(vocab.encode("Explain"), vec![263]);
    assert_eq!(vocab.encode("   def"), vec![264, 267]);
    assert_eq!(vocab.decode(&vocab.encode("   def")), "   def");
}

#[test]
fn utf8_tabs_roundtrip() {
    let toks = base_tokens();
    let gguf = build_gguf(&toks, &[], &[]);
    let vocab = Vocab::from_reader(&gguf[..]).unwrap();
    let sample = "\tdef f():\n    return \"café € “”’ 你好世界\"\r\n";
    let ids = vocab.encode(sample);
    assert_eq!(ids.len(), sample.len());
    assert_eq!(vocab.decode(&ids), sample);
    assert!(vocab.encode("").is_empty());

    let mut pending = Vec::new();
    let mut streamed = String::new();
    for id in ids {
        vocab.decode_bytes(id, &mut pending);
        streamed.push_str(&drain_utf8(&mut pending));
    }
    assert!(pending.is_empty());
    assert_eq!(streamed, sample);
}

#[test]
fn qwen_special_tokens() {
    let mut toks = base_tokens();
    let mut types = vec![1u32; toks.len()];
    for (sp, ty) in [
        ("<|endoftext|>", 3),
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
    ] {
        toks.push(sp.to_string());
        types.push(ty);
    }
    let gguf = build_gguf(&toks, &[], &types);
    let vocab = Vocab::from_reader(&gguf[..]).unwrap();
    let text = "<|im_start|>user\na < b<|im_end|><think>\n</think><|endoftext|>";
    let ids = vocab.encode(text);
    assert_eq!(ids[0], 257);
    assert!(ids.contains(&258));
    assert!(ids.contains(&259));
    assert!(ids.contains(&260));
    assert_eq!(*ids.last().unwrap(), 256);
    assert_eq!(vocab.decode(&ids), text);
}
