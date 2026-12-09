use super::hf::Hf;
use serde_json::json;

#[test]
fn prefix_cache_bit_exact() {
    let flags = ["single_word", "lstrip", "rstrip", "normalized"].map(|f| (f, false));
    let tok = |id: u32, s: &str| {
        let mut o = json!({"id": id, "content": s, "special": true});
        o.as_object_mut()
            .unwrap()
            .extend(flags.map(|(f, v)| (f.into(), v.into())));
        o
    };
    let raw = json!({
        "version": "1.0",
        "added_tokens": [tok(8, "<|end|>"), tok(11, "<|user|>")],
        "pre_tokenizer": { "type": "Whitespace" },
        "model": {
            "type": "BPE",
            "ignore_merges": false,
            "vocab": {
                "a": 0, "b": 1, "ab": 2, "c": 3, "d": 4,
                "x": 5, "y": 6, "\u{FDD0}": 7, "é": 9, "中": 10
            },
            "merges": [["a", "b"]],
        },
    })
    .to_string();
    let mut cached = Hf::from_json(raw.as_bytes()).unwrap();
    cached.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
    let check = |p: &str, marked: bool| {
        let mut fresh = Hf::from_json(raw.as_bytes()).unwrap();
        if marked {
            fresh.read_marks('\u{FDD0}', '\u{FDD1}').unwrap();
            assert_eq!(
                cached.encode_marked(p).unwrap(),
                fresh.encode_marked(p).unwrap()
            );
        } else {
            assert_eq!(cached.encode(p).unwrap(), fresh.encode(p).unwrap());
        }
    };
    let sys = format!("{}<|end|><|user|>é中ab ", "ab c d ".repeat(350));
    let t1 = format!("{sys}x y<|end|><|user|>a b");
    let t2 = format!("{t1}<|end|><|user|>c d é中 ab");
    let t3 = format!("{sys}x y<|end|><|user|>d c ab");
    let t4 = format!("{sys}a\u{FDD1}b\u{FDD0}<|end|><|user|>x\u{FDD1}y");
    for p in [&t1, &t1, &t2, &t3] {
        check(p, false);
    }
    check(&t4, true);
    check(&format!("{t4}<|end|><|user|>ab"), true);
}
