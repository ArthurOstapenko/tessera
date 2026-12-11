use super::magic::mode::MagicMode;
use super::magic::remote::{i2i_messages, t2i_messages};
use super::magic::schema::CallKind;
use super::magic::thumb::{thumbnail, thumbnail_size};
use super::magic::*;
use super::verifier::CaptionVerifier;
use serde_json::{Value, json};
use std::sync::{Mutex, mpsc};
use tessera_tasks::api::error_status;
use tessera_tasks::vision::{decode_image, synthetic_rgb};

#[test]
fn reorders_element_keys() {
    let raw = "```json\n{\"aspect_ratio\":\"1:1\",\"compositional_deconstruction\":{\"background\":\"blue\",\"elements\":[{\"desc\":\"sign\",\"text\":\"ПРИВІТ\",\"bbox\":[0,0,100,100],\"type\":\"text\"}]}}\n```";
    let got = parse_t2i_caption(raw).unwrap();
    assert_eq!(
        got,
        r#"{"compositional_deconstruction":{"background":"blue","elements":[{"type":"text","text":"ПРИВІТ","desc":"sign"}]}}"#
    );
}

#[test]
fn clamps_lowest_terms_aspect() {
    assert_eq!(lowest_terms_aspect(1920, 1080).unwrap(), "16:9");
    assert_eq!(lowest_terms_aspect(7000, 1000).unwrap(), "6:1");
    assert_eq!(lowest_terms_aspect(100, 900).unwrap(), "1:6");
}

#[test]
fn keeps_brief_whitespace() {
    let raw = r#"{"aspect_ratio":"1:1","prompt":" medium: photograph\n"}"#;
    assert_eq!(parse_brief(raw).unwrap(), " medium: photograph\n");
    assert!(parse_brief(r#"{"prompt":"  "}"#).is_err());
}

#[test]
fn thumbnail_matches_pillow() {
    let sizes = [
        ((4100, 10), (1024, 3)),
        ((1025, 10), (1024, 10)),
        ((3000, 3001), (1024, 1024)),
        ((10, 4100), (2, 1024)),
    ];
    for ((w, h), want) in sizes {
        assert_eq!(thumbnail_size(w, h, 1024), Some(want), "{w}x{h}");
    }
    // Pillow 13 thumbnails of `synthetic_rgb(w, h, 3)`.
    let cases = [
        (
            (37, 23, 8),
            "4173a26073a58173aba273afc473b3e573b95073bd1e73c241a7a560a7a681a7a8a2a7afc4a7b6e5a7b850a7ba1ea7c541dcab60dca981dca0a2dcb0c4dcbee5dcb450dcb61edcca415baf605baf815bb0a25bafc45baee55bae505bb31e5bce4140b36040b58140bea240aec440a0e540a85040af1e40d3",
        ),
        (
            (41, 9, 10),
            "3da3a156a3a471a3aa8ba3ada5a3b1bfa3b5dda3bbdea3be31a3c224a3c63d78a65678a47178aa8b78aaa578b5bf78b5dd78b9de78bb3178c62478c6",
        ),
    ];
    for ((w, h, side), want) in cases {
        let got = thumbnail(&synthetic_rgb(w, h, 3), side);
        let hex: String = got.pixels.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, want, "{w}x{h}");
    }
}

/// A JPEG's SOF0 sampling factors and first luma quantizer.
fn jpeg_layout(jpeg: &[u8]) -> (Vec<u8>, u8) {
    let (mut at, mut sampling, mut quant) = (2, Vec::new(), 0);
    while jpeg[at + 1] != 0xDA {
        let seg = &jpeg[at + 2..];
        match jpeg[at + 1] {
            0xC0 => sampling = (0..usize::from(seg[7])).map(|c| seg[9 + 3 * c]).collect(),
            0xDB if quant == 0 => quant = seg[3],
            _ => {}
        }
        at += 2 + usize::from(u16::from_be_bytes([seg[0], seg[1]]));
    }
    (sampling, quant)
}

#[test]
fn reference_jpeg_layout() {
    let jpeg = encode_jpeg(&synthetic_rgb(70, 10, 3)).unwrap();
    // 4:4:4 sampling factors, and the quality 90 quantizer.
    assert_eq!(jpeg_layout(&jpeg), (vec![0x11, 0x11, 0x11], 3));
    let back = decode_image(&jpeg).unwrap();
    assert_eq!((back.width, back.height), (70, 10));
}

#[test]
fn hosted_prompt_messages() {
    let t2i = t2i_messages("a cat", "3:2").unwrap();
    let system = t2i[0]["content"].as_str().unwrap();
    assert!(system.starts_with("You convert a natural-language user idea"));
    assert!(system.ends_with("`on a transparent background`."));
    let user = "TARGET IMAGE ASPECT RATIO: 3:2 (width:height).\nUser idea: a cat";
    assert_eq!(t2i[1]["content"], user);
    let i2i = i2i_messages("make it red", &[synthetic_rgb(70, 10, 3)]).unwrap();
    assert!(
        i2i[0]["content"]
            .as_str()
            .unwrap()
            .starts_with("You are a meticulous")
    );
    let parts = i2i[1]["content"].as_array().unwrap();
    let text = "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 7:1\n\nUSER PROMPT:\nmake it red";
    assert_eq!(parts[1]["text"], text);
    let url = parts[0]["image_url"]["url"].as_str().unwrap();
    let b64 = url.strip_prefix("data:image/jpeg;base64,").unwrap();
    let jpeg = tessera_http::base64_decode(b64).unwrap();
    assert_eq!(jpeg, encode_jpeg(&synthetic_rgb(70, 10, 3)).unwrap());
}

/// A loopback chat server answering `reply`, with each request seen.
fn chat_server(status: u16, reply: Value) -> (String, mpsc::Receiver<(Option<String>, Value)>) {
    let listener = tessera_testkit::tcp_bind().unwrap();
    let url = format!(
        "http://{}/api/v1/chat/completions",
        listener.local_addr().unwrap()
    );
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        tessera_http::run(listener, Default::default(), move |req| {
            let auth = req.header("authorization").map(str::to_string);
            let _ = tx.send((auth, serde_json::from_slice(&req.body).unwrap()));
            tessera_http::Response::json(status, &reply)
        })
    });
    (url, rx)
}

#[test]
fn hosted_presets_openrouter() {
    let content = "```json\n{\"aspect_ratio\":\"1:1\",\"high_level_description\":\"x\",\"compositional_deconstruction\":{\"background\":\"b\",\"elements\":[{\"desc\":\"d\",\"type\":\"obj\",\"bbox\":[1,2,3,4]}]}}\n```";
    let (url, seen) = chat_server(200, json!({"choices": [{"message": {"content": content}}]}));
    let gemini = Preset::named("gemini-flash-v1").unwrap();
    let exp = HostedMagicPrompt::at(&url, gemini, "or-key".into(), true);
    let ask = |aspect_ratio| Ask {
        prompt: "a cat",
        aspect_ratio,
        references: &[],
        decoded: &[],
        seed: None,
    };
    let exp = exp.expand(&ask("16:9"), &|_| Ok(())).unwrap();
    let want = r#"{"high_level_description":"x","compositional_deconstruction":{"background":"b","elements":[{"desc":"d","type":"obj"}]}}"#;
    assert_eq!((exp.caption.as_str(), exp.brief), (want, None));
    let (auth, body) = seen.recv().unwrap();
    assert_eq!(auth.as_deref(), Some("Bearer or-key"));
    assert_eq!(body["model"], "google/gemini-3.8-flash");
    assert_eq!(body["max_tokens"], 16384);
    assert_eq!(body["reasoning"], json!({"effort": "low"}));
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    assert!(body.get("temperature").is_none());
    let claude = Preset::named("claude-opus-v1").unwrap();
    let kept = HostedMagicPrompt::at(&url, claude, "k".into(), false);
    assert!(
        kept.expand(&ask("1:1"), &|_| Ok(()))
            .unwrap()
            .caption
            .contains(r#""bbox":[1,2,3,4]"#)
    );
    let (_, body) = seen.recv().unwrap();
    assert_eq!(body["model"], "anthropic/claude-opus-5.5");
    assert!(body.get("response_format").is_none());
    let (url, _seen) = chat_server(429, json!({"error": {"message": "credits"}}));
    let hosted = HostedMagicPrompt::at(&url, claude, "k".into(), true);
    let err = hosted.expand(&ask("1:1"), &|_| Ok(())).unwrap_err();
    let got = (error_status(&err), err.to_string());
    assert_eq!(got, (503, "OpenRouter returned 429".to_string()));
}

#[test]
fn magic_flag_keys() {
    let secret = |flag: &str, _: &str| Some(format!("key of {flag}"));
    let pick = |flags: &[(&'static str, &'static str)]| {
        let flags = flags.to_vec();
        let given = move |f: &str| flags.iter().find(|(k, _)| *k == f).map(|(_, v)| *v);
        MagicMode::from_flags(&given, &secret)
    };
    let Ok(MagicMode::Hosted {
        preset,
        api_key,
        strip_bboxes,
    }) = pick(&[
        ("--magic-prompt", "claude-opus-v1"),
        ("--no-strip-bboxes", ""),
    ])
    else {
        panic!("hosted mode")
    };
    let hosted = (preset.name, api_key.as_str(), strip_bboxes);
    assert_eq!(
        hosted,
        ("claude-opus-v1", "key of --magic-prompt-key", false)
    );
    let remote = MagicMode::Remote {
        url: "http://h/v1".into(),
        model: "magic-prompt-llm".into(),
        api_key: Some("key of --magic-prompt-url-key".into()),
    };
    assert_eq!(pick(&[("--magic-prompt-url", "http://h/v1")]), Ok(remote));
    let refused = [
        &[
            ("--magic-prompt", "gemini-flash-v1"),
            ("--magic-prompt-url", "u"),
        ][..],
        &[("--no-strip-bboxes", "")],
        &[("--magic-prompt", "gpt-v1")],
    ];
    for flags in refused {
        assert!(pick(flags).is_err(), "{flags:?}");
    }
    let given = |f: &str| (f == "--magic-prompt").then_some("gemini-flash-v1");
    let err = MagicMode::from_flags(&given, &|_, _| None).unwrap_err();
    assert!(err.starts_with("magic prompt is enabled but no API key was found"));
}

#[test]
fn magic_retries_bad_answers() {
    let ask = Ask {
        seed: Some(7),
        ..Ask::default()
    };
    let accept = |c: &str| CaptionVerifier.verify_raw(c).pop().map_or(Ok(()), Err);
    let seen = Mutex::new(Vec::new());
    let call = |kind: CallKind, _: &str, _: &str, _: &[Vec<u8>], seed| {
        let mut seen = seen.lock().unwrap();
        seen.push((kind.name(), seed));
        // The first caption has a text element without its text.
        let text = [r#""text":"HI","#, ""][usize::from(seen.len() == 2)];
        Ok(match kind {
            CallKind::Brief => r#"{"prompt":"p"}"#.to_string(),
            _ => format!(
                r#"{{"compositional_deconstruction":{{"background":"b","elements":[{{"type":"text",{text}"desc":"d"}}]}}}}"#
            ),
        })
    };
    expand_as_trained(&call, &SystemPrompts::default(), &ask, &accept).unwrap();
    let want = [
        ("brief", Some(7)),
        ("caption", Some(7)),
        ("caption", Some(7 | 1 << 32)),
    ];
    assert_eq!(*seen.lock().unwrap(), want);
}

#[cfg(feature = "guided")]
mod grammar {
    use super::super::magic::schema::{CallKind, GuideCache};
    use serde_json::{Map, Value, json};
    use tessera_tokenize::hf::Hf;

    const EOS: u32 = 256;

    /// Byte-fallback tokens `<0x00>..<0xFF>`, then `<eos>`.
    fn byte_guides() -> GuideCache {
        let vocab: Map<String, Value> = (0..EOS)
            .map(|b| (format!("<0x{b:02X}>"), json!(b)))
            .collect();
        let eos = json!({ "id": EOS, "content": "<eos>", "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true });
        let file = json!({ "version": "1.0", "added_tokens": [eos], "normalizer": null,
            "pre_tokenizer": null, "post_processor": null,
            "decoder": { "type": "Sequence", "decoders": [{ "type": "ByteFallback" }] },
            "model": { "type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": true } });
        let hf = Hf::from_json(&serde_json::to_vec(&file).unwrap()).unwrap();
        let words = (EOS as usize + 1).div_ceil(32);
        GuideCache::build(tessera_tasks::guided::guides(&hf, &[EOS], words).unwrap()).unwrap()
    }

    /// Whether `kind` admits `answer`, then ends.
    fn admits(cache: &GuideCache, kind: CallKind, answer: &str) -> bool {
        let mut guide = cache.guide(kind).unwrap();
        for id in answer.bytes().map(u32::from) {
            if !guide.allowed().is_ok_and(|a| a.allows(id)) || guide.accept(id).is_err() {
                return false;
            }
        }
        guide.done() || guide.allowed().is_ok_and(|a| a.allows(EOS))
    }

    #[test]
    fn strict_grammars() {
        let cache = byte_guides();
        let caption = |elems: &str| {
            format!(
                r#"{{"aspect_ratio":"3:2","compositional_deconstruction":{{"background":"b","elements":[{elems}]}}}}"#
            )
        };
        let good = r##"{"type":"obj","bbox":[0,0,9,9],"desc":"a","color_palette":["#1A2B3C"]},{"type":"text","text":"ДОБРИЙ ВЕЧІР","desc":"sign"}"##;
        assert!(admits(&cache, CallKind::Caption, &caption(good)));
        let refused = [
            r#"{"type":"text","desc":"sign"}"#,
            r#"{"type":"obj","text":"HI","desc":"a"}"#,
            r#"{"type": "obj","desc":"a"}"#,
        ];
        for elem in refused {
            assert!(!admits(&cache, CallKind::Caption, &caption(elem)), "{elem}");
        }
    }
}
