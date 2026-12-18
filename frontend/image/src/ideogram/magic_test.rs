use super::magic::mode::{self, MagicMode};
use super::magic::schema::CallKind;
use super::magic::thumb::{thumbnail, thumbnail_size};
use super::magic::*;
use super::request::{Rules, model_plan};
use super::request_test::{TOKENIZER, png_claiming};
use super::verifier::CaptionVerifier;
use std::sync::{Arc, Mutex};
use tessera_engine::codec::{decode_image, synthetic_rgb};
use tessera_tasks::api::ImageRequest;
use tessera_tokenize::hf::Hf;

#[test]
fn reorders_element_keys() {
    let raw = "```json\n{\"aspect_ratio\":\"1:1\",\"compositional_deconstruction\":{\"background\":\"blue\",\"elements\":[{\"desc\":\"sign\",\"text\":\"ПРИВІТ\",\"bbox\":[0,0,100,100],\"type\":\"text\"}]}}\n```";
    let want = r#"{"compositional_deconstruction":{"background":"blue","elements":[{"type":"text","text":"ПРИВІТ","desc":"sign"}]}}"#;
    assert_eq!(parse_t2i_caption(raw).unwrap(), want);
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

pub(super) fn remote() -> MagicMode {
    MagicMode::Remote {
        url: "http://h/v1".into(),
        model: "magic-prompt-llm".into(),
        api_key: Some("key of --magic-prompt-url-key".into()),
    }
}

#[test]
fn magic_flag_keys() {
    let secret = |flag: &str, _: &str| Some(format!("key of {flag}"));
    let pick = |flags: &[(&'static str, &'static str)]| {
        let flags = flags.to_vec();
        let given = move |f: &str| flags.iter().find(|(k, _)| *k == f).map(|(_, v)| *v);
        MagicMode::from_flags(&given, &secret)
    };
    let mode = ("--magic-prompt", "claude-opus-v1");
    let keep = ("--no-strip-bboxes", "");
    let hosted = MagicMode::Hosted {
        preset: Preset::named(mode.1).unwrap(),
        api_key: "key of --magic-prompt-key".into(),
        strip_bboxes: false,
    };
    let url = ("--magic-prompt-url", "http://h/v1");
    assert_eq!(pick(&[mode, keep, ("--magic-prompt-key", "k")]), Ok(hosted));
    assert_eq!(pick(&[url]), Ok(remote()));
    assert!(pick(&[("--magic-prompt-key", "k")]).is_err());
    assert!(pick(&[("--magic-prompt-url-key", "k")]).is_err());
    assert!(pick(&[mode, url]).is_err());
    assert!(pick(&[("--magic-prompt-url", "h/v1")]).is_err());
    assert!(pick(&[keep]).is_err());
    assert!(pick(&[("--magic-prompt", "gpt-v1")]).is_err());
    let given = |f: &str| (f == "--magic-prompt").then_some("gemini-flash-v1");
    let err = MagicMode::from_flags(&given, &|_, _| None).unwrap_err();
    assert!(err.starts_with("magic prompt is enabled but no API key was found"));
}

#[test]
fn magic_retries_bad_answers() {
    let tokenizer = tokenizer();
    let ask = Ask {
        seed: Some(7),
        ..Ask::default()
    };
    let accept = |c: &str| {
        super::request::caption_ids(&tokenizer, &[(c, false, true)])?;
        super::request::drawable(&tokenizer, &CaptionVerifier, c, true).map_err(Fault::Answer)
    };
    let seen = Mutex::new(Vec::new());
    // Invalid caption, overflow, new brief, then removable boxes.
    let call = |kind: CallKind, _: [&str; 2], seed: Option<u64>, limit: Allowance| {
        let mut seen = seen.lock().unwrap();
        seen.push((kind.name(), seed.unwrap() >> 32, limit.tokens));
        let (text, used) = match (kind, seen.len()) {
            (CallKind::Brief, _) => (Ok(r#"{"prompt":"p"}"#.to_string()), 2000),
            (_, 2) => (Ok("{}".into()), 1600),
            (_, 3) => (Err(Fault::Long("long".into())), 3000),
            _ => {
                let elem = r#"{"type":"obj","bbox":[ 100 , 200 , 300 , 400 ],"desc":"a dot"}"#;
                let elems = vec![elem; 300].join(",");
                let raw = format!(
                    r#"{{"compositional_deconstruction":{{"background":"paper","elements":[{elems}]}}}}"#
                );
                let used = tokenizer.encode(&raw)?.len();
                assert!(used > 2048 && used <= limit.tokens);
                (Ok(raw), used)
            }
        };
        Ok(Completion { text, used })
    };
    let result = expand_as_trained(&call, &SystemPrompts::default(), &ask, &accept).unwrap();
    assert!(!result.caption.contains("bbox"));
    let want = [
        ("brief", 0, 4096),
        ("caption", 0, 4096),
        ("caption", 1, 4096),
        ("brief", 2, 4096),
        ("caption", 2, 3688),
    ];
    assert_eq!(seen.into_inner().unwrap(), want);
    let bad = |_: CallKind, _: [&str; 2], _: Option<u64>, _: Allowance| {
        let text = Ok("{}".into());
        Ok(Completion { text, used: 1 })
    };
    let err = expand_as_trained(&bad, &SystemPrompts::default(), &ask, &accept).unwrap_err();
    assert!(err.is::<Unavailable>() && err.to_string().contains("3 times"));
}

#[test]
fn vision_disconnect() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stopped = AtomicBool::new(false);
    let fail = |e| local::vision_failure(e, &stopped);
    fail("invalid image".into());
    assert!(!stopped.load(Ordering::Acquire));
    let gone = tessera_tasks::worker::Stopped("vision worker stopped");
    let failure = fail(gone.into());
    assert!(failure.to_string().contains("vision worker stopped"));
    assert!(stopped.load(Ordering::Acquire));
}

fn tokenizer() -> Hf {
    Hf::from_json(TOKENIZER.as_bytes()).unwrap()
}

/// A local context of `limit` rows, with empty system prompts.
fn local_plan(limit: usize) -> LocalContext {
    LocalContext {
        rewriter: super::magic::Rewriter {
            tokenizer: tokenizer(),
            prompts: SystemPrompts::default(),
            limit,
        },
        initial: 5120,
        spare: 0,
        row_bytes: 8,
        visual_width: 4 * 4096,
    }
}

/// Qwen3-VL 8B sizes, as the Ideogram 4.6 text encoder.
const QWEN3_VL: &str = r#"{"text_config": {"hidden_size": 4096, "num_hidden_layers": 36,
  "vocab_size": 151936, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
  "intermediate_size": 12288, "max_position_embeddings": 262144}, "vision_config": {
  "hidden_size": 1152, "depth": 27, "spatial_merge_size": 2, "intermediate_size": 4304,
  "deepstack_visual_indexes": [8, 16, 24], "out_hidden_size": 4096}}"#;

/// Adapter files that pass startup checks. `resample` stays absent.
pub(super) const PROCESSOR: &str = r#"{"image_processor": {"size": {"shortest_edge": 65536, "longest_edge": 16777216}, "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}}"#;
pub(super) const TEMPLATE: &str = r"{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' }}{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}{% endfor %}{% endif %}{{ '<|im_end|>\n' }}{% endfor %}{{ '<|im_start|>assistant\n' }}";

/// A weights folder named `tag` with every adapter file.
pub(super) fn adapter_dir(tag: &str, generation: &str) -> tessera_testkit::Scratch {
    let dir = tessera_testkit::Scratch::new(tag);
    let lora = dir.join(mode::LORA_SUBFOLDER);
    std::fs::create_dir_all(&lora).unwrap();
    std::fs::create_dir_all(dir.join("text_encoder")).unwrap();
    std::fs::write(dir.join("text_encoder/config.json"), QWEN3_VL).unwrap();
    for name in mode::LORA_FILES {
        let text = match name {
            "generation_config.json" => generation,
            "system_prompts.json" => {
                r#"{"text_to_image_brief":{"text":"a"},
                "text_to_image_caption":{"text":"a a"},"image_to_image":{"text":"a"}}"#
            }
            "tokenizer.json" => TOKENIZER,
            "processor_config.json" => PROCESSOR,
            "chat_template.jinja" => TEMPLATE,
            _ => "",
        };
        std::fs::write(lora.join(name), text).unwrap();
    }
    dir
}

/// An RTX 5090: CUDA reports 31.36 GiB.
#[test]
fn discrete_magic_room() {
    let dir = adapter_dir("magic-room", r#"{"repetition_penalty": 1.05}"#);
    // MXFP8 DiT, BF16 text encoder, VAE.
    let stages = [9_930_000_000, 15_140_000_000, 170_000_000];
    let opts = super::pipeline::IdeogramOptions::default();
    let over = Default::default();
    let plan = |m: u64, h| mode::planned_bytes(&dir, (m, false, &stages, h), &opts, &over);
    assert!(plan(33_670_000_000, 3_367_000_000).is_err());
    let (memory, headroom) = (48_000_000_000, 9_000_000_000);
    let room = plan(memory, headroom).unwrap().1;
    // Too few rows for the caption call.
    let rows = (room.rewriter.limit - 5000) as u64 * room.row_bytes;
    assert!(plan(memory - rows, headroom).is_err());
    // Auto turns an open failure into "off" only at startup.
    let (settings, progress) = (Default::default(), Default::default());
    let opened = mode::open_engine(&dir, &opts, &over, &settings, &progress, Some(room.into()));
    assert!(matches!(opened, Err(e) if e.to_string().contains("repetition_penalty")));
}

#[test]
fn local_context() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut plan = local_plan(32768);
    let fits = |text: &str, refs: &[_]| plan.rewriter.check(text, "1:1", refs);
    let check = |text: &str, n| fits(text, &vec![(1024, 1024); n]).unwrap();
    let now = plan.initial;
    assert_eq!(plan.capacity(now, check("cat", 0), Some(0)).unwrap(), now);
    assert!(check(&" cat".repeat(1200), 0) > now);
    for n in 16..=20 {
        let rows = check("edit", n);
        assert!(rows > n * 1024 + 4096);
        let free = (rows - now) as u64 * plan.row_bytes;
        assert_eq!(plan.capacity(now, rows, Some(free)).unwrap(), rows);
        assert!(plan.capacity(now, rows, Some(free - 1)).is_err());
    }
    let rows = check("edit", 1);
    let wide = fits("edit", &[(4096, 2048)]).unwrap();
    assert_eq!(wide, rows - 512);
    let bytes = plan.visual_bytes(&[(4096, 2048), (1024, 1024)]).unwrap();
    assert_eq!(bytes, (512 + 1024) * 4 * 4096 * 8);
    let open = |n| (n == now).then_some(n).ok_or("out of memory".into());
    let stopped = AtomicBool::new(false);
    let retry = |n| local::reopen(n, rows, open, &stopped).unwrap_err().1;
    assert_eq!(retry(now), Some(now));
    assert!(!stopped.load(Ordering::Acquire));
    assert_eq!(retry(now - 1), None);
    assert!(stopped.load(Ordering::Acquire));
    // A caption call reads a brief and writes a caption.
    assert!(local_plan(8192).rewriter.check("cat", "1:1", &[]).is_err());
    plan.rewriter.limit = 10_000;
    let mut rules = Rules::new(Default::default(), 4096, Ok(()), Arc::new(tokenizer()));
    rules.local = Some(Arc::new(plan));
    // Auto skips Magic Prompt for the long edit alone.
    let mut req = ImageRequest {
        prompt: "cat".into(),
        batch: vec![("edit".into(), vec![png_claiming(1024, 1024); 8])],
        size: Some((1024, 1024)),
        ..Default::default()
    };
    let p = model_plan(&req, &rules, true).unwrap();
    assert!(p.use_magic && p.skips[0].is_none());
    let status = serde_json::json!(Rewrite::Skipped(p.skips[1].clone().unwrap()).status());
    assert!(status["status"] == "skipped" && status["reason"].as_str().unwrap().contains("rows"));
    req.extras = super::request_test::magic(true);
    let err = model_plan(&req, &rules, true).unwrap_err();
    assert!(err.to_string().contains("rows"));
    (req.extras, req.prompt, req.batch) = (Default::default(), " cat".repeat(7000), Vec::new());
    assert!(model_plan(&req, &rules, true).is_err());
    rules.opts.magic_mode = remote();
    let local = Arc::into_inner(rules.local.take().unwrap()).unwrap();
    rules.remote = Some(Arc::new(local.rewriter));
    let err = model_plan(&req, &rules, true).unwrap_err();
    assert!(err.to_string().contains("rows"));
}

#[cfg(feature = "guided")]
mod grammar {
    use super::super::magic::schema::{CallKind, GuideCache};
    use serde_json::{Map, Value, json};
    use tessera_tokenize::hf::Hf;

    const EOS: u32 = 256;

    /// Byte-fallback tokens `<0x00>..<0xFF>`, then `<eos>`.
    fn byte_guides() -> GuideCache {
        let byte = |b| (format!("<0x{b:02X}>"), json!(b));
        let vocab: Map<String, Value> = (0..EOS).map(byte).collect();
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

    /// Unguided adapter answers and the reference fixtures.
    #[test]
    fn grammar_cases() {
        let cache = byte_guides();
        let cases: Value = serde_json::from_str(include_str!("magic/grammar_cases.json")).unwrap();
        for case in cases.as_array().unwrap() {
            let kind = match case["kind"].as_str().unwrap() {
                "brief" => CallKind::Brief,
                "caption" => CallKind::Caption,
                _ => CallKind::Edit,
            };
            let got = admits(&cache, kind, case["answer"].as_str().unwrap());
            assert_eq!(Some(got), case["admit"].as_bool(), "{}", case["from"]);
        }
    }
}
