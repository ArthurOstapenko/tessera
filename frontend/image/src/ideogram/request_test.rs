use super::Extras;
use super::intake::{Finish, Job, Piece};
use super::magic_test;
use super::pipeline::IdeogramOptions;
use super::pipeline::MagicMode::Off;
use super::request::{Rules, caption_ids, check, model_plan};
use super::safety::HiveKeys;
use crate::http::failure;
use std::sync::Arc;
use tessera_engine::codec::RgbImage;
use tessera_tasks::api::ImageRequest;
use tessera_tokenize::hf::Hf;

/// Words become `a`. Three added tokens stay whole.
pub(super) const TOKENIZER: &str = r#"{"added_tokens": [
  {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
  {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
  {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}],
 "pre_tokenizer": {"type": "WhitespaceSplit"},
 "model": {"type": "WordLevel", "unk_token": "a",
   "vocab": {"a": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}}}"#;

pub(super) fn rules() -> Rules {
    let tokenizer = Arc::new(Hf::from_json(TOKENIZER.as_bytes()).unwrap());
    let off = Err("magic prompt is off on this server");
    Rules::new(IdeogramOptions::default(), 64 * 64, off, tokenizer)
}

/// A gray PNG header for `w` by `h`, without pixels.
pub(super) fn png_claiming(w: u32, h: u32) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let ihdr = [&w.to_be_bytes()[..], &h.to_be_bytes(), &[8, 0, 0, 0, 0]].concat();
    for (kind, data) in [(b"IHDR", &ihdr[..]), (b"IDAT", &[]), (b"IEND", &[])] {
        out.extend((data.len() as u32).to_be_bytes());
        let body = [&kind[..], data].concat();
        let mut c = !0u32;
        for &b in &body {
            c ^= u32::from(b);
            for _ in 0..8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            }
        }
        out.extend(body);
        out.extend((!c).to_be_bytes());
    }
    out
}

/// Request extras that hold `fields`.
pub(super) fn knobs(fields: Extras) -> serde_json::Map<String, serde_json::Value> {
    fields.into_extras(None).unwrap()
}

/// Request extras that set `magic_prompt`.
pub(super) fn magic(on: bool) -> serde_json::Map<String, serde_json::Value> {
    knobs(Extras {
        magic_prompt: Some(on),
        ..Default::default()
    })
}

pub(super) fn cat() -> ImageRequest {
    ImageRequest {
        prompt: "a cat".into(),
        n: 1,
        ..ImageRequest::default()
    }
}

type Change = fn(&mut ImageRequest);
type Setting = fn(&mut IdeogramOptions);

fn photos(count: usize) -> Vec<Vec<u8>> {
    vec![png_claiming(512, 512); count]
}

/// Each case gets a 400 whose message says why.
#[test]
fn refuses_before_queueing() {
    let cases: [(&str, Change); 7] = [
        ("steps` must be", |r| r.steps = Some(0)),
        ("token `<|im_end|>`", |r| r.prompt = "a<|im_end|>b".into()),
        ("tokens, above the 2048", |r| {
            r.prompt = "word ".repeat(2100)
        }),
        ("magic prompt is off", |r| r.extras = magic(true)),
        ("`guidance` must be finite", |r| {
            r.guidance = Some(f32::INFINITY)
        }),
        ("other than 1", |r| r.negative_prompt = Some("fog".into())),
        ("20000x20000, above", |r| {
            r.references = vec![png_claiming(20_000, 20_000)]
        }),
    ];
    for (want, change) in cases {
        let mut req = cat();
        change(&mut req);
        let err = check(&req, &rules()).unwrap_err();
        assert!(err.to_string().contains(want), "{want}: {err}");
        assert_eq!(failure(&err).status, 400, "{want}");
    }
    // 12 images and 150 steps pass: the queue weighs steps.
    let mut fine = cat();
    (fine.n, fine.steps, fine.prompt) = (12, Some(150), "a <think> b".into());
    let long = check(&fine, &rules()).unwrap();
    let times = Some((0..=75).map(|t| t as f32 / 75.).collect());
    (fine.steps, fine.extras) = (
        None,
        knobs(Extras {
            times,
            ..Default::default()
        }),
    );
    assert_eq!(long.units, 2. * check(&fine, &rules()).unwrap().units);
    // A header without pixels fails before the queue.
    fine.references = photos(1);
    let prepared = |req: &ImageRequest| {
        let plan = check(req, &rules()).unwrap();
        let job = Job::prepare(req, plan, &Default::default(), &Off);
        job.err().unwrap()
    };
    let err = prepared(&fine);
    assert!(failure(&err).status == 400 && err.to_string().starts_with("reference image 0"));
    fine.size = Some((512, 512));
    (fine.references, fine.batch) = (Vec::new(), vec![("b".into(), photos(1))]);
    let err = prepared(&fine).to_string();
    assert!(err.starts_with("prompt[1] reference image 0"), "{err}");
}

#[test]
fn big_photo_edits() {
    let photo = Some(png_claiming(4032, 3024));
    let edit = ImageRequest {
        references: vec![photo.clone().unwrap(), png_claiming(1024, 768)],
        mask: photo,
        ..cat()
    };
    let plan = check(&edit, &rules()).unwrap();
    let mut piece = Piece::new("p");
    for (width, height) in [(4032, 3024), (1024, 768)] {
        let pixels = vec![100; width * height * 3];
        let im = RgbImage {
            width,
            height,
            pixels,
        };
        piece.keep(&Arc::new(im), Some(plan.out()), &plan, 0);
    }
    let vae: Vec<_> = piece.refs.iter().map(|r| (r.width, r.height)).collect();
    assert_eq!(vae, [(1152, 864), (320, 256)]);
    let small = &piece.refs[0];
    let mut raw = (**small).clone();
    raw.pixels.fill(101);
    let finish = Finish::new(&cat(), &plan, &HiveKeys::default()).unwrap();
    let got = finish.finish(0, &piece, raw).unwrap();
    let pixels = got.rgba.as_chunks::<4>().0;
    assert!(pixels.iter().all(|p| *p == [100, 100, 100, 255]));
    let sizes = (plan.size, plan.exact_out, plan.restores);
    assert_eq!(sizes, ((1152, 864), Some((4032, 3024)), vec![true]));
    let asked = ImageRequest {
        size: Some((1536, 1024)),
        ..cat()
    };
    let err = check(&asked, &rules()).unwrap_err().to_string();
    assert!(err.contains("raise --image-size"), "{err}");
}

#[test]
fn native_reference_budget() {
    let rules = rules();
    let mut req = cat();
    req.references = photos(17);
    req.guidance = Some(2.0);
    req.negative_prompt = Some("plain background".into());
    let plan = model_plan(&req, &rules, true).unwrap();
    let ids = super::request::prompt_ids(&rules.tokenizer, "plain background", false).unwrap();
    assert_eq!(plan.negative_ids, Some(ids));
    assert_eq!(plan.overflow, Some("guidance"));
    let mut capped = rules.clone();
    capped.opts.output_pixels = 256 * 256;
    let err = model_plan(&req, &capped, true).unwrap_err().to_string();
    assert!(err.contains("output 512x512"), "{err}");
    assert!(model_plan(&req, &capped, false).is_ok());
    (req.guidance, req.negative_prompt) = (Some(1.0), None);
    let single = model_plan(&req, &rules, true).unwrap();
    assert!(single.negative_ids.is_none());
}

#[test]
fn caption_writer_picks_status() {
    let words = "word ".repeat(2100);
    let tokenizer = Hf::from_json(TOKENIZER.as_bytes()).unwrap();
    for (magic, status) in [(false, 400), (true, 500)] {
        let err = caption_ids(&tokenizer, &[("ok", false, false), (&words, true, magic)]);
        let err = err.unwrap_err();
        assert!(err.to_string().contains("prompt[1]"), "{err}");
        assert_eq!(failure(&err).status, status);
    }
}

#[test]
fn grid_and_work() {
    let mut r = rules();
    let exact_grid = Some(true);
    let mut req = ImageRequest {
        references: vec![png_claiming(1025, 1024)],
        extras: knobs(Extras {
            exact_grid,
            ..Default::default()
        }),
        ..cat()
    };
    let p = check(&req, &r).unwrap();
    assert_eq!(p.size, (1024, 1024));
    assert!(!p.fitted);
    r.max_img = 512 * 512 / 256;
    assert!(check(&req, &r).is_err());
    req.references = vec![png_claiming(1055, 256)];
    assert_eq!(check(&req, &r).unwrap().size, (1024, 256));
    req.references = photos(16);
    req.mask = photos(1).pop();
    let short = check(&req, &r).unwrap();
    req.prompt = "a ".repeat(1200);
    assert!(check(&req, &r).unwrap().units > short.units);
    req.guidance = Some(0.0);
    let err = check(&req, &r).unwrap_err().to_string();
    assert!(err.contains("without the prompt"), "{err}");
    (req.references, req.mask, req.size) = (Vec::new(), None, Some((512, 512)));
    let bare = check(&req, &r).unwrap();
    req.negative_prompt = Some(req.prompt.clone());
    assert!(check(&req, &r).unwrap().units > bare.units);
}

#[test]
fn sampler_boundaries() {
    let (mu, alpha) = (Some(1e308), Some(1e308));
    let mut req = cat();
    req.extras = knobs(Extras {
        mu,
        alpha,
        ..Default::default()
    });
    assert!(check(&req, &rules()).is_err());
    let times = |times| {
        knobs(Extras {
            times: Some(times),
            ..Default::default()
        })
    };
    for bad in [vec![0.], vec![1., 0.], vec![0., 1.1]] {
        req.extras = times(bad);
        assert!(check(&req, &rules()).is_err());
    }
    (req.extras, req.guidance) = (times(vec![0., 0.3, 1.]), Some(1e6));
    let p = check(&req, &rules()).unwrap();
    assert_eq!((p.steps, p.sched.at(1, p.steps), p.guidance), (2, 0.3, 1e6));
}

/// Bad flags stop every Magic Prompt mode, Auto too.
#[test]
fn options_checked() {
    let cases: [(&str, Setting); 6] = [
        ("--guidance must be finite", |o| o.guidance = f32::NAN),
        ("prompt-dtype `int4`", |o| o.magic_dtype = "int4".into()),
        ("head-dtype `x`", |o| o.magic_head_dtype = "x".into()),
        ("--magic-prompt-slots", |o| o.magic_slots = 0),
        ("with --fp8-attention", |o| {
            (o.fp8_attention, o.fp8_attention_steps) = (true, Some(3))
        }),
        ("lookahead needs", |o| {
            (o.magic_lookahead, o.magic_mode) = (2, magic_test::remote())
        }),
    ];
    for (want, change) in cases {
        let mut opts = IdeogramOptions::default();
        change(&mut opts);
        let err = opts.check().unwrap_err().to_string();
        assert!(err.contains(want), "{err}");
    }
    // Builds without `guided` turn the grammar off, unless asked.
    let mut opts = IdeogramOptions::default();
    assert!(opts.check().is_ok());
    opts.magic_grammar = true;
    assert_eq!(opts.check().is_ok(), cfg!(feature = "guided"));
}

/// LoRA defaults apply in order when a LoRA renders.
#[test]
fn lora_defaults() {
    use super::pipeline::adapters::Defaults;
    use tessera_overlay::OverlaySpec;
    let tuned = Defaults {
        steps: Some(40),
        ..Defaults::RECOMMENDED
    };
    assert_eq!(Defaults::parse("recommended, steps=40"), Ok(Some(tuned)));
    assert_eq!(Defaults::parse("off"), Ok(None));
    for bad in ["", "steps=0", "guidance=inf", "snapback=yes"] {
        assert!(Defaults::parse(bad).is_err(), "{bad}");
    }
    let off = serde_json::from_value(serde_json::json!({"name": "a", "scale": 0.0})).unwrap();
    assert!(!Defaults::renders(&[off], &[OverlaySpec::new("a", 0.)]));
    assert!(Defaults::renders(&[], &[OverlaySpec::new("a", 0.5)]));
}

#[test]
fn expand_without_output() {
    let mut r = rules();
    r.opts.output_pixels = 1;
    let r = Rules::new(r.opts, r.max_img, Ok(()), r.tokenizer);
    let mut req = cat();
    assert!(check(&req, &r).is_err());
    let p = super::request::server_plan(&req, &r, true).unwrap();
    assert!(p.require_magic && p.only && p.bytes.worker == 0 && p.units == 0.);
    req.guidance = Some(0.0);
    assert!(!model_plan(&req, &r, false).unwrap().use_magic);
    req.extras = magic(true);
    assert!(model_plan(&req, &r, false).is_err());
}

#[test]
fn cold_buffers() {
    let mut req = ImageRequest {
        references: vec![png_claiming(8192, 8192)],
        size: Some((256, 256)),
        ..cat()
    };
    let bytes = check(&req, &rules()).unwrap().bytes;
    assert!(bytes.decode >= 8192 * 8192 * 8);
    assert!(bytes.inputs < bytes.decode);
    req.references = vec![png_claiming(1024, 1024); 16];
    assert!(check(&req, &rules()).unwrap().bytes.worker >= 2 * 16384 * 4608 * 4);
    let mut r = rules();
    r.vae_host = [200 << 20, 270 << 20];
    req.steps = Some(1);
    req.references = vec![png_claiming(256, 256)];
    assert!(check(&req, &r).unwrap().bytes.worker >= r.vae_host[1]);
    req.references.clear();
    assert!(check(&req, &r).unwrap().bytes.worker < r.vae_host[1]);
    req.steps = Some(100);
    let peak = (64 + 2 * 36) * 137 * 4608 * 4;
    assert!(check(&req, &r).unwrap().bytes.worker >= r.vae_host[0] + peak);
}

/// Streams hold their events and pictures while they paint.
#[test]
fn streams_plan_events() {
    let mut req = cat();
    let plain = check(&req, &rules()).unwrap().bytes;
    (req.stream, req.partials) = (true, 3);
    let stream = check(&req, &rules()).unwrap().bytes;
    let p = 1 << 20;
    assert_eq!([plain.rgba, plain.wire], [4 * p, 12 * p]);
    assert_eq!([stream.rgba, stream.wire], [64 * p, 32 * p]);
}
