use super::intake::{Job, Piece};
use super::pipeline::IdeogramOptions;
use super::queue::Queue;
use super::request::{Rules, caption_ids, check};
use super::safety::HiveKeys;
use std::sync::Arc;
use std::time::Duration;
use tessera_tasks::api::{ImageRequest, error_status};
use tessera_tasks::vision::RgbImage;
use tessera_tokenize::hf::Hf;

/// Words become `a`. Three added tokens stay whole.
const TOKENIZER: &str = r#"{"added_tokens": [
  {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
  {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
  {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}],
 "pre_tokenizer": {"type": "WhitespaceSplit"},
 "model": {"type": "WordLevel", "unk_token": "a",
   "vocab": {"a": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3}}}"#;

fn rules() -> Rules {
    let tokenizer = Arc::new(Hf::from_json(TOKENIZER.as_bytes()).unwrap());
    let off = Err("magic prompt is off on this server");
    Rules::new(IdeogramOptions::default(), 64 * 64, off, tokenizer)
}

/// A gray PNG header for `w` by `h`, without pixels.
fn png_claiming(w: u32, h: u32) -> Vec<u8> {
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

fn cat() -> ImageRequest {
    ImageRequest {
        prompt: "a cat".into(),
        n: 1,
        ..ImageRequest::default()
    }
}

type Change = fn(&mut ImageRequest);

fn photos(count: usize) -> Vec<Vec<u8>> {
    vec![png_claiming(512, 512); count]
}

/// Each case gets a 400 whose message says why.
#[test]
fn refuses_before_queueing() {
    let cases: [(&str, Change); 10] = [
        ("make 20 images", |r| {
            (r.n, r.batch) = (10, vec![("b".into(), vec![])])
        }),
        ("steps` must be", |r| r.steps = Some(101)),
        ("steps` must be", |r| r.steps = Some(0)),
        ("takes 17 images", |r| r.references = photos(17)),
        ("takes 17 images", |r| {
            (r.mask, r.references) = (photos(1).pop(), photos(16))
        }),
        ("32001 characters", |r| r.prompt = "x".repeat(32_001)),
        ("token `<|im_end|>`", |r| r.prompt = "a<|im_end|>b".into()),
        ("tokens, above the 2048", |r| {
            r.prompt = "word ".repeat(2100)
        }),
        ("magic prompt is off", |r| r.magic_prompt = Some(true)),
        ("20000x20000, above", |r| {
            r.references = vec![png_claiming(20_000, 20_000)]
        }),
    ];
    for (want, change) in cases {
        let mut req = cat();
        change(&mut req);
        let err = check(&req, &rules()).unwrap_err();
        assert!(err.to_string().contains(want), "{want}: {err}");
        assert_eq!(error_status(&err), 400, "{want}");
    }
    let mut fine = cat();
    (fine.steps, fine.prompt) = (Some(100), "a <think> b".into());
    assert_eq!(check(&fine, &rules()).unwrap().steps, 100);
    // A header without pixels fails before the queue.
    fine.references = photos(1);
    let job = Job::prepare(&fine, check(&fine, &rules()).unwrap(), &HiveKeys::default());
    let err = job.err().unwrap();
    assert!(error_status(&err) == 400 && err.to_string().starts_with("reference image 0"));
}

#[test]
fn big_photo_edits() {
    let photo = Some(png_claiming(4032, 3024));
    let edit = ImageRequest {
        references: vec![photo.clone().unwrap()],
        mask: photo,
        ..cat()
    };
    let plan = check(&edit, &rules()).unwrap();
    let mut piece = Piece::new("p");
    for (width, height) in [(4032, 3024), (1024, 768)] {
        let pixels = vec![0; width * height * 3];
        let im = RgbImage {
            width,
            height,
            pixels,
        };
        piece.keep(&im, Some(plan.out()), &plan);
    }
    let vae: Vec<_> = piece.refs.iter().map(|r| (r.width, r.height)).collect();
    assert_eq!(vae, [(1152, 864), (320, 256)]);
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
fn caption_writer_picks_status() {
    let words = "word ".repeat(2100);
    let tokenizer = Hf::from_json(TOKENIZER.as_bytes()).unwrap();
    for (magic, status) in [(false, 400), (true, 500)] {
        let err = caption_ids(&tokenizer, &[("ok", false, false), (&words, true, magic)]);
        let err = err.unwrap_err();
        assert!(err.to_string().contains("prompt[1]"), "{err}");
        assert_eq!(error_status(&err), status);
    }
}

/// Past the wait, at the measured rate, jobs get 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10));
    let first = queue.admit(5.0).unwrap();
    first.ran(Duration::from_secs(10));
    let second = queue.admit(5.0).unwrap();
    let busy = queue.admit(1.0).err().unwrap();
    assert!(busy.to_string().contains("about 20 s of work"), "{busy}");
    drop((first, second));
    assert!(queue.admit(1.0).is_ok());
}
