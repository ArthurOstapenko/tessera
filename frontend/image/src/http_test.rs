use super::http::{Refused, Served, edits, failure, generations, parse_json_edit};
use super::ideogram::safety::verdict;
use serde_json::{Value, json};
use tessera_http::{Body, Request, Response};
use tessera_tasks::Error;
use tessera_tasks::api::{
    GenerateImage, Image, ImageRequest, Painted, ReservedImages, Shown, Sizes, Started,
};

const SIZES: Sizes = Sizes {
    step: 16,
    largest: 1024,
    default: 1024,
    rectangular: true,
};

fn edit(body: Value) -> Result<ImageRequest, String> {
    let bytes = body.to_string().into_bytes();
    let parsed = parse_json_edit(&bytes, SIZES).map(|(req, _, _)| req);
    parsed.map_err(|r: Response| match r.body {
        Body::Full { bytes, .. } => {
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            v["error"]["message"].as_str().unwrap().to_string()
        }
        _ => panic!("JSON error body"),
    })
}

#[test]
fn json_edit_batches() {
    let (a, b) = ("data:image/png;base64,AAAA", "data:image/png;base64,AQID");
    let req = edit(
        json!({"prompt": ["one", "two", "three"], "steps": 4,
        "loras": [{"name":"ink"},{"name":"grain","scale":-0.25}], "lora_mode":"cached", "negative_prompt":"haze", "guidance_scale":2.5,
        "images": [[{"image_url": a}], [], [b, {"image_url": a}]]}),
    )
    .unwrap();
    assert_eq!(req.steps, Some(4));
    let (mode, loras) = (&req.extras["lora_mode"], &req.extras["loras"]);
    assert_eq!(*mode, "cached");
    assert_eq!([&loras[0]["scale"], &loras[1]["scale"]], [1., -0.25]);
    let got = (req.negative_prompt.as_deref(), req.guidance);
    assert_eq!(got, (Some("haze"), Some(2.5)));
    assert_eq!(req.prompt, "one");
    assert_eq!(req.references, [vec![0, 0, 0]]);
    let batch = vec![
        ("two".to_string(), vec![]),
        ("three".to_string(), vec![vec![1, 2, 3], vec![0, 0, 0]]),
    ];
    assert_eq!(req.batch, batch);
    let one = edit(json!({"prompt": "p", "images": [{"image_url": a}], "aspect_ratio": "16x9"}));
    let one = one.unwrap();
    assert!(one.batch.is_empty() && one.references.len() == 1);
    assert_eq!(one.size, Some((1360, 768)));
    let refused = [
        (
            json!({"prompt": "p", "images": [{"file_id": "file-1"}]}),
            "Files API",
        ),
        (
            json!({"prompt": "p", "image": {"file_id": "f", "image_url": a}}),
            "exactly one",
        ),
        (
            json!({"prompt": ["p", "q"], "images": [a, b]}),
            "one image list per prompt",
        ),
        (
            json!({"prompt": ["p", "q"], "images": [[], []]}),
            "at least one",
        ),
        (json!({"prompt": [], "images": [[]]}), "list is empty"),
        (
            json!({"prompt": "p", "image": a, "aspect_ratio": "7:1"}),
            "1:6 and 6:1",
        ),
        (
            json!({"prompt": "p", "image": a, "size": "512x512", "aspect_ratio": "1:1"}),
            "not both",
        ),
    ];
    for (body, want) in refused {
        let err = edit(body.clone()).unwrap_err();
        assert!(err.contains(want), "{body}: {err}");
    }
}

/// Paints one black pixel, captioned with the prompt it read.
struct Pixel;

impl GenerateImage for Pixel {
    fn sizes(&self) -> Sizes {
        SIZES
    }

    fn generate(&self, _: &str, _: usize, _: u64, _: [usize; 2]) -> Result<Vec<Image>, Error> {
        unreachable!("edits paint rectangles")
    }

    fn takes_requests(&self) -> bool {
        true
    }

    fn supports_edits(&self) -> bool {
        true
    }

    fn start(&self, _: &ImageRequest) -> Result<Box<dyn Started>, Error> {
        Ok(Box::new(Pixel))
    }

    fn generate_painted(&self, req: &ImageRequest) -> Result<Vec<Painted>, Error> {
        let rgba = vec![0, 0, 0, 255];
        let mut painted = Painted::from(Image {
            width: 1,
            height: 1,
            rgba,
        });
        (painted.info).insert("revised_prompt".into(), req.prompt.clone().into());
        Ok(vec![painted])
    }
}

fn json_of(resp: Response) -> (u16, Value) {
    let Body::Full { bytes, .. } = resp.body else {
        panic!("JSON body")
    };
    (resp.status, serde_json::from_slice(&bytes).unwrap())
}

/// Failures carry OpenAI error types and string codes.
#[test]
fn failures_name_codes() {
    let moderated = verdict("prompt", "input", vec![("hate".into(), 3.0)]).unwrap_err();
    let busy = Refused::new(429, "rate_limit_exceeded", "busy");
    let mut got = String::new();
    let hive = Refused::new(503, "upstream_error", "Hive");
    for e in [moderated, hive.into(), busy.into()] {
        let (status, body) = json_of(failure(&e));
        got += &format!(
            "{status} {} {} ",
            body["error"]["type"], body["error"]["code"]
        );
    }
    let want = concat!(
        r#"400 "image_generation_user_error" "moderation_blocked" "#,
        r#"503 "service_unavailable_error" "upstream_error" "#,
        r#"429 "rate_limit_error" "rate_limit_exceeded" "#,
    );
    assert_eq!(got, want);
    let generated = generations(&Pixel, br#"{"prompt": "p", "steps": 3}"#, &SERVED);
    assert_eq!(generated.status, 200);
    // Caption objects read as compact JSON text, keys in order.
    let body = r#"{"prompt": {"z": "ї\n", "a": [1, 2.5, {"k": null}]}}"#;
    let (_, got) = json_of(generations(&Pixel, body.as_bytes(), &SERVED));
    let want = r#"{"z":"ї\n","a":[1,2.5,{"k":null}]}"#;
    assert_eq!(got["data"][0]["revised_prompt"], want);
}

const SERVED: Served = Served {
    name: "ideogram",
    strict: true,
    created: 0,
};

fn post(content_type: &str, body: Vec<u8>, strict: bool) -> (u16, Value) {
    let headers = vec![("content-type".into(), content_type.into())];
    let (method, path, query) = ("POST".into(), "/v1/images/edits".into(), String::new());
    let req = Request {
        method,
        path,
        query,
        headers,
        body,
        ..Request::default()
    };
    json_of(edits(&Pixel, &req, &Served { strict, ..SERVED }))
}

#[test]
fn edit_fields() {
    let image = json!("data:image/png;base64,AAAA");
    let cases = [
        ("partial_images", json!(4), false, 400),
        ("background", json!("transparent"), false, 400),
        ("output_format", json!("gif"), false, 400),
        ("output_compression", json!(99), false, 400),
        ("model", json!("dall-e-2"), false, 404),
        ("unheard", json!(1), true, 400),
        ("quality", json!("high"), true, 400),
        ("n", json!(11), false, 400),
        ("seed", json!(-2), false, 400),
        ("times", json!([0, 1e39]), false, 400),
        ("loras", json!([{"name": "x", "scale": 1e39}]), false, 400),
    ];
    for (key, value, strict, status) in cases {
        let mut body = json!({"prompt": "p", "image": image});
        body[key] = value;
        let got = post("application/json", body.to_string().into_bytes(), strict);
        let param = got.1["error"]["param"].as_str();
        assert_eq!((got.0, param), (status, Some(key)));
    }
    let neutral = json!({"prompt": "p", "images": [image], "model": "ideogram", "unheard": 1,
        "stream": false, "background": "opaque", "output_format": "png", "quality": "high", "seed": -1});
    let neutral = post("application/json", neutral.to_string().into_bytes(), false);
    let shape = ["output_format", "size", "background"].map(|k| neutral.1[k].clone());
    let want = [json!("png"), json!("1x1"), json!("opaque")];
    assert_eq!((neutral.0, shape), (200, want));
    let form = |fields: &[(&str, &str)]| {
        let mut body = String::new();
        for (name, value) in fields {
            let head = format!("Content-Disposition: form-data; name=\"{name}\"");
            body += &format!("--b\r\n{head}\r\n\r\n{value}\r\n");
        }
        post(
            "multipart/form-data; boundary=b",
            (body + "--b--\r\n").into(),
            true,
        )
    };
    let edit = [("prompt", " p\n"), ("image[]", "png")];
    let fields = [edit[0], edit[1], ("moderation", "low"), ("image", "png")];
    let fine = form(&[&fields[..], &[("output_format", "jpeg")]].concat());
    let b64 = fine.1["data"][0]["b64_json"].as_str();
    assert!(b64.is_some_and(|b| b.starts_with("/9j/")));
    let prompt = fine.1["data"][0]["revised_prompt"].as_str();
    assert_eq!((fine.0, prompt), (200, Some(" p\n")));
    for (key, value, status) in [
        ("partial_images", "4", 400),
        ("model", "gpt-image-1", 404),
        ("unheard", "1", 400),
        ("prompt", "q", 400),
        ("guidance_scale", "2", 400),
        ("image[1]", "png", 400),
        ("mask", "", 400),
    ] {
        let got = form(&[edit[0], edit[1], ("guidance", "1"), (key, value)]);
        let param = got.1["error"]["param"].as_str();
        assert_eq!((got.0, param), (status, Some(key)));
    }
}

/// Shows picture 1's partial before picture 0 finishes.
impl Started for Pixel {
    fn run(
        self: Box<Self>,
        mut shown: Box<dyn FnMut(Shown) + Send>,
    ) -> Result<ReservedImages, Error> {
        let one = Pixel.generate_painted(&ImageRequest::default())?.remove(0);
        let image = one.image.clone();
        shown(Shown::Partial {
            of: 1,
            index: 0,
            image: image.clone(),
        });
        shown(Shown::Partial {
            of: 0,
            index: 0,
            image,
        });
        shown(Shown::Final {
            of: 0,
            painted: Box::new(one.clone()),
        });
        Ok((vec![one.clone(), one], Box::new(())))
    }
}

/// Events keep answer order: a picture's partials, then its end.
#[test]
fn streams_in_order() {
    let body = br#"{"prompt": "p", "stream": true, "partial_images": 1, "output_format": "webp"}"#;
    let Body::Events(events) = generations(&Pixel, body, &SERVED).body else {
        panic!("an event stream");
    };
    let (mut kinds, mut fields) = (Vec::new(), Vec::new());
    for event in events.iter() {
        let (kind, data) = event.split_once("\ndata: ").unwrap();
        let data: Value = serde_json::from_str(data).unwrap();
        kinds.push(kind.to_string());
        fields.push((
            data["sequence_number"].clone(),
            data["output_format"].clone(),
        ));
    }
    let [p, c] = ["partial_image", "completed"].map(|k| format!("event: image_generation.{k}"));
    assert_eq!(kinds, [&p, &c, &p, &c].map(String::as_str));
    assert_eq!(fields[3], (json!(3), json!("webp")));
}

/// Seeds span `u64`, and -1 asks for a fresh one.
#[test]
fn seeds_and_formats() {
    use crate::fields::{format_named, seed, seed_text};
    assert_eq!(seed_text(" 18446744073709551615"), Ok(u64::MAX));
    assert!(seed_text("-1").is_ok_and(|s| s < 1 << 32) && seed_text("-2").is_err());
    for wrong in [json!(-2), json!(1.5), json!("7")] {
        assert!(seed(Some(&wrong)).unwrap_err().contains("or -1"));
    }
    let lossless = format_named("webp", 99).unwrap_err();
    assert_eq!(lossless.1, "output_compression");
}
