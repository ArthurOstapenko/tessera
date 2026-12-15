use super::remote::{i2i_messages, t2i_messages};
use super::{Ask, HostedMagicPrompt, Preset, encode_jpeg};
use serde_json::{Value, json};
use std::sync::mpsc;
use tessera_engine::codec::synthetic_rgb;

#[test]
fn hosted_prompt_messages() {
    let t2i = t2i_messages("a cat", "3:2").unwrap();
    let system = t2i[0]["content"].as_str().unwrap();
    assert!(system.starts_with("You convert a natural-language user idea"));
    assert!(system.ends_with("`on a transparent background`."));
    let user = "TARGET IMAGE ASPECT RATIO: 3:2 (width:height).\nUser idea: a cat";
    assert_eq!(t2i[1]["content"], user);
    let jpeg = encode_jpeg(&synthetic_rgb(70, 10, 3)).unwrap();
    let i2i = i2i_messages("make it red", &[jpeg], &[(70, 10)]).unwrap();
    let system = i2i[0]["content"].as_str().unwrap();
    assert!(system.starts_with("You are a meticulous"));
    let parts = i2i[1]["content"].as_array().unwrap();
    let text = "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 7:1\n\nUSER PROMPT:\nmake it red";
    assert_eq!(parts[1]["text"], text);
    let url = parts[0]["image_url"]["url"].as_str().unwrap();
    let b64 = url.strip_prefix("data:image/jpeg;base64,").unwrap();
    let jpeg = tessera_http::base64_decode(b64).unwrap();
    assert_eq!(jpeg, encode_jpeg(&synthetic_rgb(70, 10, 3)).unwrap());
}

type Seen = mpsc::Receiver<(Option<String>, Value)>;

/// A loopback chat server answering `reply`, with each request seen.
pub(crate) fn chat_server(status: u16, reply: Value) -> (String, Seen) {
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
            let mut answer = tessera_http::Response::json(status, &reply);
            answer.headers.push(("Retry-After", "7".into()));
            answer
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
        ..Ask::default()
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
    let verify = |s: &str| match crate::ideogram::verifier::CaptionVerifier.verify_raw(s) {
        issues if issues.is_empty() => Ok(()),
        issues => Err(super::Fault::Answer(issues.join(", "))),
    };
    let caption = kept.expand(&ask("1:1"), &verify).unwrap().caption;
    assert!(caption.contains(r#""type":"obj","bbox":[1,2,3,4],"desc":"d""#));
    let invalid = content.replace(r#""type":"obj""#, r#""type":"box""#);
    assert!(super::hosted_caption(&invalid, true, &verify).is_err());
    let (_, body) = seen.recv().unwrap();
    assert_eq!(body["model"], "anthropic/claude-opus-5.5");
    assert!(body.get("response_format").is_none());
    let (url, _seen) = chat_server(429, json!({"error": {"message": "credits"}}));
    let hosted = HostedMagicPrompt::at(&url, claude, "k".into(), true);
    let err = hosted.expand(&ask("1:1"), &|_| Ok(())).unwrap_err();
    let busy = crate::http::failure(&err);
    assert_eq!(
        (busy.status, err.to_string()),
        (503, "OpenRouter returned 429".into())
    );
    assert_eq!(busy.headers, [("Retry-After", "7".to_string())]);
}
