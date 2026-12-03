use crate::mocks::{MockGenerator, call, json, loaded_glm53};
use crate::start::Options;
use crate::task::generate::{config_with_vision, open_towers};
use crate::task::{Pick, flags_of, pick};
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle::DecoderVision;
use tessera_engine::Settings;
use tessera_tasks::api::Finish;

#[test]
fn glm53_vision_chat() {
    let mock = |pieces: &[&str], finish| {
        Arc::new(MockGenerator {
            pieces: pieces.iter().map(|&s| s.into()).collect(),
            vision_model: Some("glm53v"),
            finish,
            ..MockGenerator::default()
        })
    };
    let slot = loaded_glm53(&mock(&["Red square, ", "blue circle."], None));
    let img_url = "data:image/png;base64,AQID";
    let msg = |extras: serde_json::Value| {
        json!({"model": "m", "chat_template_kwargs": extras, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": "List the shapes."}
        ]}]})
    };
    let check_direct = |req: serde_json::Value| {
        let (st, got) = json(&slot, "/v1/chat/completions", Some(req));
        let m = &got["choices"][0]["message"];
        assert_eq!(
            (st, &m["content"]),
            (200, &json!("Red square, blue circle."))
        );
        assert!(m.get("reasoning_content").is_none());
        assert!(got["usage"].get("completion_tokens_details").is_none());
    };
    // Multimodal reasoning_effort=low closes <think> for whole and SSE content.
    let low_req = msg(json!({"reasoning_effort": "low"}));
    check_direct(low_req.clone());
    let mut low_sse = low_req;
    low_sse["stream"] = json!(true);
    let (s_status, sse) = call(&slot, "/v1/chat/completions", Some(low_sse));
    assert_eq!(s_status, 200);
    assert!(
        sse.contains("\"content\":\"Red square, \"")
            && sse.contains("\"content\":\"blue circle.\"")
            && !sse.contains("reasoning_content")
    );

    // Explicit enable_thinking=true without </think> recovers content on clean stop.
    let forced = msg(json!({"enable_thinking": true, "reasoning_effort": "low"}));
    check_direct(forced.clone());

    // Length truncation mid-thought keeps reasoning_content instead of promoting.
    let cut = loaded_glm53(&mock(&["Checking shapes..."], Some(Finish::Length)));
    let (c_st, cut_got) = json(&cut, "/v1/chat/completions", Some(forced));
    let c0 = &cut_got["choices"][0];
    assert_eq!(
        (c_st, &c0["finish_reason"], &c0["message"]["content"]),
        (200, &json!("length"), &json!(""))
    );
    assert_eq!(c0["message"]["reasoning_content"], "Checking shapes...");

    // Text-only GLM-5.3 still starts in thinking and splits </think> normally.
    let tslot = loaded_glm53(&mock(&["2+2=4", "</think>4"], None));
    let treq = json!({"model": "m", "chat_template_kwargs": {"reasoning_effort": "low"}, "messages": [{"role": "user", "content": "2+2?"}]});
    let (t_st, t_got) = json(&tslot, "/v1/chat/completions", Some(treq));
    let tm = &t_got["choices"][0]["message"];
    assert_eq!(
        (t_st, &tm["reasoning_content"], &tm["content"]),
        (200, &json!("2+2=4"), &json!("4"))
    );
}

#[test]
fn vision_path_spec_flags() {
    let mut o = Options::default();
    o.flag("--vision-path", "/models/vis.safetensors".into())
        .unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "/models/draft".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft"]));
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--draft", "--mtp"]));

    let mut mtp = Options::default();
    mtp.flag("--vision-path", "/models/vis.safetensors".into())
        .unwrap();
    mtp.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&mtp).map(|e| e.pick), Ok(Pick::Given(f)) if f == ["--mtp"]));

    // Explicit `--vision-path` overrides `TESSERA_VISION_PATH`.
    let env = Settings {
        vision_path: Some("/env/vis.safetensors".into()),
        ..Settings::default()
    };
    let (def_o, def_s) = (Options::default(), Settings::default());
    assert_eq!(
        config_with_vision(&o, &env).vision_path(),
        Some(Path::new("/models/vis.safetensors"))
    );
    assert_eq!(
        config_with_vision(&def_o, &env).vision_path(),
        Some(Path::new("/env/vis.safetensors"))
    );
    assert_eq!(config_with_vision(&def_o, &def_s).vision_path(), None);
    assert_eq!(
        flags_of("generate")
            .iter()
            .filter(|f| f.name == "--vision-path")
            .count(),
        1
    );

    // Follower ranks skip opening VisionTower.
    let mut follower = Options::default();
    follower.flag("--rank", "1".into()).unwrap();
    let vis = DecoderVision {
        kind: "glm53",
        dir: "/nonexistent".into(),
        vision_path: Some("/nonexistent/vision.safetensors".into()),
        manifest: None,
        json: "{}".into(),
        pos_grid: 0,
        min_pixels: 0,
        max_pixels: 0,
        image_token: 0,
        max_merged: 0,
    };
    let r = open_towers(&follower, Some(vis), None, &def_s).unwrap();
    assert!(r.0.is_none());
}
