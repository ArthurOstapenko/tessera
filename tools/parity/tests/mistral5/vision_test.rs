#[test]
fn vision_parity_cpu_gpu() {
    tessera_parity::mistral5_vision::check();
}

#[test]
fn vision_routes_mistral5() {
    use serde_json::json;
    use std::sync::Arc;
    use tessera_routes::mocks::{MockGenerator, MockTokens, config_chat, json, loaded_as};
    use tessera_tasks::api::Tokens;
    use tessera_testkit::Scratch;

    let dir = Scratch::new("m5_vision_routes");
    let tekken = r#"{"config":{"version":"v15"},"special_tokens":[{"token_str":"[INST]"},{"token_str":"[/INST]"},{"token_str":"[MODEL_SETTINGS]"},{"token_str":"[THINK]"}]}"#;
    std::fs::write(dir.join("tekken.json"), tekken).unwrap();
    let mock = Arc::new(MockGenerator {
        vision_model: Some("mistral5"),
        ..MockGenerator::saying(&["[THINK]Ok.[/THINK]", "Square."])
    });
    let slot = loaded_as(&mock, |m| {
        m.info.context = 512;
        m.chat = Some(config_chat(&dir, "{}", ("[IMG]", "[IMG]")));
    });
    let (mst, ms) = json(&slot, "/v1/models", None);
    assert!(
        mst == 200
            && ms["data"][0]["vision"] == true
            && ms["data"][0]["vision_model"] == "mistral5"
    );
    let img_url = "data:image/png;base64,AQID";
    let req = json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":img_url}},{"type":"text","text":"Describe."}]}]});
    let (st, got) = json(&slot, "/v1/chat/completions", Some(req));
    let msg = &got["choices"][0]["message"];
    let want_prompt = r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG]Describe.[/INST]"#;
    assert_eq!(
        (st, MockTokens.decode(&mock.prompt.lock().unwrap())),
        (200, want_prompt.into())
    );
    assert_eq!(
        (
            mock.images.lock().unwrap().as_slice(),
            msg["reasoning_content"].as_str(),
            msg["content"].as_str()
        ),
        (&[vec![1u8, 2, 3]][..], Some("Ok."), Some("Square."))
    );
}
