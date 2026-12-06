use serde_json::json;
use tessera_bundle::Overrides;
use tessera_tasks::api::{SamplingDefaults, SamplingSource};
use tessera_testkit::Scratch;

#[test]
fn default_sources() {
    use SamplingSource::{Auto, Greedy, Model};
    let dir = Scratch::new("sampling-source");
    let path = dir.join("generation_config.json");
    let checkpoint = dir.join("weights.gguf");
    std::fs::write(&checkpoint, []).unwrap();
    let empty = SamplingDefaults::default();
    let over = Overrides::default();
    let read = |mode: SamplingSource, cfg: &Overrides| {
        mode.read(&checkpoint, cfg, |msg| panic!("unexpected warning: {msg}"))
    };
    assert_eq!(read(Auto, &over), Ok(empty));
    assert!(
        read(Model, &over)
            .unwrap_err()
            .contains("generation_config.json")
    );
    let mut recipe = Overrides::default();
    recipe.set("generation_config.json", "top_p", json!(0.8));
    let filters = SamplingDefaults {
        temperature: Some(1.0),
        top_p: Some(0.8),
        ..empty
    };
    for mode in [Auto, Model] {
        assert_eq!(read(mode, &recipe), Ok(filters));
    }
    std::fs::write(
        &path,
        r#"{"do_sample":true,"temperature":0.6,"top_p":1,"think_temperature":0.9,"top_k":-1}"#,
    )
    .unwrap();
    let want = SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_k: Some(-1),
        ..filters
    };
    assert_eq!(Auto.read(&dir, &recipe, |_| unreachable!()), Ok(want));
    assert_eq!(read(Greedy, &over), Ok(empty));
    std::fs::write(
        &path,
        r#"{"do_sample":false,"temperature":0.6,"think_temperature":0.9,"top_k":-1}"#,
    )
    .unwrap();
    assert_eq!(read(Model, &recipe), Ok(want));
    assert_eq!(
        read(Auto, &recipe),
        Ok(SamplingDefaults {
            temperature: Some(0.0),
            think_temperature: None,
            ..want
        })
    );
    for (text, auto) in [
        (
            r#"{"eos_token_id":[1,2],"presence_penalty":1.0,"thinking_presence_penalty":1.0}"#,
            empty,
        ),
        (
            r#"{"do_sample":true}"#,
            SamplingDefaults {
                temperature: Some(1.0),
                ..empty
            },
        ),
        (r#"{"top_p":0.8}"#, filters),
    ] {
        std::fs::write(&path, text).unwrap();
        assert_eq!(read(Auto, &over), Ok(auto));
        assert_eq!(read(Model, &over).unwrap().temperature, Some(1.0));
    }
}

#[test]
fn invalid_defaults() {
    let dir = Scratch::new("sampling-invalid");
    let file = dir.join("generation_config.json");
    let mut cfg = Overrides::default();
    cfg.set("generation_config.json", "top_k", json!(20));
    for text in [
        "{",
        "[]",
        "null",
        r#"{"temperature":"hot"}"#,
        r#"{"top_p":1.5}"#,
        r#"{"think_temperature":-1}"#,
    ] {
        std::fs::write(&file, text).unwrap();
        let mut warning = String::new();
        let values = SamplingSource::Auto
            .read(&dir, &cfg, |why| warning.push_str(why))
            .unwrap();
        assert_eq!(values, SamplingDefaults::default());
        assert!(warning.contains(file.to_str().unwrap()) && warning.contains("greedy"));
        assert!(
            SamplingSource::Model
                .read(&dir, &cfg, |_| unreachable!())
                .unwrap_err()
                .contains("generation_config.json")
        );
        assert_eq!(
            SamplingSource::Greedy.read(&dir, &cfg, |_| unreachable!()),
            Ok(values)
        );
    }
}
