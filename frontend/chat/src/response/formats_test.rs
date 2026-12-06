use super::formats::pick;
use crate::Template;
use std::collections::BTreeSet;
use std::path::Path;

#[test]
fn picks_builtin_format() {
    let cases = [
        ("{{ '<|content_invoke_tool_json|>' }}", Some("inkling2")),
        ("{{ '<|tool_call>call:' + name }}", Some("gemma4")),
        ("{{ '<｜tool▁call▁begin｜>' + name }}", Some("deepseek")),
        ("{{ '<|tool_call|>' }}", Some("granite")),
        ("{{ '<tool_call>\\n<function=' + name }}", Some("qwen35")),
        ("{{ '<tool_call>' + name }}<arg_key>", Some("glm53")),
        ("{{ '<tool_call>[' }}", Some("smollm2")),
        ("{{ '<tool_call>\\n{\"name\": ' }}", Some("qwen3")),
        (
            "{{ '<tool_call:opensource><arg_key:opensource>' }}",
            Some("hy4"),
        ),
        (
            "{{ '<|open|>call tool=\"' + name + '<|open|>argument key=\"' }}",
            Some("kimi_k31"),
        ),
        ("no tools", None),
    ];
    let mut tested = BTreeSet::new();
    for (source, want) in cases {
        let chat = Template::new(source.into()).unwrap();
        let got = pick(&chat).unwrap().map(|(name, _)| name);
        assert_eq!(got, want, "{source}");
        if let Some(name) = want {
            tested.insert(name);
        }
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("formats");
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            assert!(
                tested.contains(stem),
                "format {stem} missing from pick test"
            );
        }
    }
}
