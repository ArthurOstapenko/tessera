use super::pattern::TagDelims;
use serde_json::Value;

#[test]
fn tag_inline_flags() {
    let base = r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>";
    assert!(TagDelims::from_pattern(&format!("(?s){base}")).is_some());
    for raw in [
        include_str!("../../formats/qwen35.json"),
        include_str!("../../formats/glm53.json"),
    ] {
        let v: Value = serde_json::from_str(raw).unwrap();
        let pat = v["fields"]["tool_calls"]["content_args"]["pattern"]
            .as_str()
            .unwrap();
        let compiled = if pat.starts_with("(?") {
            pat.to_string()
        } else {
            format!("(?s){pat}")
        };
        assert!(TagDelims::from_pattern(&compiled).is_some(), "{compiled}");
    }
    for prefix in ["(?is)", "(?i)", "(?-s)", "(?U)", "(?x)", "(?m)", "(?s)(?i)"] {
        let pat = format!("{prefix}{base}");
        assert!(TagDelims::from_pattern(&pat).is_none(), "{pat}");
    }
    assert!(
        TagDelims::from_pattern(r"(?s)<parameter=(?P<key>(?i)[^>]+)>(?P<value>.*?)</parameter>")
            .is_none()
    );
}

#[test]
fn tag_capture_allowlist() {
    let allowed = [
        r"(?s)<parameter=(?P<key>[^>\n]+)>\n?(?P<value>.*?)\n?</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>",
        r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s*<arg_value>(?P<value>[\s\S]*?)</arg_value>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)(?:</parameter>|STOP)",
    ];
    for pat in allowed {
        assert!(TagDelims::from_pattern(pat).is_some(), "{pat}");
    }
    let rejected = [
        r#"(?s)<parameter=(?P<key>[^>]+)>(?P<value>"[^"]*")</parameter>"#,
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.+?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>[^<]+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>\w+)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>[\s\S]*)</parameter>",
        r"<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>\w+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>\s]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^<]+)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)</key>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>\s*(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>.+?)>(?P<value>.*?)</parameter>",
        r"(?s)<parameter=(?P<key>[\s\S]+?)>(?P<value>.*?)</parameter>",
        r"(?s)<k=(?P<key>[^>]+)>\s*<v>(?P<value>.*?)</v>",
        r"<arg_key>(?P<key>[\s\S]*?)</arg_key>\s* <arg_value>(?P<value>[\s\S]*?)</arg_value>",
        r"(?s)<parameter=(?P<key>[^>]+)>(?P<value>.*?)</parameter>|STOP",
        r"(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)\n</parameter>",
        r"(?s)<parameter=(?P<key>[^>]+)>\n?(?P<value>.*?)(?:\n</parameter>|\n</p>)",
    ];
    for pat in rejected {
        assert!(TagDelims::from_pattern(pat).is_none(), "{pat}");
    }
}
