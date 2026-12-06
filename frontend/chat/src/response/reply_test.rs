use super::reply::{Blocks, Hit, Mode, Turns};

fn walk(hits: &[Hit]) -> Vec<Mode> {
    let mut turns = Blocks::default();
    let mut mode = Mode::Text;
    let mut seen = Vec::new();
    for &hit in hits {
        mode = turns.next(mode, hit);
        seen.push(mode);
    }
    seen
}

#[test]
fn blocks_turns() {
    use Hit::*;
    use Mode::{Calls as InCalls, Closed, Text, Thinking as Think, ToolCall as Call};
    let hits = [
        Thinking, End, ToolCall, End, Calls, ToolCall, End, ToolCall, End, End,
    ];
    let want = [
        Think, Text, Call, Text, InCalls, Call, InCalls, Call, InCalls, Text,
    ];
    assert_eq!(walk(&hits), want);
    assert_eq!(
        walk(&[Calls, ToolCall, Close, End]),
        [InCalls, Call, Closed, Closed]
    );
    assert_eq!(
        walk(&[Content, End, Thinking]),
        [Mode::Content, Text, Think]
    );
}

#[test]
fn split_stop_precedence() {
    use super::json::ObjScan;
    use super::{ResponseEvent, ResponseParser};

    let spec = serde_json::json!({
        "stop": ["ABCD"],
        "fields": {
            "content": { "close": "BC" },
            "tool_calls": {
                "outer": ["<T>", "AB"],
                "open": "<C>",
                "close": "</C>",
                "content": "json"
            }
        }
    });
    let parser = ResponseParser::compile(serde_json::from_value(spec).unwrap()).unwrap();
    let run = |chunks: &[&str]| {
        let mut s = parser.stream(true, false);
        let mut out = Vec::new();
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        out.into_iter()
            .filter_map(|e| match e {
                ResponseEvent::Content(t) => Some(t),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(run(&["answerABC", "D"]), "answer");
    assert_eq!(run(&["<T>AB", "CDleak"]), "");

    let rev = serde_json::json!({
        "stop": ["BC"],
        "fields": {
            "content": { "open": "<R>", "close": "ABCD" },
            "tool_calls": {
                "outer": ["<T>", "ABCD"],
                "open": "<C>",
                "close": "ABCD",
                "content": "json"
            }
        }
    });
    let rev_p = ResponseParser::compile(serde_json::from_value(rev).unwrap()).unwrap();
    let run_rev = |chunks: &[&str]| {
        let mut s = rev_p.stream(true, false);
        let mut out = Vec::new();
        for c in chunks {
            s.push(c, &mut out);
        }
        s.finish(&mut out);
        out.into_iter()
            .filter_map(|e| match e {
                ResponseEvent::Content(t) => Some(t),
                _ => None,
            })
            .collect::<String>()
    };
    assert_eq!(run_rev(&["<T>ABC", "Dtail"]), "tail");
    assert_eq!(run_rev(&["<R>hiABC", "Dtail"]), "hitail");

    let mut live = rev_p.stream(true, false);
    let mut live_out = Vec::new();
    live.push(
        "<C>{\"name\":\"f\",\"arguments\":{\"a\":1}}ABCDtail",
        &mut live_out,
    );
    assert!(
        live_out
            .iter()
            .any(|e| matches!(e, ResponseEvent::ToolCallEnd))
    );
    assert!(
        live_out
            .iter()
            .any(|e| matches!(e, ResponseEvent::Content(t) if t == "tail"))
    );

    let pat = serde_json::json!({
        "stop": ["STOP"],
        "fields": { "content": { "open_pattern": "<R name=[a-zA-Z]+>", "close": "</R>" } }
    });
    let pat_p = ResponseParser::compile(serde_json::from_value(pat).unwrap()).unwrap();
    assert_eq!(
        pat_p
            .parse("<R name=123>beforeSTOPafter</R>tail", false, false)
            .content,
        "<R name=123>before"
    );
    assert_eq!(
        pat_p
            .parse("<R name=aSTOPb>after</R>tail", false, false)
            .content,
        "<R name=a"
    );

    for (raw, want) in [
        ("{\"a\":[1,{\"b\":\"}]\"}]}", true),
        ("[{\"a\":1}]", true),
        ("\"hello[EOS]world\"", true),
        ("{\"outer\":[}", false),
        ("{}x}", false),
    ] {
        let mut scan = ObjScan::default();
        scan.feed(raw);
        assert_eq!(scan.done(), want, "{raw}");
    }
}
