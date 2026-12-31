use super::mcp::{Servers, answer};
use serde_json::{Value, json};

pub(crate) fn ask(servers: &mut Servers, message: Value) -> Value {
    answer(servers, &message.to_string()).unwrap_or_default()
}

/// The handshake, the tool list and refusals.
#[test]
fn answers_the_protocol() {
    let mut servers = Servers::default();
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26"}});
    let reply = ask(&mut servers, init);
    assert_eq!(reply["result"]["protocolVersion"], "2025-03-26");
    let note = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
    assert_eq!(answer(&mut servers, &note.to_string()), None);
    let bad = answer(&mut servers, "{").unwrap_or_default();
    assert_eq!(bad["error"]["code"], -32700);

    let list = ask(
        &mut servers,
        json!([note, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]),
    );
    let tools = list[0]["result"]["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    let want = "serve check-kernels compact-memory fetch machine models recipe registries size steer-dump teleport tune ask embed image tag transcribe tune_schema tune_recipe tune_explain tune_apply tune_measure tune_quality_gate stop";
    assert_eq!(names.join(" "), want);
    assert_eq!(ask(&mut servers, json!([]))["error"]["code"], -32600);
    let tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap();
    let input = |name: &str, key: &str| tool(name)["inputSchema"]["properties"][key].clone();
    assert!(input("serve", "recipe").is_object() && input("serve", "profile").is_object());
    assert!(input("machine", "recipe").is_null());
    for (name, key) in [("serve", "flags"), ("tune", "guard"), ("tune", "flags")] {
        assert_eq!(input(name, key)["type"], "array", "{name} {key}");
    }

    // Every CLI command except `mcp` and `task` is exposed.
    let surface = crate::surface::json();
    for name in surface["commands"].as_object().unwrap().keys() {
        let hidden = matches!(name.as_str(), "mcp" | "task");
        let shown = names.contains(&name.as_str());
        assert!(
            hidden || shown,
            "CLI command `{name}` is missing from MCP tools"
        );
    }

    let mut call = |name: &str, args: Value| {
        let params = json!({"name": name, "arguments": args});
        let call = json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": params});
        ask(&mut servers, call)
    };
    let models = call("models", json!({}));
    assert_ne!(models["result"]["isError"], true);
    let text = models["result"]["structuredContent"]["text"].as_str();
    assert!(text.unwrap_or_default().contains("| Architecture |"));
    let handle = json!({"handle": "serve-1"});
    for (name, args) in [
        ("tune", json!({"target": "bogus"})),
        ("stop", handle.clone()),
    ] {
        assert_eq!(call(name, args)["result"]["isError"], true, "{name}");
    }
    assert_eq!(call("chat", handle)["error"]["code"], -32602);
    let mut said = |name, args| call(name, args)["result"]["content"][0]["text"].clone();
    let dangling = json!({"prompt": "hi", "pipeline": ["--manifest"]});
    assert_eq!(said("ask", dangling), "ask: --manifest needs a value");
    let out = json!({"prompt": "hi", "model": "/nonexistent", "pipeline": ["-o", "x.png"]});
    assert_eq!(said("image", out), "image: unknown flag -o");
}
