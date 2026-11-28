use serde_json::{Value, json};

/// Closes a truncated JSON object from a length-cut stream.
pub(crate) fn partial_object(s: &str) -> Value {
    let mut out = String::with_capacity(s.len() + 16);
    let mut stack = Vec::new();
    let mut in_str = false;
    let mut escaped = false;
    for ch in s.trim_start().chars() {
        out.push(ch);
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' | '[' => stack.push(ch),
                '}' | ']' => {
                    stack.pop();
                }
                _ => {}
            }
        }
    }
    if in_str {
        if escaped && out.ends_with('\\') {
            out.pop();
        }
        out.push('"');
    }
    let close = |mut buf: String| -> Option<Value> {
        while let Some(c) = buf.chars().last() {
            if c.is_whitespace() || c == ',' {
                buf.pop();
            } else {
                break;
            }
        }
        if buf.ends_with(':') {
            buf.push_str("null");
        }
        for &open in stack.iter().rev() {
            buf.push(if open == '{' { '}' } else { ']' });
        }
        match serde_json::from_str::<Value>(&buf) {
            Ok(Value::Object(map)) => Some(Value::Object(map)),
            _ => None,
        }
    };
    if let Some(obj) = close(out.clone()) {
        return obj;
    }
    let mut with_val = out;
    with_val.push_str(":null");
    close(with_val).unwrap_or_else(|| json!({"_raw": s}))
}
