//! API key authentication for HTTP and WebSocket routes.

/// Constant-time equality over two byte slices.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Checks `Authorization: Bearer` or `x-api-key` on non-health routes.
pub(crate) fn check_auth(
    expected: &str,
    request: &tessera_http::Request,
) -> Option<tessera_http::Response> {
    if request.method == "GET" && tessera_routes::HEALTH.contains(&request.path.as_str()) {
        return None;
    }
    let bearer = request.header("authorization").and_then(|v| {
        v.strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
    });
    let ws_key = request
        .headers
        .iter()
        .filter(|(k, _)| k == "sec-websocket-protocol")
        .flat_map(|(_, v)| v.split(','))
        .find_map(|p| p.trim().strip_prefix("openai-insecure-api-key."));
    let provided = bearer.or_else(|| request.header("x-api-key")).or(ws_key);
    if provided.is_some_and(|got| ct_eq(got.as_bytes(), expected.as_bytes())) {
        return None;
    }
    if request.path.starts_with(tessera_routes::IMAGES) {
        let (message, code) = ("invalid api key", Some("invalid_api_key"));
        return Some(tessera_http::openai_error(401, message, None, code));
    }
    let body = if request.path == "/v1/messages" {
        serde_json::json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid api key"},
        })
    } else {
        serde_json::json!({
            "error": {
                "message": "invalid api key",
                "type": "AuthenticationError",
                "param": null,
                "code": 401,
            }
        })
    };
    Some(tessera_http::Response::json(401, &body))
}
