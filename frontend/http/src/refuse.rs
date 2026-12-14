//! Error bodies for requests refused before routing.

use crate::{Limits, Response};
use serde_json::json;

/// A refusal before routing of a request for `target`.
pub(crate) fn refusal(status: u16, limits: &Limits, target: &str) -> Response {
    let message = match status {
        408 => "the request did not arrive in time".to_string(),
        431 => format!("the request head is above {} bytes", limits.max_head),
        501 => "the transfer encoding is not supported".to_string(),
        503 => "the server is at its connection limit or stopping".to_string(),
        _ => "the request is malformed".to_string(),
    };
    refused(status, message, limits, target)
}

/// The error body for `status`: OpenAI's words on `openai` paths.
pub(crate) fn refused(status: u16, message: String, limits: &Limits, target: &str) -> Response {
    if limits.openai.iter().any(|p| target.starts_with(p)) {
        return openai_error(status, message, None, None);
    }
    let kind = match status {
        503 => "ServiceUnavailableError",
        _ => "BadRequestError",
    };
    let error = json!({"message": message, "type": kind, "param": null, "code": status});
    Response::json(status, &json!({ "error": error }))
}

/// OpenAI's error body: `code` is a string or null.
pub fn openai_error(
    status: u16,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    let kind = match status {
        429 => "rate_limit_error",
        503 => "service_unavailable_error",
        500.. => "server_error",
        _ => "invalid_request_error",
    };
    let error = json!({"message": message.into(), "type": kind, "param": param, "code": code});
    Response::json(status, &json!({ "error": error }))
}
