//! Connection gates, request body limits, and 413 payloads.

use crate::{Request, Response};
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Chooses the connections to serve. Threads share one gate.
pub trait Gate: Send + Sync {
    /// Whether to serve `peer`. A yes counts it open.
    fn enter(&self, peer: Option<SocketAddr>) -> bool;
    /// A served connection from `peer` ended.
    fn leave(&self, peer: Option<SocketAddr>);
}

/// Serves at most `max` connections at once.
pub struct Capped {
    max: usize,
    open: AtomicUsize,
}

impl Capped {
    pub fn new(max: usize) -> Self {
        Self {
            max,
            open: AtomicUsize::new(0),
        }
    }
}

impl Gate for Capped {
    fn enter(&self, _peer: Option<SocketAddr>) -> bool {
        let entered = self.open.fetch_add(1, Ordering::Relaxed) < self.max;
        if !entered {
            self.open.fetch_sub(1, Ordering::Relaxed);
        }
        entered
    }

    fn leave(&self, _peer: Option<SocketAddr>) {
        self.open.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Sees a request head. An answer refuses the request.
pub type HeadCheck = dyn Fn(&Request) -> Option<Response> + Send + Sync;

/// The body cap of paths other than uploads.
pub const MAX_BODY: usize = 32 << 20;

pub struct Limits {
    /// Chooses the connections to serve.
    pub gate: Arc<dyn Gate>,
    /// Connections past `gate` that may ask for `exempt` paths.
    pub spare: Arc<dyn Gate>,
    /// `GET` paths answered past `gate`, such as health checks.
    pub exempt: &'static [&'static str],
    /// Stops requests for a shutdown.
    pub drain: Arc<crate::Drain>,
    /// Refuses a request from its head, before any body byte.
    pub refuse: Arc<HeadCheck>,
    pub max_body: usize,
    /// Per-path request body byte limits, overriding `max_body`.
    pub route_max_body: Vec<(&'static str, usize)>,
    /// Paths whose bodies may reach `max_upload` bytes instead.
    pub uploads: &'static [&'static str],
    /// The `uploads` cap at each head. `None`: as others.
    pub max_upload: Arc<dyn Fn() -> Option<usize> + Send + Sync>,
    pub max_head: usize,
    /// Time to read one request head, or to wait idle.
    pub head_timeout: Duration,
    /// Time to read a request head past `gate`.
    pub spare_timeout: Duration,
    /// Longest pause in a request body.
    pub body_timeout: Duration,
    /// Time for any body, plus 1 s per `body_rate` bytes.
    pub body_grace: Duration,
    /// Least mean body rate, in bytes per second. 0: off.
    pub body_rate: usize,
    pub write_timeout: Duration,
    /// Time between `: keep-alive` lines in a quiet stream.
    pub keep_alive: Duration,
    /// Optional `Access-Control-Allow-Origin` header value.
    pub cors: Option<String>,
    /// Path prefixes whose refusals take OpenAI's error words.
    pub openai: &'static [&'static str],
}

impl Limits {
    /// Request body byte limit for `path`.
    pub fn body_limit(&self, path: &str) -> usize {
        let upload = self.uploads.contains(&path);
        upload
            .then(|| (self.max_upload)())
            .flatten()
            .or_else(|| {
                self.route_max_body
                    .iter()
                    .find_map(|&(p, limit)| (p == path).then_some(limit))
            })
            .unwrap_or(self.max_body)
    }

    /// The CORS origin, if `request` is a preflight to answer.
    pub(crate) fn preflight_origin(&self, request: &Request) -> Option<&str> {
        self.cors.as_deref().filter(|_| request.method == "OPTIONS")
    }
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            gate: Arc::new(Capped::new(64)),
            // Health checkers probe one at a time each.
            spare: Arc::new(Capped::new(8)),
            exempt: &[],
            drain: Arc::default(),
            refuse: Arc::new(|_: &Request| None),
            max_body: MAX_BODY,
            route_max_body: Vec::new(),
            uploads: &[],
            max_upload: Arc::new(|| None),
            max_head: 64 << 10,
            head_timeout: Duration::from_secs(60),
            // Health probes send their head at once.
            spare_timeout: Duration::from_secs(5),
            body_timeout: Duration::from_secs(60),
            // A minute, as `head_timeout`, for small bodies on slow links.
            body_grace: Duration::from_secs(60),
            // 0.5 Mbit/s: slow uplinks pass, 64 slots cost 4 MiB/s.
            body_rate: 64 << 10,
            write_timeout: Duration::from_secs(60),
            keep_alive: Duration::from_secs(5),
            cors: None,
            openai: &[],
        }
    }
}

/// Parses a positive byte size with optional unit suffix.
pub fn parse_size(raw: &str) -> Option<usize> {
    let lower = raw.trim().to_ascii_lowercase();
    let units = [
        ("tib", 40u32),
        ("gib", 30),
        ("mib", 20),
        ("kib", 10),
        ("tb", 40),
        ("gb", 30),
        ("mb", 20),
        ("kb", 10),
        ("t", 40),
        ("g", 30),
        ("m", 20),
        ("k", 10),
        ("b", 0),
    ];
    let (digits, shift) = units
        .iter()
        .find_map(|&(suffix, shift)| Some((lower.strip_suffix(suffix)?, shift)))
        .unwrap_or((lower.as_str(), 0));
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok().filter(|&n| n > 0)?;
    let bytes = n.checked_mul(1u64 << shift)?;
    usize::try_from(bytes).ok()
}

/// Formats a byte limit with its largest exact binary unit.
pub(crate) fn format_limit(bytes: usize) -> String {
    const GIB: usize = 1 << 30;
    const MIB: usize = 1 << 20;
    const KIB: usize = 1 << 10;
    if bytes >= GIB && bytes.is_multiple_of(GIB) {
        format!("{} GiB", bytes / GIB)
    } else if bytes >= MIB && bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= KIB && bytes.is_multiple_of(KIB) {
        format!("{} KiB", bytes / KIB)
    } else if bytes == 1 {
        "1 byte".into()
    } else {
        format!("{bytes} bytes")
    }
}

/// The 413 answer for `target` above `limit` bytes.
pub(crate) fn too_large(limits: &Limits, target: &str, limit: usize) -> Response {
    let msg = format!("request body exceeds the {} limit", format_limit(limit));
    if limits.openai.iter().any(|p| target.starts_with(p)) {
        return refused(413, msg, limits, target);
    }
    let path = target.split('?').next().unwrap_or(target);
    let body = if path == "/v1/messages" {
        json!({
            "type": "error",
            "error": {"type": "request_too_large", "message": msg},
        })
    } else {
        json!({
            "error": {
                "message": msg,
                "type": "ContentTooLargeError",
                "param": null,
                "code": 413,
            }
        })
    };
    Response::json(413, &body)
}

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
