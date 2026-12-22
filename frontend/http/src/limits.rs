//! Connection gates, request body limits, and 413 payloads.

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

pub struct Limits {
    /// Chooses the connections to serve.
    pub gate: Arc<dyn Gate>,
    /// Stops requests for a shutdown.
    pub drain: Arc<crate::Drain>,
    pub max_body: usize,
    /// Per-path request body byte limits, overriding `max_body`.
    pub route_max_body: Vec<(&'static str, usize)>,
    pub max_head: usize,
    /// Time to read one request head, or to wait idle.
    pub head_timeout: Duration,
    pub body_timeout: Duration,
    pub write_timeout: Duration,
    /// Time between `: keep-alive` lines in a quiet stream.
    pub keep_alive: Duration,
    /// Optional `Access-Control-Allow-Origin` header value.
    pub cors: Option<String>,
}

impl Limits {
    /// Request body byte limit for `path`.
    pub fn body_limit(&self, path: &str) -> usize {
        self.route_max_body
            .iter()
            .find_map(|&(p, limit)| (p == path).then_some(limit))
            .unwrap_or(self.max_body)
    }
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            gate: Arc::new(Capped::new(64)),
            drain: Arc::default(),
            max_body: 32 << 20,
            route_max_body: Vec::new(),
            max_head: 64 << 10,
            head_timeout: Duration::from_secs(60),
            body_timeout: Duration::from_secs(60),
            write_timeout: Duration::from_secs(60),
            keep_alive: Duration::from_secs(5),
            cors: None,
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

/// Builds the JSON 413 error payload for `path` and `limit`.
pub(crate) fn too_large(path: &str, limit: usize) -> Vec<u8> {
    let msg = format!("request body exceeds the {} limit", format_limit(limit));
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
    body.to_string().into_bytes()
}
