//! HTTP/1.1 on std threads: one thread per connection.

mod base64;
pub mod client;
#[cfg(test)]
mod client_test;
#[cfg(test)]
mod lib_test;
mod multipart;
#[cfg(test)]
mod multipart_test;
mod peer;
#[cfg(test)]
mod peer_test;
mod refuse;
mod wait;
mod write;
#[cfg(test)]
mod write_test;

pub use base64::{decode as base64_decode, encode as base64};
pub use multipart::{FormPart, multipart_parts};
pub use peer::Peer;
use peer::ROUTING;
pub use refuse::openai_error;
use refuse::{refusal, refused};
use wait::{Wait, fill, read_into};
use write::{answer, head, preflight, write_upgrade};

/// Decodes `%XX` escapes in a URL path segment.
pub fn decode_pct(raw: &str) -> String {
    String::from_utf8(pct_bytes(raw, false)).unwrap_or_else(|_| raw.to_string())
}

/// Decodes `%XX` escapes. `plus` maps a bare `+` to space.
pub fn pct_bytes(raw: &str, plus: bool) -> Vec<u8> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(b) = u8::from_str_radix(hex, 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        if plus && bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    out
}

/// Client-sent names for a log line: escaped, cut and counted.
pub fn log_names<'a>(names: impl IntoIterator<Item = &'a str>) -> String {
    let (mut shown, mut count) = (Vec::new(), 0usize);
    for name in names {
        count += 1;
        if shown.len() < 4 {
            shown.push(format!("{:?}", name.chars().take(40).collect::<String>()));
        }
    }
    let more = count - shown.len();
    match more {
        0 => shown.join(", "),
        _ => format!("{} and {more} more", shown.join(", ")),
    }
}

use std::io::{self, ErrorKind};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

tessera_engine::metric_registry!(HTTP = "http");
tessera_engine::metric!(OPEN in HTTP = Gauge "tessera:http_connections_open", "Connections open now.");
tessera_engine::metric!(REFUSED in HTTP = Counter "tessera:http_refused_total", "Connections refused past the limit.");
tessera_engine::metric!(REQUESTS in HTTP = Counter "tessera:http_requests_total", "Requests routed, or answered from the head.");
tessera_engine::metric!(MALFORMED in HTTP = Counter "tessera:http_malformed_total", "Requests refused for framing, size or time.");
tessera_engine::metric!(CLIENT in HTTP = Counter "tessera:http_client_errors_total", "Responses with a 4xx status.");
tessera_engine::metric!(SERVER in HTTP = Counter "tessera:http_server_errors_total", "Responses with a 5xx status.");
tessera_engine::metric!(ABORTED in HTTP = Counter "tessera:http_aborted_total", "Responses aborted during write or stream.");
tessera_engine::metric!(
    TTFB = "tessera:http_ttfb_seconds",
    "Seconds from request read to first response payload written.",
    1_000_000,
    [
        5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
        10_000_000, 30_000_000
    ]
);
tessera_engine::metric!(
    DURATION = "tessera:http_request_duration_seconds",
    "Seconds from request read to response completion.",
    1_000_000,
    [
        10_000,
        50_000,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        30_000_000,
        60_000_000,
        120_000_000,
        300_000_000
    ]
);

fn observe_us(hist: &tessera_engine::metrics::Histogram, elapsed: Duration) {
    hist.observe(u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX));
}

fn is_probe(request: &Request) -> bool {
    request.method == "OPTIONS"
        || matches!(
            request.path.as_str(),
            "/health" | "/v1/health" | "/v1/health/ready" | "/ping" | "/metrics" | "/version"
        )
}

/// A request, in the routes' form.
#[derive(Default)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: String,
    /// Header names in lower case, and values.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// Client disconnect tracker for this request.
    pub peer: Peer,
}

impl Request {
    /// The value of header `name`, given in lower case.
    pub fn header(&self, name: &str) -> Option<&str> {
        let mut found = self.headers.iter().filter(|(n, _)| n == name);
        found.next().map(|(_, v)| v.as_str())
    }

    /// Decoded value of query parameter `name`, if present.
    pub fn query_param(&self, name: &str) -> Option<String> {
        for pair in self.query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if decode_pct(k) == name {
                return Some(decode_pct(&v.replace('+', " ")));
            }
        }
        None
    }
}

/// Server-sent event stream with an optional drop guard.
pub struct Events {
    rx: Receiver<String>,
    _guard: Option<Box<dyn std::any::Any + Send>>,
}

impl Events {
    /// Wraps `rx` with a stream drop guard.
    pub fn guarded(rx: Receiver<String>, guard: impl std::any::Any + Send) -> Self {
        Self {
            rx,
            _guard: Some(Box::new(guard)),
        }
    }
}

impl From<Receiver<String>> for Events {
    fn from(rx: Receiver<String>) -> Self {
        Self { rx, _guard: None }
    }
}

impl std::ops::Deref for Events {
    type Target = Receiver<String>;
    fn deref(&self) -> &Self::Target {
        &self.rx
    }
}

pub enum Body {
    Full {
        content_type: &'static str,
        bytes: Vec<u8>,
    },
    /// One `data:` line per item, until the sender drops.
    Events(Events),
    /// Raw binary chunks written with chunked transfer encoding.
    Stream {
        content_type: &'static str,
        chunks: Receiver<Vec<u8>>,
    },
    /// Upgrades the TCP connection with HTTP 101 response headers.
    Upgrade {
        headers: Vec<(String, String)>,
        run: Box<dyn FnOnce(TcpStream, Vec<u8>) + Send>,
    },
}

pub struct Response {
    pub status: u16,
    pub body: Body,
    /// Headers past those the server writes, such as `Retry-After`.
    pub headers: Vec<(&'static str, String)>,
}

impl Response {
    pub fn new(status: u16, body: Body) -> Response {
        let headers = Vec::new();
        Response {
            status,
            body,
            headers,
        }
    }

    pub fn json(status: u16, value: &serde_json::Value) -> Response {
        let bytes = value.to_string().into_bytes();
        let content_type = "application/json";
        let body = Body::Full {
            content_type,
            bytes,
        };
        Response::new(status, body)
    }
}

/// Chooses the connections to serve. Threads share one gate.
pub trait Gate: Send + Sync {
    /// Whether to serve `peer`. A yes counts it open.
    fn enter(&self, peer: Option<SocketAddr>) -> bool;
    /// A served connection from `peer` ended.
    fn leave(&self, peer: Option<SocketAddr>);
}

/// Sees a request head. An answer refuses the request.
pub type HeadCheck = dyn Fn(&Request) -> Option<Response> + Send + Sync;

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

/// Set by the first SIGTERM or SIGINT.
static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_stop(_: libc::c_int) {
    STOP.store(true, Ordering::Release);
}

/// Refuses requests once closed, and counts the ones being answered.
#[derive(Default)]
pub struct Drain {
    closed: AtomicBool,
    busy: AtomicUsize,
}

impl Drain {
    /// Catches one SIGTERM and one SIGINT. A second one kills.
    #[cfg(unix)]
    pub fn catch_stop() {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = on_stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
        action.sa_flags = libc::SA_RESETHAND | libc::SA_RESTART;
        for signal in [libc::SIGTERM, libc::SIGINT] {
            unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) };
        }
    }

    /// Catches Ctrl-C, Ctrl-Break and console close. A second kills.
    #[cfg(windows)]
    pub fn catch_stop() {
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(
                handler: Option<extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }
        extern "system" fn handler(kind: u32) -> i32 {
            // CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT.
            if kind > 2 || STOP.swap(true, Ordering::AcqRel) {
                return 0;
            }
            1
        }
        // SAFETY: `handler` is `extern "system"` and never freed.
        unsafe { SetConsoleCtrlHandler(Some(handler), 1) };
    }

    /// Whether a SIGTERM or SIGINT has arrived.
    pub fn stopped() -> bool {
        STOP.load(Ordering::Acquire)
    }

    /// Refuses new requests from now on. True the first time.
    pub fn close(&self) -> bool {
        !self.closed.swap(true, Ordering::SeqCst)
    }

    /// Whether requests are refused.
    pub fn closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Whether no request is being answered.
    pub fn idle(&self) -> bool {
        self.busy.load(Ordering::SeqCst) == 0
    }

    /// Drains requests on SIGTERM/SIGINT, then closes GPU queues.
    pub fn wait_stop(
        &self,
        tick: Duration,
        failed: &Receiver<String>,
        running: impl Fn() -> bool,
        ready: impl Fn() -> bool,
        close_gpu: impl FnOnce() -> Result<(), String>,
    ) -> Option<Result<(), String>> {
        while running() {
            if Self::stopped() {
                if self.close() {
                    eprintln!("stop: refusing new requests, waiting for open ones and loads");
                }
                if self.idle() && ready() {
                    eprintln!("stop: closing the GPU queues");
                    let started = Instant::now();
                    let closed = close_gpu();
                    eprintln!("stop: closed in {:.3} s", started.elapsed().as_secs_f64());
                    return Some(closed);
                }
            }
            match failed.recv_timeout(tick) {
                Ok(e) => return Some(Err(e)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => std::thread::sleep(tick),
            }
        }
        None
    }

    /// Counts one request until the guard drops. `None` once closed.
    fn enter(self: &Arc<Self>) -> Option<Busy> {
        self.busy.fetch_add(1, Ordering::SeqCst);
        let busy = Busy(self.clone());
        (!self.closed.load(Ordering::SeqCst)).then_some(busy)
    }
}

/// One request being answered.
struct Busy(Arc<Drain>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::SeqCst);
    }
}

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
    pub drain: Arc<Drain>,
    /// Refuses a request from its head, before any body byte.
    pub refuse: Arc<HeadCheck>,
    pub max_body: usize,
    /// Paths whose bodies may reach `max_upload` bytes instead.
    pub uploads: &'static [&'static str],
    /// The cap of `uploads`, read at each head. `None`: `max_body`.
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

impl Limits {
    /// The most body bytes a request to `path` may send.
    fn body_cap(&self, path: &str) -> usize {
        match self.uploads.contains(&path) {
            true => (self.max_upload)().unwrap_or(self.max_body),
            false => self.max_body,
        }
    }

    /// The CORS origin, if `request` is a preflight to answer.
    fn preflight_origin(&self, request: &Request) -> Option<&str> {
        self.cors.as_deref().filter(|_| request.method == "OPTIONS")
    }
}

/// A read that ends the connection.
enum Fail {
    /// Answer with this status, then close.
    Status(u16),
    /// Answer 413 above this cap, then drain this many bytes.
    Large(usize, usize),
    /// Answer with this refusal, then drain this many body bytes.
    Refused(Response, usize),
    /// Close without an answer.
    Gone,
}

/// The answer to a failed read, unless the client left.
fn failed(fail: Fail, limits: &Limits, target: &str) -> Option<Response> {
    match fail {
        Fail::Status(status) => Some(refusal(status, limits, target)),
        Fail::Large(cap, _) => {
            let message = format!("the request body is above {cap} bytes");
            Some(refused(413, message, limits, target))
        }
        Fail::Refused(response, _) => Some(response),
        Fail::Gone => None,
    }
}

impl From<io::Error> for Fail {
    fn from(e: io::Error) -> Fail {
        match e.kind() {
            ErrorKind::WouldBlock | ErrorKind::TimedOut => Fail::Status(408),
            _ => Fail::Gone,
        }
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        426 => "Upgrade Required",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "",
    }
}

/// Tells the gate when its connection ends.
struct Held(Arc<dyn Gate>, Option<SocketAddr>);

impl Drop for Held {
    fn drop(&mut self) {
        self.0.leave(self.1);
        OPEN.sub(1);
    }
}

/// Accepts connections until the listener fails.
pub fn run<F>(listener: TcpListener, limits: Limits, route: F)
where
    F: Fn(&Request) -> Response + Send + Sync + 'static,
{
    let limits = Arc::new(limits);
    let route = Arc::new(route);
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                eprintln!("tessera-serve: accept: {e}");
                // Too many open files: give the others time to close.
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
        };
        let peer = stream.peer_addr().ok();
        let gate = limits.gate.enter(peer);
        let spare = !gate && limits.spare.enter(peer);
        if !gate && !spare {
            REFUSED.add(1);
            let _ = stream.set_write_timeout(Some(limits.write_timeout));
            let _ = answer(&mut stream, refusal(503, &limits, ""), true, &limits, None);
            continue;
        }
        let held = Held(
            if gate { &limits.gate } else { &limits.spare }.clone(),
            peer,
        );
        OPEN.add(1);
        let (limits, route) = (limits.clone(), route.clone());
        std::thread::spawn(move || {
            let _held = held;
            match gate {
                true => connection(stream, &limits, &*route),
                false => exempt(stream, &limits, &*route),
            }
        });
    }
}

/// Answers a spare connection from its head: health, else 503.
fn exempt(mut stream: TcpStream, limits: &Limits, route: &dyn Fn(&Request) -> Response) {
    let _ = stream.set_write_timeout(Some(limits.write_timeout));
    let deadline = Instant::now() + limits.spare_timeout;
    let mut target = String::new();
    let response = match read_head(&mut stream, &mut Vec::new(), limits, deadline, &mut target) {
        Ok(Some(head)) => {
            let path = head.request.path.as_str();
            let health = head.request.method == "GET" && limits.exempt.contains(&path);
            match health && head.length == 0 && !head.chunked && !limits.drain.closed() {
                true => (limits.refuse)(&head.request).unwrap_or_else(|| route(&head.request)),
                false => {
                    REFUSED.add(1);
                    refusal(503, limits, path)
                }
            }
        }
        Ok(None) => return,
        Err(fail) => match failed(fail, limits, &target) {
            Some(response) => response,
            None => return,
        },
    };
    let _ = answer(&mut stream, response, true, limits, None);
}

fn connection(mut stream: TcpStream, limits: &Limits, route: &dyn Fn(&Request) -> Response) {
    let _ = stream.set_write_timeout(Some(limits.write_timeout));
    let _ = stream.set_nodelay(true);
    let (mut buffer, mut target) = (Vec::new(), String::new());
    loop {
        let (mut request, close) = match read(&mut stream, &mut buffer, limits, &mut target) {
            Ok(Some(read)) => read,
            Ok(None) => return,
            Err(Fail::Refused(response, left)) => {
                count(response.status);
                if answer(&mut stream, response, true, limits, None).is_ok() {
                    // Unread bytes at close reset the connection.
                    let _ = stream.shutdown(Shutdown::Write);
                    wait::discard(&mut stream, left, &mut Wait::body(limits));
                }
                return;
            }
            Err(fail) => {
                // A body above the cap is still arriving.
                let left = match fail {
                    Fail::Large(_, left) => left,
                    Fail::Status(_) | Fail::Refused(..) | Fail::Gone => 0,
                };
                if let Some(response) = failed(fail, limits, &target) {
                    MALFORMED.add(1);
                    if answer(&mut stream, response, true, limits, None).is_ok() && left > 0 {
                        let _ = stream.shutdown(Shutdown::Write);
                        wait::discard(&mut stream, left, &mut Wait::body(limits));
                    }
                }
                return;
            }
        };
        if let Some(origin) = limits.preflight_origin(&request) {
            REQUESTS.add(1);
            if preflight(&mut stream, origin, close).is_err() || close {
                return;
            }
            continue;
        }
        let Some(_busy) = limits.drain.enter() else {
            REQUESTS.add(1);
            SERVER.add(1);
            let stopping = refusal(503, limits, &request.path);
            let _ = answer(&mut stream, stopping, true, limits, None);
            return;
        };
        let started = (!is_probe(&request)).then(Instant::now);
        request.peer = Peer::new(stream.try_clone().ok(), close);
        let cancel = request.peer.cancel();
        ROUTING.with(|r| *r.borrow_mut() = Some(request.peer.clone()));
        let response = route(&request);
        ROUTING.with(|r| r.borrow_mut().take());
        drop(request);
        if cancel.is_set() {
            ABORTED.add(1);
            return;
        }
        count(response.status);
        if let Body::Upgrade { headers, run } = response.body {
            if write_upgrade(&mut stream, &headers).is_ok() {
                let _ = stream.set_read_timeout(None);
                run(stream, std::mem::take(&mut buffer));
            }
            return;
        }
        if answer(&mut stream, response, close, limits, started).is_err() {
            cancel.set();
            ABORTED.add(1);
            return;
        }
        if let Some(t) = started {
            observe_us(&DURATION, t.elapsed());
        }
        if close {
            return;
        }
    }
}

/// Counts the answer to a routed or refused request.
fn count(status: u16) {
    REQUESTS.add(1);
    match status {
        400..=499 => CLIENT.add(1),
        500..=599 => SERVER.add(1),
        _ => {}
    }
}

/// Reads `length` body bytes from `buffer` and `stream` directly.
fn read_body(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    length: usize,
    wait: &mut Wait,
) -> Result<Vec<u8>, Fail> {
    if length == 0 {
        return Ok(Vec::new());
    }
    if buffer.len() >= length {
        if buffer.len() == length {
            return Ok(std::mem::take(buffer));
        }
        return Ok(buffer.drain(..length).collect());
    }
    let mut body = vec![0u8; length];
    let have = buffer.len();
    body[..have].copy_from_slice(buffer);
    buffer.clear();
    read_into(stream, &mut body[have..], wait)?;
    Ok(body)
}

/// A request without its body, and the body framing.
struct Head {
    request: Request,
    length: usize,
    /// The body byte limit of its path.
    cap: usize,
    chunked: bool,
    expect: bool,
    close: bool,
}

/// The next request, and whether to close after it.
fn read(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    limits: &Limits,
    target: &mut String,
) -> Result<Option<(Request, bool)>, Fail> {
    let deadline = Instant::now() + limits.head_timeout;
    let Some(mut got) = read_head(stream, buffer, limits, deadline, target)? else {
        return Ok(None);
    };
    // Browsers strip keys from preflights.
    if limits.preflight_origin(&got.request).is_none()
        && let Some(denied) = (limits.refuse)(&got.request)
    {
        let most = if got.chunked { got.cap } else { got.length };
        return Err(Fail::Refused(denied, most.saturating_sub(buffer.len())));
    }
    if got.expect && (got.chunked || got.length > buffer.len()) {
        head(stream, 100, "", None, false, "")?;
    }
    let wait = &mut Wait::body(limits);
    got.request.body = match got.chunked {
        true => read_chunked(stream, buffer, (limits.max_head, got.cap), wait)?,
        false => read_body(stream, buffer, got.length, wait)?,
    };
    Ok(Some((got.request, got.close)))
}

/// The next request head, read before `deadline`.
fn read_head(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    limits: &Limits,
    deadline: Instant,
    target: &mut String,
) -> Result<Option<Head>, Fail> {
    let wait = &mut Wait::until(deadline);
    loop {
        let mut headers = [httparse::EMPTY_HEADER; 64];
        let mut parsed = httparse::Request::new(&mut headers);
        let parse = parsed.parse(buffer);
        // Failures from here answer in the words of `target`.
        parsed.path.unwrap_or("").clone_into(target);
        let used = match parse {
            Ok(httparse::Status::Complete(used)) => used,
            Ok(httparse::Status::Partial) if buffer.len() >= limits.max_head => {
                return Err(Fail::Status(431));
            }
            Ok(httparse::Status::Partial) => {
                let idle = buffer.is_empty();
                match fill(stream, buffer, wait) {
                    Ok(0) if idle => return Ok(None),
                    Ok(0) => return Err(Fail::Gone),
                    Ok(_) => continue,
                    // An idle keep-alive connection timed out.
                    Err(_) if idle => return Ok(None),
                    Err(e) => return Err(e.into()),
                }
            }
            Err(_) => return Err(Fail::Status(400)),
        };
        let mut close = parsed.version != Some(1);
        let mut length: Option<usize> = None;
        let mut chunked = false;
        let mut expect = false;
        let mut headers = Vec::with_capacity(parsed.headers.len());
        for header in parsed.headers.iter() {
            let value = std::str::from_utf8(header.value).map_err(|_| Fail::Status(400))?;
            let value = value.trim();
            let name = header.name;
            headers.push((name.to_ascii_lowercase(), value.to_string()));
            if name.eq_ignore_ascii_case("transfer-encoding") {
                if !value.eq_ignore_ascii_case("chunked") || chunked {
                    return Err(Fail::Status(501));
                }
                chunked = true;
            } else if name.eq_ignore_ascii_case("content-length") {
                let n: usize = value.parse().map_err(|_| Fail::Status(400))?;
                if length.is_some_and(|m| m != n) {
                    return Err(Fail::Status(400));
                }
                length = Some(n);
            } else if name.eq_ignore_ascii_case("connection") {
                if value.eq_ignore_ascii_case("close") {
                    close = true;
                } else if value.eq_ignore_ascii_case("keep-alive") {
                    close = false;
                }
            } else if name.eq_ignore_ascii_case("expect") {
                expect = value.eq_ignore_ascii_case("100-continue");
            }
        }
        if chunked && length.is_some() {
            return Err(Fail::Status(400));
        }
        let length = length.unwrap_or(0);
        let target = parsed.path.unwrap_or("/");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let cap = limits.body_cap(path);
        if length > cap {
            let left = length.saturating_sub(buffer.len() - used);
            return Err(Fail::Large(cap, left));
        }
        let request = Request {
            method: parsed.method.unwrap_or("").to_string(),
            path: path.to_string(),
            query: query.to_string(),
            headers,
            body: Vec::new(),
            peer: Peer::default(),
        };
        buffer.drain(..used);
        return Ok(Some(Head {
            request,
            length,
            cap,
            chunked,
            expect,
            close,
        }));
    }
}

/// Reads one CRLF-terminated line from `buffer`, filling as needed.
fn read_line(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    max: usize,
    wait: &mut Wait,
) -> Result<Vec<u8>, Fail> {
    loop {
        if let Some(at) = buffer.windows(2).position(|w| w == b"\r\n") {
            let line = buffer[..at].to_vec();
            buffer.drain(..at + 2);
            return Ok(line);
        }
        if buffer.len() >= max {
            return Err(Fail::Status(400));
        }
        if fill(stream, buffer, wait)? == 0 {
            return Err(Fail::Gone);
        }
    }
}

/// Decodes an HTTP/1.1 chunked body of at most `cap` bytes.
fn read_chunked(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    (max_head, cap): (usize, usize),
    wait: &mut Wait,
) -> Result<Vec<u8>, Fail> {
    let mut body = Vec::new();
    loop {
        let line = read_line(stream, buffer, max_head, wait)?;
        let line = std::str::from_utf8(&line).map_err(|_| Fail::Status(400))?;
        let hex = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16).map_err(|_| Fail::Status(400))?;
        if size == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let line = read_line(stream, buffer, max_head, wait)?;
                if line.is_empty() {
                    return Ok(body);
                }
                trailer_bytes = trailer_bytes.saturating_add(line.len() + 2);
                if trailer_bytes > max_head {
                    return Err(Fail::Status(431));
                }
            }
        }
        // The length is unknown: drain up to the cap.
        let next = body.len().checked_add(size).ok_or(Fail::Large(cap, cap))?;
        if next > cap {
            return Err(Fail::Large(cap, cap));
        }
        let start = body.len();
        body.resize(next, 0);
        let take = buffer.len().min(size);
        body[start..start + take].copy_from_slice(&buffer[..take]);
        buffer.drain(..take);
        if take < size {
            read_into(stream, &mut body[start + take..], wait)?;
        }
        while buffer.len() < 2 {
            if fill(stream, buffer, wait)? == 0 {
                return Err(Fail::Gone);
            }
        }
        if &buffer[..2] != b"\r\n" {
            return Err(Fail::Status(400));
        }
        buffer.drain(..2);
    }
}
