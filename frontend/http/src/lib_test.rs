use crate::{Body, Capped, Drain, Gate, Limits, Request, Response, run};
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;
use tessera_testkit::{TCP_TIMEOUT, tcp_bind, tcp_connect, tcp_timeouts};

/// Minimal HTTP routes for protocol tests.
pub(crate) fn stub(r: &Request) -> Response {
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => Response {
            headers: vec![("Retry-After", "1".into())],
            ..Response::json(200, &json!({ "status": "ok" }))
        },
        ("POST", "/stream") => {
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(r#"{"ok":true}"#.into());
            let _ = tx.send("[DONE]".into());
            Response::new(200, Body::Events(rx.into()))
        }
        ("POST", "/echo") => Response::json(200, &json!({ "len": r.body.len() })),
        ("POST", "/audio") => {
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(b"ABCD".to_vec());
            let _ = tx.send(Vec::new());
            let _ = tx.send(b"EF".to_vec());
            let body = Body::Stream {
                content_type: "audio/pcm",
                chunks: rx,
            };
            Response::new(200, body)
        }
        _ => Response::json(404, &json!({ "error": "not found" })),
    }
}

/// Refuses `x-api-key: bad` from the head.
fn refuse(r: &Request) -> Option<Response> {
    (r.header("x-api-key") == Some("bad")).then(|| Response::json(401, &json!({})))
}

/// A server on a free loopback port.
pub(crate) fn server(cors: Option<&str>) -> TcpStream {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        refuse: Arc::new(refuse),
        max_body: 64,
        uploads: &["/echo"],
        max_upload: Arc::new(|| Some(128)),
        head_timeout: TCP_TIMEOUT,
        body_timeout: TCP_TIMEOUT,
        body_grace: Duration::from_millis(200),
        body_rate: 100,
        write_timeout: TCP_TIMEOUT,
        cors: cors.map(str::to_string),
        openai: &["/v1/images/"],
        ..Limits::default()
    };
    std::thread::spawn(move || run(listener, limits, stub));
    tcp_connect(address).unwrap()
}

/// Sends `request`, then reads until the server closes.
pub(crate) fn exchange(request: &str) -> String {
    let mut stream = server(None);
    stream.write_all(request.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn refused_requests() {
    let cases = [
        (
            "POST /stream HTTP/1.1\r\nContent-Length: 65\r\nExpect: 100-continue\r\n\r\n",
            "413",
        ),
        ("POST /echo HTTP/1.1\r\nContent-Length: 129\r\n\r\n", "413"),
        (
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n",
            "501",
        ),
        (
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n",
            "400",
        ),
        ("NOT A REQUEST\r\n\r\n", "400"),
    ];
    for (request, status) in cases {
        let out = exchange(request);
        assert!(out.starts_with(&format!("HTTP/1.1 {status} ")), "{out}");
        assert!(out.contains(&format!(r#""code":{status}"#)), "{out}");
    }
    let fits = format!(
        "POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 100\r\n\r\n{:100}",
        ""
    );
    assert!(exchange(&fits).contains(r#"{"len":100}"#));
    assert!(exchange(cases[0].0).contains("above 64 bytes"));
    assert!(exchange(cases[1].0).contains("above 128 bytes"));
    // OpenAI's words: a string `type`, a string or null `code`.
    let image = exchange("POST /v1/images/edits HTTP/1.1\r\nContent-Length: 65\r\n\r\n");
    assert!(image.contains(r#""code":null"#) && image.contains(r#""invalid_request_error""#));
}

/// A head refusal skips `100 Continue` and the body.
#[test]
fn head_refusal() {
    let head = "POST /echo HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n";
    let out = exchange(&format!("{head}x-api-key: bad\r\n\r\n"));
    assert!(out.starts_with("HTTP/1.1 401 "), "{out}");
    assert!(out.contains("Connection: close\r\n"));
    let mut stream = server(None);
    let good = format!("{head}x-api-key: good\r\nConnection: close\r\n\r\n");
    stream.write_all(good.as_bytes()).unwrap();
    let mut out = [0; 25];
    stream.read_exact(&mut out).unwrap();
    assert_eq!(&out, b"HTTP/1.1 100 Continue\r\n\r\n");
    stream.write_all(b"hi").unwrap();
    let out = std::io::read_to_string(stream).unwrap();
    assert!(out.contains(r#"{"len":2}"#), "{out}");
}

/// Sends `part` each 20 ms after `head`, until an answer.
fn trickle(head: &str, part: &[u8]) -> String {
    let mut stream = server(None);
    stream.write_all(head.as_bytes()).unwrap();
    tcp_timeouts(&stream, Duration::from_millis(20)).unwrap();
    let mut out = [0; 99];
    for _ in 0..100 {
        let _ = stream.write_all(part);
        if let Ok(n) = stream.read(&mut out) {
            return String::from_utf8_lossy(&out[..n]).into();
        }
    }
    panic!("no answer in 100 parts")
}

/// Slow bodies get a 408 long before a pause would.
#[test]
fn slow_bodies() {
    let length = "POST /echo HTTP/1.1\r\nContent-Length: 120\r\n\r\n";
    let chunked = "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n78\r\n";
    for head in [length, chunked] {
        assert!(trickle(head, b"x").starts_with("HTTP/1.1 408 "));
    }
    // Four times the rate, for longer than the grace.
    assert!(trickle(length, &[b'x'; 8]).starts_with("HTTP/1.1 200 "));
}

/// Spare connections answer from the head: health, else 503.
#[test]
fn health_past_cap() {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let drain = Arc::new(Drain::default());
    let limits = Limits {
        gate: Arc::new(Capped::new(1)),
        exempt: &["/health"],
        drain: drain.clone(),
        ..Limits::default()
    };
    std::thread::spawn(move || run(listener, limits, stub));
    let _held = tcp_connect(address).unwrap();
    let refused = crate::REFUSED.get();
    let upload = "POST /echo HTTP/1.1\r\nContent-Length: 9000000\r\nExpect: 100-continue";
    let cases = [
        ("GET /health", "200 OK"),
        ("GET /echo", "503 "),
        (upload, "503 "),
    ];
    for (request, status) in cases.into_iter().chain([("GET /health", "503 ")]) {
        let _ = (status == "503 " && request == "GET /health").then(|| drain.close());
        let mut stream = tcp_connect(address).unwrap();
        write!(stream, "{request} HTTP/1.1\r\n\r\n").unwrap();
        let out = std::io::read_to_string(stream).unwrap();
        assert!(out.starts_with(&format!("HTTP/1.1 {status}")), "{out}");
    }
    assert_eq!(crate::REFUSED.get() - refused, 3);
}

#[test]
fn chunked_request_body() {
    let part1 = r#"{"prompt":"#;
    let part2 = r#""hi"}"#;
    let first = format!(
        "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x};ext=1\r\n{part1}\r\n{:x}\r\n{part2}\r\n0\r\nX-End: 1\r\n\r\n",
        part1.len(),
        part2.len()
    );
    let second = "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
    let out = exchange(&format!("{first}{second}"));
    assert!(out.starts_with("HTTP/1.1 200 OK"), "{out}");
    assert!(out.contains(r#""len":15"#), "{out}");
    assert_eq!(out.matches("HTTP/1.1 200 OK").count(), 2, "{out}");
    let too_big = format!(
        "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{}\r\n0\r\n\r\n",
        129,
        "a".repeat(129)
    );
    assert!(exchange(&too_big).starts_with("HTTP/1.1 413 "));
}

#[test]
fn capped_refuses_extra() {
    let gate = Capped::new(2);
    assert!(gate.enter(None) && gate.enter(None));
    assert!(!gate.enter(None));
    gate.leave(None);
    assert!(gate.enter(None));
}

#[test]
fn large_body_reads() {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        refuse: Arc::new(refuse),
        max_body: 4 << 20,
        head_timeout: TCP_TIMEOUT,
        body_timeout: TCP_TIMEOUT,
        write_timeout: TCP_TIMEOUT,
        ..Limits::default()
    };
    std::thread::spawn(move || run(listener, limits, stub));
    let mut stream = tcp_connect(address).unwrap();
    let payload = vec![b'x'; 512 * 1024];
    let head = format!(
        "POST /echo HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(&payload).unwrap();
    stream
        .write_all(b"POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 2\r\n\r\nhi")
        .unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    assert!(out.contains(r#"{"len":524288}"#), "{out}");
    assert!(out.contains(r#"{"len":2}"#), "{out}");
    // A refused or oversized body drains, so the answer arrives.
    let refused = ("x-api-key: bad\r\nContent-Length: 4194304", 8, "401");
    let large = ("Content-Length: 4718592", 9, "413");
    for (fields, parts, status) in [refused, large] {
        let mut stream = tcp_connect(address).unwrap();
        write!(stream, "POST /echo HTTP/1.1\r\n{fields}\r\n\r\n").unwrap();
        (0..parts).for_each(|_| stream.write_all(&payload).unwrap());
        let out = std::io::read_to_string(stream).unwrap();
        assert!(out.starts_with(&format!("HTTP/1.1 {status} ")), "{out}");
        assert!(out.ends_with('}'), "{out}");
    }
}

#[test]
fn drain_waits() {
    let (l, drain) = (tcp_bind().unwrap(), Arc::new(Drain::default()));
    let addr = l.local_addr().unwrap();
    let lim = Limits {
        drain: drain.clone(),
        head_timeout: TCP_TIMEOUT,
        ..Limits::default()
    };
    let ((tx, rx), (go, wait)) = (mpsc::channel(), mpsc::channel());
    let (tx, wait) = (std::sync::Mutex::new(tx), std::sync::Mutex::new(wait));
    std::thread::spawn(move || {
        run(l, lim, move |r| {
            if r.path == "/slow" {
                let _ = tx.lock().unwrap().send(());
                let _ = wait.lock().unwrap().recv_timeout(TCP_TIMEOUT);
                return Response::json(200, &json!({"ok": true}));
            }
            stub(r)
        })
    });
    let ask = move |p| {
        let mut s = tcp_connect(addr).unwrap();
        s.write_all(
            format!(
                "GET {p} HTTP/1.1
Connection: close

"
            )
            .as_bytes(),
        )
        .unwrap();
        let mut o = String::new();
        s.read_to_string(&mut o).unwrap();
        o
    };
    assert!(ask("/health").starts_with("HTTP/1.1 200") && drain.idle());
    let slow = std::thread::spawn(move || ask("/slow"));
    rx.recv_timeout(TCP_TIMEOUT).unwrap();
    assert!(!drain.idle() && drain.close() && !drain.close());
    let (req0, srv0) = (crate::REQUESTS.get(), crate::SERVER.get());
    assert!(ask("/health").starts_with("HTTP/1.1 503"));
    assert!(crate::REQUESTS.get() > req0 && crate::SERVER.get() > srv0);
    let _ = go.send(());
    assert!(slow.join().unwrap().starts_with("HTTP/1.1 200") && drain.idle());
    #[cfg(unix)]
    {
        Drain::catch_stop();
        unsafe { libc::raise(libc::SIGTERM) };
        assert!(Drain::stopped());
    }
}

#[test]
fn events_drop_guard() {
    let (_tx, rx) = mpsc::channel();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct Guard(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let ev = crate::Events::guarded(rx, Guard(dropped.clone()));
    assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
    drop(ev);
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn http_metrics() {
    let mk = |m: &str, p: &str| Request {
        method: m.into(),
        path: p.into(),
        ..Request::default()
    };
    for p in [
        "/health",
        "/v1/health",
        "/v1/health/ready",
        "/ping",
        "/metrics",
        "/version",
    ] {
        assert!(crate::is_probe(&mk("GET", p)));
    }
    assert!(crate::is_probe(&mk("OPTIONS", "/echo")) && !crate::is_probe(&mk("POST", "/echo")));
    let (ttfb0, dur0) = (crate::TTFB.count(), crate::DURATION.count());
    let _ = exchange("POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 2\r\n\r\nhi");
    let _ = exchange("POST /stream HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    let _ = exchange("POST /audio HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    assert!(crate::TTFB.count() >= ttfb0 + 3 && crate::DURATION.count() >= dur0 + 3);
    let (l, drain, ab0) = (
        tcp_bind().unwrap(),
        Arc::new(Drain::default()),
        crate::ABORTED.get(),
    );
    let (addr, (hit_tx, hit_rx), (w_tx, w_rx)) =
        (l.local_addr().unwrap(), mpsc::channel(), mpsc::channel());
    let lim = Limits {
        drain: drain.clone(),
        head_timeout: TCP_TIMEOUT,
        keep_alive: std::time::Duration::from_secs(60),
        ..Limits::default()
    };
    let (hit, w_tx) = (std::sync::Mutex::new(hit_tx), std::sync::Mutex::new(w_tx));
    std::thread::spawn(move || {
        run(l, lim, move |r| {
            let cancel = r.peer.cancel();
            let _ = hit.lock().unwrap().send(cancel.clone());
            if r.path == "/whole" {
                while !r.peer.disconnected() {
                    std::thread::yield_now();
                }
                let _ = w_tx.lock().unwrap().send(cancel.is_set());
                return Response::json(200, &json!({}));
            }
            let (_keep, rx) = mpsc::channel::<String>();
            Response::new(200, Body::Events(crate::Events::guarded(rx, _keep)))
        })
    });
    let mut s = tcp_connect(addr).unwrap();
    s.write_all(b"GET /drop HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut buf = [0u8; 64];
    assert!(s.read(&mut buf).unwrap() > 0);
    let c_sse = hit_rx.recv_timeout(TCP_TIMEOUT).unwrap();
    assert!(!c_sse.is_set());
    drop(s);
    while !drain.idle() {
        std::thread::yield_now();
    }
    assert!(crate::ABORTED.get() > ab0 && c_sse.is_set());
    let mut w = tcp_connect(addr).unwrap();
    w.write_all(b"POST /whole HTTP/1.1\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    let c_whole = hit_rx.recv_timeout(TCP_TIMEOUT).unwrap();
    drop(w);
    assert!(w_rx.recv_timeout(TCP_TIMEOUT).unwrap() && c_whole.is_set());
}
