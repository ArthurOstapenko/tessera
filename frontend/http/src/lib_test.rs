use crate::{Body, Capped, Drain, Gate, Limits, Peer, Request, Response, run};
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;
use tessera_testkit::{TCP_TIMEOUT, tcp_bind, tcp_connect, tcp_timeouts};

/// Minimal HTTP routes for protocol tests.
fn stub(r: &Request) -> Response {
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
fn server(cors: Option<&str>) -> TcpStream {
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
fn exchange(request: &str) -> String {
    let mut stream = server(None);
    stream.write_all(request.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn keep_alive_stream() {
    let body = r#"{"stream":true}"#;
    let request = format!(
        "GET /health HTTP/1.1\r\n\r\nPOST /stream HTTP/1.1\r\n\
         Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let out = exchange(&request);
    let (first, second) = out
        .split_once("HTTP/1.1 200 OK\r\n")
        .unwrap()
        .1
        .split_once("\r\n\r\n")
        .unwrap();
    assert!(first.contains("Content-Length: 15") && first.contains("Retry-After: 1\r\n"));
    assert!(second.starts_with(r#"{"status":"ok"}HTTP/1.1 200 OK"#));
    assert!(second.contains("Transfer-Encoding: chunked"));
    assert!(second.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"));
    let audio = exchange("POST /audio HTTP/1.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    assert!(audio.contains("Content-Type: audio/pcm\r\n"));
    assert!(audio.ends_with("\r\n\r\n4\r\nABCD\r\n2\r\nEF\r\n0\r\n\r\n"));
    for (raw, want) in [
        (&b""[..], ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(crate::base64(raw), want);
    }
    let big: Vec<u8> = (0..100).map(|i| (i * 37 + 13) as u8).collect();
    assert_eq!(crate::base64(&big).len(), 136);
    assert_eq!(crate::decode_pct("a%20b%2Fc"), "a b/c");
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
    // Upload paths take `max_upload`, also below `max_body`.
    let mut small = Limits::default();
    (small.max_body, small.uploads) = (64, &["/echo"]);
    assert_eq!(small.body_cap("/echo"), 64);
    small.max_upload = Arc::new(|| Some(16));
    let caps = (small.body_cap("/echo"), small.body_cap("/other"));
    assert_eq!(caps, (16, 64));
    let fits = format!(
        "POST /echo HTTP/1.1\r\nConnection: close\r\nContent-Length: 100\r\n\r\n{:100}",
        ""
    );
    assert!(exchange(&fits).contains(r#"{"len":100}"#));
    let (body, upload) = (exchange(cases[0].0), exchange(cases[1].0));
    assert!(body.contains("above 64 bytes"), "{body}");
    assert!(upload.contains("above 128 bytes"), "{upload}");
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
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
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
    let upload = "POST /echo HTTP/1.1\r\nContent-Length: 9000000\r\nExpect: 100-continue";
    let cases = [
        ("GET /health", "200 OK"),
        ("GET /echo", "503 "),
        (upload, "503 "),
    ];
    for (request, status) in cases.into_iter().chain([("GET /health", "503 ")]) {
        let _ = (status == "503 " && request == "GET /health").then(|| drain.close());
        let mut stream = tcp_connect(address).unwrap();
        stream
            .write_all(format!("{request} HTTP/1.1\r\n\r\n").as_bytes())
            .unwrap();
        let mut out = String::new();
        stream.read_to_string(&mut out).unwrap();
        assert!(out.starts_with(&format!("HTTP/1.1 {status}")), "{out}");
    }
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
fn cors_preflight() {
    let mut stream = server(Some("https://app.example"));
    let req = "OPTIONS /stream HTTP/1.1\r\n\r\nGET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
    stream.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 204 No Content\r\n"), "{out}");
    assert!(out.contains("Access-Control-Allow-Origin: https://app.example\r\n"));
    assert!(out.contains("Vary: Origin\r\n"));
    assert!(out.contains("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"));
    assert!(out.contains("HTTP/1.1 200 OK\r\n"));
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
    // The server drains a refused body, so the 401 arrives.
    let mut stream = tcp_connect(address).unwrap();
    let head = "POST /echo HTTP/1.1\r\nx-api-key: bad\r\nContent-Length: 4194304\r\n\r\n";
    stream.write_all(head.as_bytes()).unwrap();
    (0..8).for_each(|_| stream.write_all(&payload).unwrap());
    let out = std::io::read_to_string(stream).unwrap();
    assert!(out.starts_with("HTTP/1.1 401 "), "{out}");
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
    assert!(
        !drain.idle()
            && drain.close()
            && !drain.close()
            && ask("/health").starts_with("HTTP/1.1 503")
    );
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
fn peer_leaves() {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    let route = move |_: &Request| {
        let peer = Peer::current().unwrap();
        tx.send(peer.left()).unwrap();
        for _ in 0..200 {
            if peer.left() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        tx.send(peer.left()).unwrap();
        Response::json(200, &json!({}))
    };
    std::thread::spawn(move || run(listener, Limits::default(), route));
    let mut stream = tcp_connect(address).unwrap();
    stream.write_all(b"GET /work HTTP/1.1\r\n\r\n").unwrap();
    assert!(!rx.recv().unwrap());
    drop(stream);
    assert!(rx.recv().unwrap());
    assert!(Peer::current().is_none());
    // A half-closed one-request client still waits for its answer.
    let mut stream = tcp_connect(address).unwrap();
    stream
        .write_all(b"GET /work HTTP/1.1\r\nConnection: close\r\n\r\n")
        .unwrap();
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    assert!(!rx.recv().unwrap() && !rx.recv().unwrap());
    let mut out = String::new();
    stream.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 200"), "{out}");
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
