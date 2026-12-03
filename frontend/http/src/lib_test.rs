use crate::{Body, Capped, Gate, Limits, Request, Response, run};
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::mpsc;
use tessera_testkit::{TCP_TIMEOUT, tcp_bind, tcp_connect};

/// Minimal HTTP routes for protocol tests.
fn stub(r: &Request) -> Response {
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => Response::json(200, &json!({ "status": "ok" })),
        ("POST", "/stream") => {
            let (tx, rx) = mpsc::channel();
            let _ = tx.send(r#"{"ok":true}"#.into());
            let _ = tx.send("[DONE]".into());
            Response {
                status: 200,
                body: Body::Events(rx),
            }
        }
        ("POST", "/echo") => Response::json(200, &json!({ "len": r.body.len() })),
        _ => Response::json(404, &json!({ "error": "not found" })),
    }
}

/// A server on a free loopback port.
fn server(cors: Option<&str>) -> TcpStream {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let limits = Limits {
        max_body: 64,
        head_timeout: TCP_TIMEOUT,
        body_timeout: TCP_TIMEOUT,
        write_timeout: TCP_TIMEOUT,
        cors: cors.map(str::to_string),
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
    assert!(first.contains("Content-Length: 15"));
    assert!(second.starts_with(r#"{"status":"ok"}HTTP/1.1 200 OK"#));
    assert!(second.contains("Transfer-Encoding: chunked"));
    assert!(second.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"));
}

#[test]
fn refused_requests() {
    let cases = [
        (
            "POST /echo HTTP/1.1\r\nContent-Length: 65\r\nExpect: 100-continue\r\n\r\n",
            "413",
        ),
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
        65,
        "a".repeat(65)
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
        max_body: 2 << 20,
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
}
