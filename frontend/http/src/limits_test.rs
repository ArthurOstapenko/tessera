use crate::lib_test::stub;
use crate::limits::{format_limit, too_large};
use crate::{Body, Capped, Drain, Gate, Limits, parse_size, run};
use std::io::Write;
use std::sync::Arc;
use tessera_testkit::{tcp_bind, tcp_connect};

#[test]
fn body_limit_formats() {
    for (raw, want) in [
        ("64", Some(64)),
        ("64B", Some(64)),
        ("2k", Some(2 << 10)),
        ("32M", Some(32 << 20)),
        ("256MiB", Some(256 << 20)),
        ("1G", Some(1 << 30)),
        ("0", None),
        ("0M", None),
        ("", None),
        ("-1", None),
        ("+32M", None),
        ("256 M", None),
        ("999999999999T", None),
    ] {
        assert_eq!(parse_size(raw), want, "{raw}");
    }
    for (n, want) in [
        (1, "1 byte"),
        (64, "64 bytes"),
        (64 << 10, "64 KiB"),
        (32 << 20, "32 MiB"),
        (256 << 20, "256 MiB"),
        (1 << 30, "1 GiB"),
    ] {
        assert_eq!(format_limit(n), want, "{n}");
    }
    let body = |target, limit| -> serde_json::Value {
        match too_large(&Limits::default(), target, limit).body {
            Body::Full { bytes, .. } => serde_json::from_slice(&bytes).unwrap(),
            _ => panic!("no body"),
        }
    };
    let oai = body("/v1/diarize", 32 << 20);
    assert_eq!(oai["error"]["code"], 413);
    assert_eq!(oai["error"]["type"], "ContentTooLargeError");
    assert_eq!(
        oai["error"]["message"],
        "request body exceeds the 32 MiB limit"
    );
    let ant = body("/v1/messages?beta=true", 64);
    assert_eq!(ant["type"], "error");
    assert_eq!(ant["error"]["type"], "request_too_large");
    assert_eq!(
        ant["error"]["message"],
        "request body exceeds the 64 bytes limit"
    );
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
    let asks = ["GET /health", "GET /echo", upload, "GET /health"];
    for (request, status) in asks.into_iter().zip(["200 OK", "503 ", "503 ", "503 "]) {
        let _ = (status == "503 " && request == "GET /health").then(|| drain.close());
        let mut stream = tcp_connect(address).unwrap();
        write!(stream, "{request} HTTP/1.1\r\n\r\n").unwrap();
        let out = std::io::read_to_string(stream).unwrap();
        assert!(out.starts_with(&format!("HTTP/1.1 {status}")), "{out}");
    }
    assert_eq!(crate::REFUSED.get() - refused, 3);
}

#[test]
fn capped_refuses_extra() {
    let gate = Capped::new(2);
    assert!(gate.enter(None) && gate.enter(None));
    assert!(!gate.enter(None));
    gate.leave(None);
    assert!(gate.enter(None));
}
