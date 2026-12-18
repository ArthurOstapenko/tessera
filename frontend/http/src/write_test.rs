use crate::lib_test::{exchange, server};
use std::io::{Read, Write};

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
    let any = crate::base64_decode_any;
    assert_eq!(any(" aGVs\n bG8= ").unwrap(), b"hello");
    assert!(any("ab=c").is_err() && any("abc").is_err());
    assert_eq!(any("-_8=").unwrap(), [0xfb, 0xff]);
    assert!(crate::base64_decode("-_8=").is_err());
    let big: Vec<u8> = (0..300_000usize).map(|i| (i * 31 + 7) as u8).collect();
    assert_eq!(crate::base64_decode(&crate::base64(&big)).unwrap(), big);
    assert_eq!(crate::decode_pct("a%20b%2Fc"), "a b/c");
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
