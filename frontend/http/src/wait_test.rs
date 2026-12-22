use crate::lib_test::server;
use std::io::{Read, Write};
use std::time::Duration;
use tessera_testkit::tcp_timeouts;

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
