use crate::{Limits, Peer, Request, Response, run};
use serde_json::json;
use std::io::Write;
use tessera_testkit::{tcp_bind, tcp_connect};

/// A half-closed one-request client still waits for its answer.
#[test]
fn half_close_waits() {
    let listener = tcp_bind().unwrap();
    let address = listener.local_addr().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let route = move |_: &Request| {
        let peer = Peer::current().unwrap();
        let gone = (0..20).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            peer.disconnected()
        });
        tx.send(gone).unwrap();
        Response::json(200, &json!({}))
    };
    std::thread::spawn(move || run(listener, Limits::default(), route));
    let mut stream = tcp_connect(address).unwrap();
    write!(stream, "GET /work HTTP/1.1\r\nConnection: close\r\n\r\n").unwrap();
    stream.shutdown(std::net::Shutdown::Write).unwrap();
    assert!(!rx.recv().unwrap());
    let out = std::io::read_to_string(stream).unwrap();
    assert!(out.starts_with("HTTP/1.1 200"), "{out}");
}
