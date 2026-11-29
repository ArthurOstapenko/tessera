use crate::{peer_error, shm, sockets_within, transient};
use std::io::{self, ErrorKind, Write};
use std::net::SocketAddr;
use std::sync::atomic::AtomicBool;
use std::time::Duration;
use tessera_engine::comm::{Error, Shm, Transport};
use tessera_testkit::{tcp_bind, tcp_connect};

/// Rank 1 skips a stale file for rank 0's.
#[test]
fn shm_joins() {
    let path = tessera_testkit::scratch(&format!("join-{}", std::process::id()));
    let stale = std::fs::File::create(&path).unwrap();
    stale.set_len(Shm::room(2, 16) as u64 + 2).unwrap();
    std::thread::scope(|s| {
        let late = s.spawn(|| shm(&path, 1, 2, 16).unwrap());
        std::thread::sleep(Duration::from_millis(20));
        let mut first = shm(&path, 0, 2, 16).unwrap();
        let mut late = late.join().unwrap();
        let a = s.spawn(move || first.exchange(&[7]).unwrap());
        assert_eq!(late.exchange(&[8]).unwrap(), [vec![7], vec![8]]);
        assert_eq!(a.join().unwrap(), [vec![7], vec![8]]);
    });
    assert!(!path.exists());
}

/// Handshake rejects sandbox errors, aborts and stalled peers.
#[test]
fn sockets_fast_fails() {
    for kind in [ErrorKind::ConnectionRefused, ErrorKind::Interrupted] {
        assert!(transient(&io::Error::from(kind)));
    }
    for kind in [
        ErrorKind::PermissionDenied,
        ErrorKind::AddrNotAvailable,
        ErrorKind::NetworkUnreachable,
        ErrorKind::HostUnreachable,
        ErrorKind::TimedOut,
    ] {
        assert!(!transient(&io::Error::from(kind)));
    }
    let short = Duration::from_millis(30);
    let listener = tcp_bind().unwrap();
    let addr = listener.local_addr().unwrap();
    let addrs = [addr, addr];
    let abort = AtomicBool::new(true);
    let aborted = sockets_within(
        0,
        listener.try_clone().unwrap(),
        &addrs,
        short,
        Some(&abort),
    );
    assert!(matches!(aborted, Err(Error::Io(e)) if e.kind() == ErrorKind::ConnectionAborted));
    let timed = sockets_within(0, listener.try_clone().unwrap(), &addrs, short, None);
    let Err(Error::Io(e)) = timed else {
        panic!("expected io error");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    assert!(
        msg.contains("rank 0 timed out after 30ms accepting peers on"),
        "{msg}"
    );
    assert!(msg.contains(&format!("rank 1 at {addr}")), "{msg}");
    // A silent peer must not hang the 4-byte rank read.
    let _silent = tcp_connect(addr).unwrap();
    let stalled = sockets_within(0, listener, &addrs, short, None);
    let Err(Error::Io(e)) = stalled else {
        panic!("expected io error");
    };
    assert!(matches!(
        e.kind(),
        ErrorKind::TimedOut | ErrorKind::WouldBlock
    ));
    let msg = e.to_string();
    assert!(
        msg.contains("rank 0 timed out after 30ms reading handshake from"),
        "{msg}"
    );
    assert!(msg.contains(&format!("rank 1 at {addr}")), "{msg}");
}

/// Timeout errors name the rank, operation, missing peer, and wait.
#[test]
fn timeout_diagnostics() {
    let short = Duration::from_millis(30);
    // Rank 0 accepts rank 1, then misses rank 2.
    let listener = tcp_bind().unwrap();
    let addr0 = listener.local_addr().unwrap();
    let addr1: SocketAddr = "127.0.0.1:7101".parse().unwrap();
    let addr2: SocketAddr = "127.0.0.1:7102".parse().unwrap();
    let mut peer1 = tcp_connect(addr0).unwrap();
    peer1.write_all(&1u32.to_le_bytes()).unwrap();
    let Err(Error::Io(e)) = sockets_within(0, listener, &[addr0, addr1, addr2], short, None) else {
        panic!("expected accept timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    assert!(
        msg.contains(&format!(
            "rank 0 timed out after 30ms accepting peers on {addr0}"
        )),
        "{msg}"
    );
    assert!(msg.contains("rank 2 at 127.0.0.1:7102"), "{msg}");
    assert!(!msg.contains("rank 1 at"), "{msg}");
    // Rank 1 times out calling a closed port.
    let closed = tcp_bind().unwrap();
    let closed_addr = closed.local_addr().unwrap();
    drop(closed);
    let l1 = tcp_bind().unwrap();
    let a1 = l1.local_addr().unwrap();
    let Err(Error::Io(e)) = sockets_within(1, l1, &[closed_addr, a1], short, None) else {
        panic!("expected connect timeout");
    };
    assert_eq!(e.kind(), ErrorKind::TimedOut);
    let msg = e.to_string();
    assert!(
        msg.contains(&format!(
            "rank 1 timed out after 30ms connecting to rank 0 at {closed_addr}"
        )),
        "{msg}"
    );
    // Handshake write timeout formatting.
    let write_err = peer_error(
        io::Error::from(ErrorKind::TimedOut),
        2,
        "writing handshake to",
        "rank 0 at 10.0.0.1:7100",
        Duration::from_secs(10),
        None,
    );
    assert_eq!(write_err.kind(), ErrorKind::TimedOut);
    assert_eq!(
        write_err.to_string(),
        "rank 2 timed out after 10s writing handshake to rank 0 at 10.0.0.1:7100"
    );
}
