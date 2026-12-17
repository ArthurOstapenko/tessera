use crate::client::{Leave, refusal, stoppable};
use crate::{Drain, Peer};
use std::{io, io::Read, sync::mpsc, time::Duration};
use tessera_testkit::{tcp_bind, tcp_connect};

#[test]
fn refused_cpu_features() {
    assert!(refusal(&[]).is_none());
    let text = refusal(&["adx", "avx2"]).unwrap().to_string();
    assert!(text.contains("adx, avx2") && text.contains("--model"));
}

/// Leaving clients and stopping servers close calls at once.
#[cfg(unix)]
#[test]
fn stops_calls() {
    let (server, client) = (tcp_bind().unwrap(), tcp_bind().unwrap());
    let mut them = Some(tcp_connect(client.local_addr().unwrap()).unwrap());
    let peer = Peer::new(Some(client.accept().unwrap().0), false);
    let url = format!("http://{}/slow", server.local_addr().unwrap());
    let (tx, closed) = mpsc::channel();
    std::thread::spawn(move || {
        for mut call in server.incoming().map(Result::unwrap) {
            let _ = call.read(&mut [0; 4096]);
            match them.take() {
                Some(them) => drop(them),
                None => _ = unsafe { libc::raise(libc::SIGTERM) },
            }
            tx.send(call.read(&mut [0; 1]).ok()).unwrap();
        }
    });
    Drain::catch_stop();
    for peer in [Some(peer), None] {
        let (url, (done, ended)) = (url.clone(), mpsc::channel());
        std::thread::spawn(move || {
            let left = || peer.as_ref().is_some_and(Peer::disconnected) || Drain::stopped();
            let stop = || (!left()).then_some(()).ok_or(io::Error::other("stop"));
            let got = stoppable(("POST", &url, Leave::Cut), |r| r.call().is_ok(), stop);
            done.send(got.is_err()).unwrap();
        });
        assert_eq!(ended.recv_timeout(Duration::from_secs(2)), Ok(true));
        assert_eq!(closed.recv_timeout(Duration::from_secs(2)), Ok(Some(0)));
    }
}
