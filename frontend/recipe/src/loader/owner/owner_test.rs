use super::{process, verify};
use crate::loader::Client;
use std::io::Read;
use std::net::{Ipv4Addr, TcpListener, TcpStream};

#[test]
fn rejects_reused_pid() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let pid = std::process::id();
    let (_, created) = process(pid).unwrap();
    let stream = TcpStream::connect(addr).unwrap();
    let _server = listener.accept().unwrap();
    verify(&stream, (pid, created)).unwrap();
    let client = Client {
        addr: addr.to_string(),
        token: Some("secret".into()),
        owner: Some((pid, created + 1)),
    };
    assert!(client.catalog().is_err());
    let (mut server, _) = listener.accept().unwrap();
    assert_eq!(server.read(&mut [0]).unwrap(), 0);
}
