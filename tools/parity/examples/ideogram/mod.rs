//! Timed rendezvous and full-duplex TCP frames for two ranks.

use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};
use std::{env, mem, thread};
use tessera_tasks::Error;

pub struct Options {
    pub listen: bool,
    pub address: String,
    pub fields: Vec<String>,
    timeout: Duration,
}

impl Options {
    pub fn parse(usage: &str, seconds: u64) -> Result<Option<Self>, Error> {
        let mut args = env::args().skip(1).peekable();
        if args.peek().is_some_and(|s| s == "--help") {
            println!("{usage}");
            return Ok(None);
        }
        let timeout = match args.peek() {
            Some(s) if s == "--timeout-s" => {
                args.next();
                args.next().ok_or("missing timeout")?.parse()?
            }
            _ => seconds,
        };
        if timeout == 0 {
            return Err("timeout must be positive".into());
        }
        let listen = match args.next().as_deref() {
            Some("listen") => true,
            Some("connect") => false,
            _ => return Err(usage.into()),
        };
        Ok(Some(Self {
            listen,
            address: args.next().ok_or(usage)?,
            fields: args.collect(),
            timeout: Duration::from_secs(timeout),
        }))
    }

    fn rendezvous(&self) -> Result<TcpStream, Error> {
        let start = Instant::now();
        let addresses = self.address.to_socket_addrs()?.collect::<Vec<_>>();
        let listener = if self.listen {
            let socket = TcpListener::bind(addresses.as_slice())?;
            socket.set_nonblocking(true)?;
            eprintln!("listening {}", socket.local_addr()?);
            Some(socket)
        } else {
            None
        };
        let mut targets = addresses.iter().cycle();
        loop {
            let left = self.timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(format!("timed out waiting for peer at {}", self.address).into());
            }
            let attempt = match &listener {
                Some(socket) => socket.accept().map(|(stream, _)| stream),
                None => TcpStream::connect_timeout(targets.next().ok_or("no address")?, left),
            };
            match attempt {
                Ok(stream) => return Ok(stream),
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock
                            | ErrorKind::Interrupted
                            | ErrorKind::ConnectionRefused
                    ) =>
                {
                    thread::sleep(left.min(Duration::from_millis(25)));
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    pub fn connect(&self) -> Result<Peer, Error> {
        let socket = self.rendezvous()?;
        socket.set_nonblocking(false)?;
        socket.set_nodelay(true)?;
        socket.set_read_timeout(Some(self.timeout))?;
        socket.set_write_timeout(Some(self.timeout))?;
        let mut writer = socket.try_clone()?;
        let (send, jobs) = mpsc::channel::<(Vec<u8>, usize)>();
        let (done, status) = mpsc::channel();
        thread::Builder::new().spawn(move || {
            for (bytes, len) in jobs {
                let result = writer.write_all(&bytes[..len]);
                if result.is_err() {
                    let _ = writer.shutdown(Shutdown::Both);
                }
                if done.send(result.map(|()| bytes)).is_err() {
                    break;
                }
            }
        })?;
        Ok(Peer {
            socket,
            send,
            status,
        })
    }
}

pub struct Peer {
    socket: TcpStream,
    send: Sender<(Vec<u8>, usize)>,
    status: Receiver<io::Result<Vec<u8>>>,
}

impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.socket.shutdown(Shutdown::Both);
    }
}

impl Peer {
    fn expect(&self, tag: &[u8], what: &str) -> Result<(), Error> {
        let mut remote = vec![0; tag.len()];
        (&self.socket).read_exact(&mut remote)?;
        if remote != tag {
            return Err(format!("ranks disagree on {what}").into());
        }
        Ok(())
    }

    pub fn agree(&self, tag: &[u8], what: &str) -> Result<(), Error> {
        (&self.socket).write_all(tag)?;
        self.expect(tag, what)
    }

    /// Send a frame while receiving its counterpart.
    pub fn exchange(
        &self,
        out: &mut Vec<u8>,
        header: &[u8],
        input: &mut [u8],
    ) -> Result<(), Error> {
        let count = header.len() + input.len();
        if count > out.len() {
            return Err("short outgoing frame".into());
        }
        self.send.send((mem::take(out), count))?;
        let received = self
            .expect(header, "step metadata")
            .and_then(|()| Ok((&self.socket).read_exact(input)?));
        if received.is_err() {
            let _ = self.socket.shutdown(Shutdown::Both);
        }
        let sent = self.status.recv()?;
        received?;
        *out = sent?;
        Ok(())
    }
}
