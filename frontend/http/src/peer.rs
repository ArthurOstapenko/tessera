//! The client of a routed request, and whether it left.

use std::cell::RefCell;
use std::io::{self, ErrorKind};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

thread_local! {
    /// The connection this thread routes requests from.
    pub(crate) static ROUTING: RefCell<Option<Peer>> = const { RefCell::new(None) };
}

/// The client of a request, to learn whether it left.
#[derive(Clone)]
pub struct Peer(Arc<Client>);

struct Client {
    stream: TcpStream,
    /// The request said `Connection: close`: FIN may be half-close.
    single: AtomicBool,
    /// The client left. Resets show once, so this latches.
    gone: AtomicBool,
}

impl Peer {
    pub(crate) fn new(stream: TcpStream) -> Self {
        let single = AtomicBool::new(false);
        let gone = AtomicBool::new(false);
        Peer(Arc::new(Client {
            stream,
            single,
            gone,
        }))
    }

    /// The next answer is to a request with `close` set.
    pub(crate) fn answers(&self, close: bool) {
        self.0.single.store(close, Ordering::Relaxed);
    }

    /// The client whose request this thread routes, if any.
    pub fn current() -> Option<Peer> {
        ROUTING.with(|r| r.borrow().clone())
    }

    /// Whether the client left: reset, or FIN on keep-alive.
    pub fn left(&self) -> bool {
        let client = &self.0;
        if !client.gone.load(Ordering::Relaxed) && self.closed() {
            client.gone.store(true, Ordering::Relaxed);
        }
        client.gone.load(Ordering::Relaxed)
    }

    /// Peeks one byte, reading nothing. Linux also polls hang-ups.
    #[cfg(unix)]
    fn closed(&self) -> bool {
        use std::os::fd::AsRawFd;
        let fd = self.0.stream.as_raw_fd();
        let fin = || !self.0.single.load(Ordering::Relaxed);
        let mut byte = 0u8;
        let peek = libc::MSG_PEEK | libc::MSG_DONTWAIT;
        // A one-byte peek into a live local buffer.
        let got = unsafe { libc::recv(fd, (&raw mut byte).cast(), 1, peek) };
        match got {
            0 => fin(),
            ..0 => io::Error::last_os_error().kind() != ErrorKind::WouldBlock,
            // Bytes wait: a hang-up behind them shows in a poll.
            _ => hung_up(fd).is_some_and(|reset| reset || fin()),
        }
    }

    /// Never known outside Unix.
    #[cfg(not(unix))]
    fn closed(&self) -> bool {
        false
    }
}

/// `Some(reset)` once the peer hung up, where Linux tells.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn hung_up(fd: std::os::fd::RawFd) -> Option<bool> {
    let events = libc::POLLRDHUP;
    let mut poll = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    // One live descriptor, no wait.
    let ready = unsafe { libc::poll(&mut poll, 1, 0) };
    let reset = poll.revents & (libc::POLLERR | libc::POLLHUP) != 0;
    (ready > 0 && (reset || poll.revents & events != 0)).then_some(reset)
}

/// Unknown on other Unix systems.
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn hung_up(_fd: std::os::fd::RawFd) -> Option<bool> {
    None
}
