//! The client of a routed request, and whether it left.

use std::cell::RefCell;
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::Cancel;

/// Interval between socket disconnect probes during silent waits.
pub(crate) const DISCONNECT_POLL: Duration = Duration::from_millis(50);

thread_local! {
    /// The client of the request this thread routes.
    pub(crate) static ROUTING: RefCell<Option<Peer>> = const { RefCell::new(None) };
}

/// Tracks client disconnect for one HTTP request.
#[derive(Clone, Default)]
pub struct Peer(Arc<Client>);

#[derive(Default)]
struct Client {
    stream: Option<TcpStream>,
    /// The request said `Connection: close`: FIN may be half-close.
    single: bool,
    /// Set once the client left. It latches: resets show once.
    cancel: Cancel,
}

impl Peer {
    pub(crate) fn new(stream: Option<TcpStream>, single: bool) -> Self {
        let cancel = Cancel::default();
        Peer(Arc::new(Client {
            stream,
            single,
            cancel,
        }))
    }

    /// The client whose request this thread routes, if any.
    pub fn current() -> Option<Peer> {
        ROUTING.with(|r| r.borrow().clone())
    }

    /// Returns the shared cancellation flag for this request.
    pub fn cancel(&self) -> Cancel {
        self.0.cancel.clone()
    }

    /// Whether the client left: reset, or keep-alive FIN. Sets `cancel`.
    pub fn disconnected(&self) -> bool {
        let client = &self.0;
        if client.cancel.is_set() {
            return true;
        }
        let single = client.single;
        if client
            .stream
            .as_ref()
            .is_some_and(|s| peer_closed(s, single))
        {
            client.cancel.set();
            return true;
        }
        false
    }
}

/// Whether the peer left. With `single`, FIN may be half-close.
#[cfg(unix)]
pub(crate) fn peer_closed(stream: &TcpStream, single: bool) -> bool {
    use std::io::{self, ErrorKind};
    use std::os::fd::AsRawFd;
    let fd = stream.as_raw_fd();
    let mut byte = 0u8;
    let peek = libc::MSG_PEEK | libc::MSG_DONTWAIT;
    // A one-byte peek into a live local buffer.
    let got = unsafe { libc::recv(fd, (&raw mut byte).cast(), 1, peek) };
    match got {
        0 => !single,
        ..0 => !matches!(
            io::Error::last_os_error().kind(),
            ErrorKind::WouldBlock | ErrorKind::Interrupted
        ),
        // Bytes wait: a hang-up behind them shows in a poll.
        _ => hung_up(fd).is_some_and(|reset| reset || !single),
    }
}

#[cfg(windows)]
pub(crate) fn peer_closed(stream: &TcpStream, single: bool) -> bool {
    use std::os::windows::io::AsRawSocket;
    #[repr(C)]
    struct WsaPollFd(usize, i16, i16);
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAPoll(fds: *mut WsaPollFd, nfds: u32, timeout: i32) -> i32;
        fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
    }
    const POLLRDNORM: i16 = 0x0100;
    const POLL_DEAD: i16 = 0x0001 | 0x0002 | 0x0004;
    const MSG_PEEK: i32 = 2;
    let mut fd = WsaPollFd(stream.as_raw_socket() as usize, POLLRDNORM, 0);
    let ready = unsafe { WSAPoll(&mut fd, 1, 0) };
    if ready <= 0 {
        return ready < 0;
    }
    if (fd.2 & POLLRDNORM) != 0 {
        let mut byte = 0u8;
        let got = unsafe { recv(fd.0, &mut byte, 1, MSG_PEEK) };
        return got < 0 || (got == 0 && !single);
    }
    (fd.2 & POLL_DEAD) != 0
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn peer_closed(_stream: &TcpStream, _single: bool) -> bool {
    false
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
