//! Background mentatd agent link with keepalive and atomic metadata.

use super::wire::{
    Daemon, Frame, Machine, Msg, PROTO, Refusal, Service, WireError, major_matches, read_frame,
    read_frame_body, write_frame,
};
use std::collections::BTreeMap;
use std::io::{ErrorKind, Read};
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Keepalive ping cadence matching mentatd's agent heartbeat.
const PING_INTERVAL: Duration = Duration::from_secs(2);

/// Initial reconnect delay after a failed registration or link drop.
const INITIAL_BACKOFF: Duration = Duration::from_secs(1);

/// Maximum exponential backoff delay between reconnect attempts.
const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// Timeout for registration handshake and keepalive frame I/O.
const IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum metadata entries accepted by mentatd.
const MAX_META_KEYS: usize = 64;

/// Maximum metadata key length accepted by mentatd.
const MAX_META_KEY_LEN: usize = 64;

/// Maximum metadata value bytes accepted by mentatd.
const MAX_META_VALUE_LEN: usize = 1024;

/// Configuration for one background mentat agent registration.
#[derive(Clone, Debug)]
pub(crate) struct AgentConfig {
    pub(crate) daemon: Daemon,
    pub(crate) group: String,
    pub(crate) agent_id: String,
    pub(crate) node_ip: String,
    pub(crate) container: String,
    pub(crate) machine: Machine,
    pub(crate) services: BTreeMap<String, Service>,
    pub(crate) meta: BTreeMap<String, String>,
}

impl AgentConfig {
    /// Builds a compute agent config announcing host GPUs or UMA.
    pub(crate) fn compute(
        daemon: Daemon,
        group: impl Into<String>,
        node_ip: impl Into<String>,
        machine: Machine,
    ) -> Self {
        let group = group.into();
        let node_ip = node_ip.into();
        let suffix = if node_ip.is_empty() {
            "local"
        } else {
            node_ip.as_str()
        };
        Self {
            daemon,
            agent_id: format!("{group}@tessera@{suffix}"),
            group,
            node_ip,
            container: "tessera".into(),
            machine,
            services: BTreeMap::new(),
            meta: BTreeMap::new(),
        }
    }

    /// Builds a GPU-less API agent announcing `services.openai`.
    pub(crate) fn api(
        daemon: Daemon,
        group: impl Into<String>,
        node_ip: impl Into<String>,
        port: u16,
        provider: impl Into<String>,
    ) -> Self {
        let group = group.into();
        let node_ip = node_ip.into();
        let suffix = if node_ip.is_empty() {
            "local"
        } else {
            node_ip.as_str()
        };
        let mut services = BTreeMap::new();
        services.insert("openai".into(), Service::openai(port, provider));
        Self {
            daemon,
            agent_id: format!("{group}@tessera-api@{suffix}"),
            group,
            node_ip,
            container: "tessera-api".into(),
            machine: Machine {
                memory: 0,
                cpus: cpu_count(),
                gpus: Vec::new(),
            },
            services,
            meta: BTreeMap::new(),
        }
    }
}

/// Mutable state shared between callers and the agent thread.
struct State {
    meta: BTreeMap<String, String>,
    service_notes: BTreeMap<String, String>,
    pending_notes: Vec<(String, String)>,
    dirty: bool,
    stopped: bool,
    registered: bool,
    node_id: Option<String>,
    last_error: Option<String>,
}

struct Inner {
    cfg: AgentConfig,
    ping: Duration,
    backoff: Duration,
    max_backoff: Duration,
    state: Mutex<State>,
    wake: Condvar,
}

/// Live mentatd agent held by a background thread.
pub(crate) struct Agent {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
}

impl Agent {
    /// Starts a background agent with default ping and backoff timers.
    pub(crate) fn start(cfg: AgentConfig) -> Self {
        Self::start_with(cfg, PING_INTERVAL, INITIAL_BACKOFF, MAX_BACKOFF)
    }

    /// Starts a background agent with explicit keepalive and backoff timers.
    pub(crate) fn start_with(
        cfg: AgentConfig,
        ping: Duration,
        backoff: Duration,
        max_backoff: Duration,
    ) -> Self {
        let meta = cfg.meta.clone();
        let inner = Arc::new(Inner {
            cfg,
            ping,
            backoff,
            max_backoff,
            state: Mutex::new(State {
                meta,
                service_notes: BTreeMap::new(),
                pending_notes: Vec::new(),
                dirty: false,
                stopped: false,
                registered: false,
                node_id: None,
                last_error: None,
            }),
            wake: Condvar::new(),
        });
        let bg = Arc::clone(&inner);
        let thread = thread::spawn(move || run_loop(&bg));
        Self {
            inner,
            thread: Some(thread),
        }
    }

    /// Updates metadata and triggers connect-before-close re-registration.
    pub(crate) fn set_meta<K, V>(&self, entries: impl IntoIterator<Item = (K, V)>)
    where
        K: Into<String>,
        V: Into<String>,
    {
        let mut st = self.inner.state.lock().expect("agent mutex");
        let mut changed = false;
        for (k, v) in entries {
            let k = k.into();
            let v = v.into();
            if st.meta.get(&k) != Some(&v) {
                st.meta.insert(k, v);
                changed = true;
            }
        }
        if changed {
            st.dirty = true;
            self.inner.wake.notify_all();
        }
    }

    /// Queues an advisory `service_note` frame for an announced service.
    pub(crate) fn service_note(&self, service: impl Into<String>, note: impl Into<String>) {
        let service = service.into();
        let note = note.into();
        let mut st = self.inner.state.lock().expect("agent mutex");
        st.service_notes.insert(service.clone(), note.clone());
        st.pending_notes.push((service, note));
        self.inner.wake.notify_all();
    }

    /// Waits up to `timeout` for registration to succeed.
    pub(crate) fn wait_ready(&self, timeout: Duration) -> bool {
        let guard = self.inner.state.lock().expect("agent mutex");
        let (guard, _) = self
            .inner
            .wake
            .wait_timeout_while(guard, timeout, |s| !s.registered && !s.stopped)
            .expect("agent condvar");
        guard.registered
    }

    /// Node id returned by the latest `agent_register_ok`.
    pub(crate) fn node_id(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .expect("agent mutex")
            .node_id
            .clone()
    }

    /// Most recent registration or link error, if any.
    pub(crate) fn last_error(&self) -> Option<String> {
        self.inner
            .state
            .lock()
            .expect("agent mutex")
            .last_error
            .clone()
    }

    /// Whether the agent currently holds an active daemon link.
    pub(crate) fn is_registered(&self) -> bool {
        self.inner.state.lock().expect("agent mutex").registered
    }

    /// Stops the background thread and closes the registration socket.
    pub(crate) fn stop(&mut self) {
        {
            let mut st = self.inner.state.lock().expect("agent mutex");
            st.stopped = true;
            self.inner.wake.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Reconnect loop with exponential backoff until stopped.
fn run_loop(inner: &Inner) {
    let mut delay = inner.backoff;
    loop {
        let (meta, notes, stopped) = {
            let mut st = inner.state.lock().expect("agent mutex");
            if st.stopped {
                return;
            }
            st.dirty = false;
            st.pending_notes.clear();
            (st.meta.clone(), st.service_notes.clone(), st.stopped)
        };
        if stopped {
            return;
        }
        match register_link(&inner.cfg, &meta, &notes) {
            Ok((sock, node_id)) => {
                {
                    let mut st = inner.state.lock().expect("agent mutex");
                    st.registered = true;
                    st.node_id = Some(node_id);
                    st.last_error = None;
                    inner.wake.notify_all();
                }
                delay = inner.backoff;
                match hold(inner, sock) {
                    Ok(()) => return,
                    Err(err) => record_error(inner, err),
                }
            }
            Err(err) => record_error(inner, err),
        }
        let guard = inner.state.lock().expect("agent mutex");
        let (guard, _) = inner
            .wake
            .wait_timeout_while(guard, delay, |s| !s.stopped)
            .expect("agent condvar");
        if guard.stopped {
            return;
        }
        delay = delay.saturating_mul(2).min(inner.max_backoff);
    }
}

/// Records an error and marks the agent unregistered.
fn record_error(inner: &Inner, err: WireError) {
    let mut st = inner.state.lock().expect("agent mutex");
    st.registered = false;
    st.last_error = Some(err.to_string());
    inner.wake.notify_all();
}

/// Holds the socket, sending pings and updating metadata.
fn hold(inner: &Inner, mut sock: TcpStream) -> Result<(), WireError> {
    loop {
        let action = {
            let guard = inner.state.lock().expect("agent mutex");
            let (mut st, _) = inner
                .wake
                .wait_timeout_while(guard, inner.ping, |s| {
                    !s.stopped && !s.dirty && s.pending_notes.is_empty()
                })
                .expect("agent condvar");
            if st.stopped {
                Action::Stop
            } else if st.dirty {
                st.dirty = false;
                st.pending_notes.clear();
                Action::Replace(st.meta.clone(), st.service_notes.clone())
            } else if !st.pending_notes.is_empty() {
                Action::Notes(std::mem::take(&mut st.pending_notes))
            } else {
                Action::Ping
            }
        };
        match action {
            Action::Stop => {
                let _ = sock.shutdown(Shutdown::Both);
                return Ok(());
            }
            Action::Replace(meta, notes) => {
                let (fresh, node_id) = register_link(&inner.cfg, &meta, &notes)?;
                let old = std::mem::replace(&mut sock, fresh);
                {
                    let mut st = inner.state.lock().expect("agent mutex");
                    st.node_id = Some(node_id);
                    st.last_error = None;
                    inner.wake.notify_all();
                }
                let _ = old.shutdown(Shutdown::Both);
            }
            Action::Notes(notes) => {
                sock.set_write_timeout(Some(IO_TIMEOUT))?;
                for (service, note) in notes {
                    let frame = Frame::new(0, Msg::ServiceNote { service, note });
                    write_frame(&mut sock, &frame, &[])?;
                }
            }
            Action::Ping => {
                sock.set_write_timeout(Some(IO_TIMEOUT))?;
                write_frame(&mut sock, &Frame::new(0, Msg::Ping), &[])?;
                drain_frames(&mut sock)?;
            }
        }
    }
}

enum Action {
    Stop,
    Replace(BTreeMap<String, String>, BTreeMap<String, String>),
    Notes(Vec<(String, String)>),
    Ping,
}

/// Dials mentatd, sends `agent_register`, and validates `agent_register_ok`.
fn register_link(
    cfg: &AgentConfig,
    meta: &BTreeMap<String, String>,
    notes: &BTreeMap<String, String>,
) -> Result<(TcpStream, String), WireError> {
    let mut sock = cfg.daemon.connect(cfg.daemon.port(), IO_TIMEOUT)?;
    sock.set_read_timeout(Some(IO_TIMEOUT))?;
    sock.set_write_timeout(Some(IO_TIMEOUT))?;
    let frame = build_register(cfg, meta, notes);
    write_frame(&mut sock, &frame, &[])?;
    match read_frame(&mut sock)? {
        Some((
            Frame {
                msg: Msg::AgentRegisterOk { proto, node_id },
                ..
            },
            _,
        )) => {
            if !major_matches(&proto) {
                return Err(WireError::Protocol(format!(
                    "daemon speaks {proto:?}, tessera speaks {PROTO:?}"
                )));
            }
            Ok((sock, node_id))
        }
        Some((
            Frame {
                msg:
                    Msg::Err {
                        error,
                        code,
                        head,
                        proto,
                    },
                ..
            },
            _,
        )) => Err(WireError::Refused(Refusal {
            error,
            code,
            head,
            proto,
        })),
        Some((other, _)) => Err(WireError::Protocol(format!(
            "expected agent_register_ok, got {:?}",
            other.msg
        ))),
        None => Err(std::io::Error::new(ErrorKind::UnexpectedEof, "daemon closed link").into()),
    }
}

/// Constructs an `agent_register` frame with bounded metadata.
fn build_register(
    cfg: &AgentConfig,
    meta: &BTreeMap<String, String>,
    notes: &BTreeMap<String, String>,
) -> Frame {
    let mut services = cfg.services.clone();
    for (name, note) in notes {
        if let Some(svc) = services.get_mut(name) {
            svc.note = note.clone();
        }
    }
    Frame::new(
        1,
        Msg::AgentRegister {
            proto: PROTO.into(),
            agent_id: cfg.agent_id.clone(),
            group: cfg.group.clone(),
            node_ip: cfg.node_ip.clone(),
            container: cfg.container.clone(),
            pid: std::process::id(),
            machine: cfg.machine.clone(),
            services,
            resume: Vec::new(),
            unacked_refs: Vec::new(),
            meta: bound_meta(meta),
        },
    )
}

/// Reads buffered daemon frames non-blockingly and answers pings.
fn drain_frames(sock: &mut TcpStream) -> Result<(), WireError> {
    loop {
        match try_read_frame(sock)? {
            TryFrame::Empty => return Ok(()),
            TryFrame::Closed => {
                return Err(
                    std::io::Error::new(ErrorKind::UnexpectedEof, "daemon closed link").into(),
                );
            }
            TryFrame::Frame(frame) if matches!(frame.msg, Msg::Ping) => {
                sock.set_write_timeout(Some(IO_TIMEOUT))?;
                write_frame(sock, &Frame::new(frame.req, Msg::Pong), &[])?;
            }
            TryFrame::Frame(_) => {}
        }
    }
}

enum TryFrame {
    Empty,
    Closed,
    Frame(Box<Frame>),
}

/// Reads one frame if bytes are ready without blocking.
fn try_read_frame(sock: &mut TcpStream) -> Result<TryFrame, WireError> {
    sock.set_nonblocking(true)?;
    let mut first = [0u8; 1];
    let got = match sock.read(&mut first) {
        Ok(0) => {
            let _ = sock.set_nonblocking(false);
            return Ok(TryFrame::Closed);
        }
        Ok(1) => true,
        Ok(_) => unreachable!(),
        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => false,
        Err(e) => {
            let _ = sock.set_nonblocking(false);
            return Err(e.into());
        }
    };
    sock.set_nonblocking(false)?;
    if !got {
        return Ok(TryFrame::Empty);
    }
    sock.set_read_timeout(Some(IO_TIMEOUT))?;
    let mut rest = [0u8; 7];
    sock.read_exact(&mut rest)?;
    let mut lens = [0u8; 8];
    lens[0] = first[0];
    lens[1..8].copy_from_slice(&rest);
    let (frame, _) = read_frame_body(sock, lens)?;
    Ok(TryFrame::Frame(Box::new(frame)))
}

/// Applies mentatd's key, count, and value byte limits to metadata.
fn bound_meta(meta: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in meta {
        if out.len() >= MAX_META_KEYS {
            break;
        }
        if valid_key(k) {
            out.insert(k.clone(), trim_utf8(v, MAX_META_VALUE_LEN));
        }
    }
    out
}

/// Checks mentatd's metadata key charset and length limits.
fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_META_KEY_LEN
        && key
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
}

/// Truncates `text` to at most `limit` UTF-8 bytes.
fn trim_utf8(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let mut end = limit;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// Returns logical CPU count, defaulting to one.
fn cpu_count() -> u32 {
    thread::available_parallelism().map_or(1, |n| n.get() as u32)
}
