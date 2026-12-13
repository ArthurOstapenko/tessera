//! Native mentatd TCP framing, HTTP status, and wire types.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Default mentatd control port. HTTP runs on port plus one.
pub(crate) const DEFAULT_PORT: u16 = 6379;

/// Maximum bytes allowed for a frame header or payload.
pub(crate) const MAX_FRAME: u32 = 256 * 1024 * 1024;

/// Wire protocol version spoken by this client.
pub(crate) const PROTO: &str = "0.99";

/// Majors accepted together during the 0.99 to 1.0 cutover.
const CUTOVER: [&str; 2] = ["0", "1"];

/// Maximum bytes read from HTTP status headers.
const MAX_HTTP_HEAD: usize = 64 * 1024;

/// Maximum bytes read from an HTTP status body.
const HTTP_LIMIT: usize = 32 * 1024 * 1024;

/// Timeout for local HTTP status requests.
const HTTP_TIMEOUT: Duration = Duration::from_secs(5);

/// Timeout for TCP client status requests.
const TCP_TIMEOUT: Duration = Duration::from_secs(10);

/// Whether a peer wire version matches our major version.
pub(crate) fn major_matches(peer: &str) -> bool {
    match (major(PROTO), major(peer)) {
        (Some(a), Some(b)) => a == b || (CUTOVER.contains(&a) && CUTOVER.contains(&b)),
        _ => false,
    }
}

/// Extracts a normalized major version from `major.minor` text.
fn major(ver: &str) -> Option<&str> {
    let (maj, rest) = ver.split_once('.')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(maj) || !digits(rest) {
        return None;
    }
    let trimmed = maj.trim_start_matches('0');
    Some(if trimmed.is_empty() { "0" } else { trimmed })
}

/// Machine-readable daemon error codes returned in `err` frames.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ErrorCode {
    UnsolvableClaim,
    NotHead,
    NoHead,
    ShapeConflict,
    BadShape,
    UnknownMessage,
    BadClaimName,
    ProtoMismatch,
    AgentRefused,
    Other(String),
}

impl ErrorCode {
    /// Maps a wire `code` string to a typed error code.
    pub(crate) fn parse(code: &str) -> Self {
        match code {
            "unsolvable_claim" => Self::UnsolvableClaim,
            "not_head" => Self::NotHead,
            "no_head" => Self::NoHead,
            "shape_conflict" => Self::ShapeConflict,
            "bad_shape" => Self::BadShape,
            "unknown_message" => Self::UnknownMessage,
            "bad_claim_name" => Self::BadClaimName,
            "proto_mismatch" => Self::ProtoMismatch,
            "agent_refused" => Self::AgentRefused,
            other => Self::Other(other.to_string()),
        }
    }

    /// Wire code string for logging or diagnostics.
    pub(crate) fn as_str(&self) -> &str {
        match self {
            Self::UnsolvableClaim => "unsolvable_claim",
            Self::NotHead => "not_head",
            Self::NoHead => "no_head",
            Self::ShapeConflict => "shape_conflict",
            Self::BadShape => "bad_shape",
            Self::UnknownMessage => "unknown_message",
            Self::BadClaimName => "bad_claim_name",
            Self::ProtoMismatch => "proto_mismatch",
            Self::AgentRefused => "agent_refused",
            Self::Other(code) => code.as_str(),
        }
    }

    /// Whether a claim loop should retry this refusal code.
    pub(crate) fn is_retryable(&self) -> bool {
        matches!(self, Self::UnsolvableClaim | Self::NotHead | Self::NoHead)
    }
}

/// Daemon refusal payload carrying human text and structured fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) error: String,
    pub(crate) code: String,
    pub(crate) head: String,
    pub(crate) proto: String,
}

impl Refusal {
    /// Typed error code for this refusal.
    pub(crate) fn code_kind(&self) -> ErrorCode {
        ErrorCode::parse(&self.code)
    }
}

/// Transport, framing, serialization, or daemon refusal error.
#[derive(Debug)]
pub(crate) enum WireError {
    Io(io::Error),
    Json(serde_json::Error),
    Protocol(String),
    Refused(Refusal),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "mentat I/O error: {e}"),
            Self::Json(e) => write!(f, "mentat JSON error: {e}"),
            Self::Protocol(msg) => write!(f, "mentat protocol error: {msg}"),
            Self::Refused(r) if r.code.is_empty() => write!(f, "mentat refused: {}", r.error),
            Self::Refused(r) => write!(f, "mentat refused ({}): {}", r.code, r.error),
        }
    }
}

impl std::error::Error for WireError {}

impl From<io::Error> for WireError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for WireError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

/// Framed wire header with correlation id and tagged message.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Frame {
    #[serde(default)]
    pub(crate) req: u64,
    #[serde(flatten)]
    pub(crate) msg: Msg,
}

impl Frame {
    /// Creates a new wire frame with correlation id `req`.
    pub(crate) fn new(req: u64, msg: Msg) -> Self {
        Self { req, msg }
    }
}

/// Tagged mentatd wire message variants used by tessera.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub(crate) enum Msg {
    Hello {
        proto: String,
        client_id: String,
        group: String,
        session: bool,
        kind: String,
        #[serde(default)]
        node_ip: String,
    },
    HelloOk {
        proto: String,
        #[serde(default)]
        node_id: String,
        #[serde(default)]
        node_ip: String,
        #[serde(default)]
        control_addr: String,
        #[serde(default)]
        head_node_id: String,
    },
    Status {
        group: Option<String>,
    },
    StatusOk {
        snapshot: Value,
    },
    Claim {
        name: String,
        shape: Value,
    },
    ClaimOk {
        name: String,
        generation: u64,
        head_node_id: String,
        view: Value,
    },
    AgentRegister {
        proto: String,
        agent_id: String,
        group: String,
        node_ip: String,
        container: String,
        pid: u32,
        machine: Machine,
        #[serde(default)]
        services: BTreeMap<String, Service>,
        #[serde(default)]
        resume: Vec<Value>,
        #[serde(default)]
        unacked_refs: Vec<String>,
        #[serde(default)]
        meta: BTreeMap<String, String>,
    },
    AgentRegisterOk {
        proto: String,
        #[serde(default)]
        node_id: String,
    },
    ServiceNote {
        service: String,
        note: String,
    },
    Ping,
    Pong,
    Err {
        error: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        code: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        head: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        proto: String,
    },
    #[serde(other)]
    Unknown,
}

/// Host memory, CPU count, and GPUs for an agent.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Machine {
    pub(crate) memory: u64,
    pub(crate) cpus: u32,
    pub(crate) gpus: Vec<Gpu>,
}

/// Single GPU descriptor reported in `agent_register`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Gpu {
    pub(crate) index: u32,
    pub(crate) vendor: String,
    pub(crate) name: String,
    pub(crate) memory: u64,
    pub(crate) uma: bool,
}

/// Endpoint announced by an agent for `mentatd-serve` routing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Service {
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) path: String,
    pub(crate) provider: String,
    pub(crate) note: String,
}

impl Service {
    /// Port-form OpenAI endpoint resolved against node addresses.
    pub(crate) fn openai(port: u16, provider: impl Into<String>) -> Self {
        Self {
            host: String::new(),
            port,
            path: "/v1".into(),
            provider: provider.into(),
            note: String::new(),
        }
    }
}

/// Cluster snapshot from HTTP `/status` or TCP `status_ok`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Snapshot {
    pub(crate) proto: String,
    pub(crate) node_id: String,
    pub(crate) node_ip: String,
    pub(crate) hostname: String,
    pub(crate) control_port: u16,
    pub(crate) head_node_id: String,
    pub(crate) head_generation: u64,
    pub(crate) seq: u64,
    pub(crate) boot_id: String,
    pub(crate) addrs: Vec<String>,
    pub(crate) addr_tags: BTreeMap<String, Vec<String>>,
    pub(crate) addr_ifaces: BTreeMap<String, String>,
    pub(crate) addr_macs: BTreeMap<String, String>,
    pub(crate) macs: Vec<String>,
    pub(crate) islands: Vec<Island>,
    pub(crate) peers: BTreeMap<String, PeerRow>,
    pub(crate) groups: BTreeMap<String, GroupRow>,
}

/// Mutually reachable island of nodes reported by mentatd.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Island {
    pub(crate) nodes: Vec<String>,
    pub(crate) addrs: BTreeMap<String, String>,
}

/// One remote daemon row in `Snapshot::peers`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct PeerRow {
    pub(crate) node_ip: String,
    pub(crate) link_ip: String,
    pub(crate) addrs: Vec<String>,
    pub(crate) addr_tags: BTreeMap<String, Vec<String>>,
    pub(crate) addr_ifaces: BTreeMap<String, String>,
    pub(crate) addr_macs: BTreeMap<String, String>,
    pub(crate) macs: Vec<String>,
    pub(crate) control_port: u16,
    pub(crate) http_port: u16,
    pub(crate) alive: bool,
    pub(crate) stale: bool,
    pub(crate) last_seen_ms: u64,
    pub(crate) dead_since_ms: Option<u64>,
    pub(crate) probes: BTreeMap<String, BTreeMap<String, ProbeRow>>,
}

/// One local-to-remote reachability probe result.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ProbeRow {
    pub(crate) ok: bool,
    pub(crate) rtt_ms: u64,
    pub(crate) last_ok_ms: Option<u64>,
    pub(crate) error: String,
    pub(crate) neighbour_mac: Option<String>,
    pub(crate) direct: Option<bool>,
}

/// Group-scoped claims and agents from the head snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct GroupRow {
    pub(crate) claims: BTreeMap<String, ClaimRow>,
    pub(crate) agents: BTreeMap<String, AgentRow>,
    pub(crate) gpus_total: usize,
    pub(crate) gpus_used: usize,
}

/// Summary row for an active claim on the head.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ClaimRow {
    pub(crate) generation: u64,
    pub(crate) holders: Vec<String>,
    pub(crate) sets: BTreeMap<String, usize>,
}

/// Registered agent row inside `GroupRow::agents`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct AgentRow {
    pub(crate) node_ip: String,
    pub(crate) node_id: String,
    pub(crate) container: String,
    pub(crate) alive: bool,
    pub(crate) degraded: bool,
    pub(crate) gone_since_ms: Option<u64>,
    pub(crate) machine: Machine,
    pub(crate) gpus_free: Vec<u32>,
    pub(crate) services: BTreeMap<String, Service>,
    pub(crate) meta: BTreeMap<String, String>,
    pub(crate) pid: u32,
}

/// Count or per-node GPU bundle list in a claim set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum Bundles {
    Count(u32),
    PerNode(Vec<u32>),
}

impl Default for Bundles {
    fn default() -> Self {
        Self::Count(0)
    }
}

/// One node set requested in a topology claim.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ClaimSet {
    pub(crate) name: String,
    pub(crate) bundles: Bundles,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) link: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) layout: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) ports: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_hops: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) vendor: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) nodes: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) exclude_nodes: Vec<String>,
}

/// Link requirement between two claim sets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ClaimBetween {
    pub(crate) from: String,
    pub(crate) to: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) link: String,
}

/// Topology claim shape sent in `Msg::Claim`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct ClaimShape {
    pub(crate) sets: Vec<ClaimSet>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) between: Vec<ClaimBetween>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) driver: String,
}

impl ClaimShape {
    /// RDMA ring claim shape ignoring the claimant node.
    pub(crate) fn ring(bundles: u32) -> Self {
        Self {
            sets: vec![ClaimSet {
                name: "ring".into(),
                bundles: Bundles::Count(bundles),
                link: "rdma".into(),
                layout: "ring".into(),
                ..ClaimSet::default()
            }],
            between: Vec::new(),
            driver: "ignore".into(),
        }
    }

    /// Diagnostic RDMA `any` claim shape ignoring the claimant node.
    pub(crate) fn any(bundles: u32) -> Self {
        Self {
            sets: vec![ClaimSet {
                name: "ring".into(),
                bundles: Bundles::Count(bundles),
                link: "rdma".into(),
                layout: "any".into(),
                ..ClaimSet::default()
            }],
            between: Vec::new(),
            driver: "ignore".into(),
        }
    }
}

/// Fewest-hop node paths keyed by source and target node id.
pub(crate) type Paths = BTreeMap<String, BTreeMap<String, Vec<Vec<String>>>>;

/// Solved claim topology view returned inside `claim_ok`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct View {
    pub(crate) sets: BTreeMap<String, Vec<Member>>,
    pub(crate) between: Vec<BetweenLink>,
    pub(crate) links: BTreeMap<String, Vec<LinkFact>>,
    pub(crate) paths: BTreeMap<String, Paths>,
    pub(crate) layouts: BTreeMap<String, String>,
}

/// One placed node inside a solved claim set.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Member {
    pub(crate) node: String,
    pub(crate) host: String,
    pub(crate) vendor: String,
    pub(crate) bind: String,
    pub(crate) iface: Option<String>,
    pub(crate) tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) prev: Option<Neighbor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) next: Option<Neighbor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) hub: Option<Neighbor>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) leaves: Vec<Neighbor>,
}

/// Directed neighbor link in a ring, line, or star.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Neighbor {
    pub(crate) node: String,
    pub(crate) host: String,
    pub(crate) addr: String,
    pub(crate) bind: String,
    pub(crate) iface: Option<String>,
}

/// Solved link connecting two claim sets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct BetweenLink {
    pub(crate) from: BetweenEnd,
    pub(crate) to: BetweenEnd,
    pub(crate) rtt_ms: u64,
}

/// One endpoint of a solved inter-set link.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct BetweenEnd {
    pub(crate) set: String,
    pub(crate) node: String,
    pub(crate) host: String,
    pub(crate) addr: String,
    pub(crate) iface: Option<String>,
}

/// Direct probed link between two members in a claim view.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct LinkFact {
    pub(crate) a: LinkEnd,
    pub(crate) b: LinkEnd,
    pub(crate) rtt_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) share: Option<f64>,
}

/// One endpoint of a direct link in `View::links`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct LinkEnd {
    pub(crate) node: String,
    pub(crate) host: String,
    pub(crate) addr: String,
    pub(crate) iface: Option<String>,
    pub(crate) port: String,
}

/// Writes one length-prefixed JSON header and payload, then flushes.
pub(crate) fn write_frame<W: Write>(
    w: &mut W,
    frame: &Frame,
    payload: &[u8],
) -> Result<(), WireError> {
    let header = serde_json::to_vec(frame)?;
    if header.len() > MAX_FRAME as usize || payload.len() > MAX_FRAME as usize {
        return Err(WireError::Protocol("frame exceeds MAX_FRAME".into()));
    }
    w.write_all(&(header.len() as u32).to_le_bytes())?;
    w.write_all(&(payload.len() as u32).to_le_bytes())?;
    w.write_all(&header)?;
    w.write_all(payload)?;
    w.flush()?;
    Ok(())
}

/// Reads the next framed message, returning `None` on clean EOF.
pub(crate) fn read_frame<R: Read>(r: &mut R) -> Result<Option<(Frame, Vec<u8>)>, WireError> {
    let mut lens = [0u8; 8];
    if !read_exact_eof(r, &mut lens)? {
        return Ok(None);
    }
    read_frame_body(r, lens).map(Some)
}

/// Reads header and payload bytes after the 8-byte length prefix.
pub(crate) fn read_frame_body<R: Read>(
    r: &mut R,
    lens: [u8; 8],
) -> Result<(Frame, Vec<u8>), WireError> {
    let hlen = u32::from_le_bytes([lens[0], lens[1], lens[2], lens[3]]);
    let plen = u32::from_le_bytes([lens[4], lens[5], lens[6], lens[7]]);
    if hlen > MAX_FRAME || plen > MAX_FRAME {
        return Err(WireError::Protocol(format!(
            "frame over {MAX_FRAME} bytes: header={hlen} payload={plen}"
        )));
    }
    let mut header = vec![0u8; hlen as usize];
    r.read_exact(&mut header)?;
    let mut payload = vec![0u8; plen as usize];
    r.read_exact(&mut payload)?;
    let frame: Frame = serde_json::from_slice(&header)?;
    Ok((frame, payload))
}

/// Reads `buf`, returning `false` only on EOF before byte zero.
fn read_exact_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => return Err(io::Error::new(ErrorKind::UnexpectedEof, "EOF mid-frame")),
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Endpoint of a local or remote `mentatd` daemon.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Daemon {
    host: String,
    port: u16,
}

impl Daemon {
    /// Parses `host`, `host:port`, or `[ipv6]:port` with default 6379.
    pub(crate) fn parse(spec: &str) -> Result<Self, WireError> {
        let raw = spec.trim();
        let (host, port) = if raw.is_empty() {
            ("127.0.0.1", DEFAULT_PORT)
        } else if let Some(rest) = raw.strip_prefix('[') {
            let (h, tail) = rest
                .split_once(']')
                .ok_or_else(|| WireError::Protocol(format!("unclosed bracket in {spec:?}")))?;
            let p = match tail {
                "" => DEFAULT_PORT,
                t => parse_port(
                    t.strip_prefix(':')
                        .ok_or_else(|| WireError::Protocol(format!("bad daemon spec {spec:?}")))?,
                )?,
            };
            (h, p)
        } else if raw.bytes().filter(|&b| b == b':').count() == 1 {
            let (h, p) = raw.split_once(':').expect("one colon");
            let p = if p.is_empty() {
                DEFAULT_PORT
            } else {
                parse_port(p)?
            };
            (h, p)
        } else {
            (raw, DEFAULT_PORT)
        };
        let host = if host.is_empty() || host == "localhost" {
            "127.0.0.1"
        } else {
            host
        };
        Self::new(host, port)
    }

    /// Creates a daemon client after validating host and port.
    pub(crate) fn new(host: impl Into<String>, port: u16) -> Result<Self, WireError> {
        let mut host = host.into();
        if host.is_empty() || host == "localhost" {
            host = "127.0.0.1".into();
        }
        if port == 0 || port == u16::MAX {
            return Err(WireError::Protocol(format!("invalid mentat port {port}")));
        }
        Ok(Self { host, port })
    }

    /// Daemon host string.
    pub(crate) fn host(&self) -> &str {
        &self.host
    }

    /// Daemon TCP control port.
    pub(crate) fn port(&self) -> u16 {
        self.port
    }

    /// Daemon HTTP side-port (`port + 1`).
    pub(crate) fn http_port(&self) -> u16 {
        self.port + 1
    }

    /// Opens a TCP connection to `port` with `timeout`.
    pub(crate) fn connect(&self, port: u16, timeout: Duration) -> Result<TcpStream, WireError> {
        let mut last = None;
        for addr in (self.host.as_str(), port).to_socket_addrs()? {
            match TcpStream::connect_timeout(&addr, timeout) {
                Ok(stream) => {
                    stream.set_nodelay(true)?;
                    return Ok(stream);
                }
                Err(err) => last = Some(err),
            }
        }
        Err(last
            .unwrap_or_else(|| io::Error::new(ErrorKind::AddrNotAvailable, "no resolved address"))
            .into())
    }

    /// Reads this daemon's own `/status` over HTTP/1.1 on `port + 1`.
    pub(crate) fn local_status(&self) -> Result<Snapshot, WireError> {
        let mut stream = self.connect(self.http_port(), HTTP_TIMEOUT)?;
        stream.set_read_timeout(Some(HTTP_TIMEOUT))?;
        stream.set_write_timeout(Some(HTTP_TIMEOUT))?;
        let host_hdr = if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.http_port())
        } else {
            format!("{}:{}", self.host, self.http_port())
        };
        let req = format!("GET /status HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\n\r\n");
        stream.write_all(req.as_bytes())?;
        stream.flush()?;
        let body = read_http(stream)?;
        serde_json::from_slice(&body).map_err(WireError::from)
    }

    /// Opens a sessionless client link with `hello { session: false }`.
    pub(crate) fn open_client(
        &self,
        group: &str,
        client_id: &str,
        timeout: Duration,
    ) -> Result<TcpStream, WireError> {
        let mut stream = self.connect(self.port, timeout)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let hello = Frame::new(
            1,
            Msg::Hello {
                proto: PROTO.into(),
                client_id: client_id.into(),
                group: group.into(),
                session: false,
                kind: "cli".into(),
                node_ip: String::new(),
            },
        );
        write_frame(&mut stream, &hello, &[])?;
        match read_frame(&mut stream)? {
            Some((
                Frame {
                    msg: Msg::HelloOk { proto, .. },
                    ..
                },
                _,
            )) => {
                if !major_matches(&proto) {
                    return Err(WireError::Protocol(format!(
                        "daemon speaks {proto:?}, tessera speaks {PROTO:?}"
                    )));
                }
                Ok(stream)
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
                "expected hello_ok, got {:?}",
                other.msg
            ))),
            None => Err(io::Error::new(ErrorKind::UnexpectedEof, "daemon closed link").into()),
        }
    }

    /// Reads the head's group snapshot over TCP.
    pub(crate) fn group_status(&self, group: &str) -> Result<Snapshot, WireError> {
        let client_id = format!("tessera-status-{}", std::process::id());
        let mut stream = self.open_client(group, &client_id, TCP_TIMEOUT)?;
        let status = Frame::new(
            2,
            Msg::Status {
                group: Some(group.into()),
            },
        );
        write_frame(&mut stream, &status, &[])?;
        match read_frame(&mut stream)? {
            Some((
                Frame {
                    msg: Msg::StatusOk { snapshot },
                    ..
                },
                _,
            )) => serde_json::from_value(snapshot).map_err(WireError::from),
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
                "expected status_ok, got {:?}",
                other.msg
            ))),
            None => Err(io::Error::new(ErrorKind::UnexpectedEof, "daemon closed link").into()),
        }
    }
}

/// Parses a non-zero TCP port string.
fn parse_port(text: &str) -> Result<u16, WireError> {
    text.parse::<u16>()
        .map_err(|_| WireError::Protocol(format!("invalid mentat port {text:?}")))
}

/// Reads an HTTP/1.1 response body, validating status 200.
fn read_http(stream: TcpStream) -> Result<Vec<u8>, WireError> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let first = reader.read_line(&mut line)?;
    if first == 0 {
        return Err(WireError::Protocol("empty HTTP response".into()));
    }
    let code: u16 = line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| WireError::Protocol(format!("bad HTTP status: {}", line.trim())))?;
    let mut content_len: Option<usize> = None;
    let mut chunked = false;
    let mut header_bytes = first;
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += n;
        if header_bytes > MAX_HTTP_HEAD {
            return Err(WireError::Protocol("HTTP headers too large".into()));
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = Some(
                    val.parse::<usize>()
                        .map_err(|_| WireError::Protocol("bad Content-Length".into()))?,
                );
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    if code != 200 {
        return Err(WireError::Protocol(format!(
            "GET /status returned HTTP {code}"
        )));
    }
    if chunked {
        return read_chunked(&mut reader);
    }
    if let Some(len) = content_len {
        if len > HTTP_LIMIT {
            return Err(WireError::Protocol("HTTP body exceeds limit".into()));
        }
        let mut body = vec![0u8; len];
        reader.read_exact(&mut body)?;
        return Ok(body);
    }
    let mut body = Vec::new();
    reader
        .take((HTTP_LIMIT + 1) as u64)
        .read_to_end(&mut body)?;
    if body.len() > HTTP_LIMIT {
        return Err(WireError::Protocol("HTTP body exceeds limit".into()));
    }
    Ok(body)
}

/// Decodes a chunked HTTP/1.1 body up to `HTTP_LIMIT`.
fn read_chunked<R: BufRead>(r: &mut R) -> Result<Vec<u8>, WireError> {
    let mut out = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            return Err(WireError::Protocol("truncated chunked body".into()));
        }
        let hex = line.trim().split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16)
            .map_err(|_| WireError::Protocol("bad chunk size".into()))?;
        if size == 0 {
            break;
        }
        if out.len().saturating_add(size) > HTTP_LIMIT {
            return Err(WireError::Protocol("HTTP body exceeds limit".into()));
        }
        let start = out.len();
        out.resize(start + size, 0);
        r.read_exact(&mut out[start..])?;
        line.clear();
        r.read_line(&mut line)?;
    }
    Ok(out)
}
