//! Cluster membership discovery, rank assignment, and stable election.

use super::claim::ClaimLink;
use super::rails::{RailPlan, member_rails, rails_view};
use super::ring::{ROOTS_META, claim_ring};
use super::wire::{Daemon, Snapshot, WireError};
use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, ErrorKind};
use std::net::{IpAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Agent metadata key advertising eligible rank indices for a box.
pub(crate) const OFFERS_META: &str = "tessera.offers";

/// Default maximum wait for cluster election.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

/// Default delay between two consecutive stability reads.
const DEFAULT_HOLD: Duration = Duration::from_secs(5);

/// Default wait before diagnosing an unsolvable ring claim.
const DEFAULT_RING_SETTLE: Duration = Duration::from_secs(45);

/// Default delay between incomplete ring claim retries.
const DEFAULT_RING_RETRY: Duration = Duration::from_secs(15);

/// Default maximum claim name attempts for incomplete ring probes.
const DEFAULT_RING_ATTEMPTS: usize = 4;

/// Failure during cluster election, rail selection, or ring planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    NoAssignment(String),
    Timeout(String),
    Aborted,
    Wire(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAssignment(msg) => write!(f, "mentat assignment failed: {msg}"),
            Self::Timeout(msg) => write!(f, "mentat election timed out: {msg}"),
            Self::Aborted => write!(f, "mentat election aborted"),
            Self::Wire(msg) => write!(f, "mentat wire error: {msg}"),
        }
    }
}

impl std::error::Error for PlanError {}

impl From<WireError> for PlanError {
    fn from(err: WireError) -> Self {
        Self::Wire(err.to_string())
    }
}

/// Selected topology shape for mentat cluster election.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapeMode {
    #[default]
    Mesh,
    Ring,
}

impl ShapeMode {
    /// Parses a CLI or env shape name (`mesh` or `ring`).
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "mesh" => Some(Self::Mesh),
            "ring" => Some(Self::Ring),
            _ => None,
        }
    }

    /// Wire and metadata name for this topology shape.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Ring => "ring",
        }
    }
}

/// Options controlling cluster membership election and ring claims.
#[derive(Clone, Debug)]
pub(crate) struct ElectOpts {
    pub(crate) group: String,
    pub(crate) ranks: usize,
    pub(crate) head: Option<String>,
    pub(crate) shape: ShapeMode,
    pub(crate) timeout: Duration,
    pub(crate) hold: Duration,
    pub(crate) require_offers: bool,
    pub(crate) ring_settle: Duration,
    pub(crate) ring_retry: Duration,
    pub(crate) ring_attempts: usize,
}

impl ElectOpts {
    /// Builds election options with default timers for `group` and `ranks`.
    pub(crate) fn new(group: impl Into<String>, ranks: usize) -> Self {
        Self {
            group: group.into(),
            ranks,
            head: None,
            shape: ShapeMode::Mesh,
            timeout: DEFAULT_TIMEOUT,
            hold: DEFAULT_HOLD,
            require_offers: false,
            ring_settle: DEFAULT_RING_SETTLE,
            ring_retry: DEFAULT_RING_RETRY,
            ring_attempts: DEFAULT_RING_ATTEMPTS,
        }
    }
}

/// One live compute member discovered in a mentat group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MemberRow {
    pub(crate) node_ip: String,
    pub(crate) node_id: String,
    pub(crate) offers: Option<String>,
}

/// Elected rank LAN address, node id, and rail IPs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElectedRank {
    pub(crate) node_ip: String,
    pub(crate) node_id: String,
    pub(crate) rails: Vec<String>,
    pub(crate) prev_rails: Vec<String>,
    pub(crate) next_rails: Vec<String>,
}

/// Stable cluster election result ready for rendezvous and RDMA setup.
#[derive(Clone, Debug)]
pub(crate) struct ElectedCluster {
    pub(crate) ranks: Vec<ElectedRank>,
    pub(crate) snapshot: Snapshot,
    pub(crate) claim_tag: String,
}

/// Numeric sort key ordering IPv4 before IPv6 without lexicographic drift.
pub(crate) fn ip_key(addr: &str) -> (u8, u128, &str) {
    match addr.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => (0, u32::from(v4) as u128, addr),
        Ok(IpAddr::V6(v6)) => (1, u128::from(v6), addr),
        Err(_) => (2, 0, addr),
    }
}

/// Live GPU agents in `group`, deduplicated by `node_ip`.
pub(crate) fn member_rows(
    snap: &Snapshot,
    group: &str,
) -> BTreeMap<String, (String, BTreeMap<String, String>)> {
    let mut seen = BTreeMap::new();
    let Some(row) = snap.groups.get(group) else {
        return seen;
    };
    for agent in row.agents.values() {
        if agent.alive && !agent.machine.gpus.is_empty() && !agent.node_ip.is_empty() {
            seen.entry(agent.node_ip.clone())
                .or_insert_with(|| (agent.node_id.clone(), agent.meta.clone()));
        }
    }
    seen
}

/// Live GPU members in `group`, sorted numerically by `node_ip`.
pub(crate) fn members(snap: &Snapshot, group: &str) -> Vec<MemberRow> {
    let mut out: Vec<MemberRow> = member_rows(snap, group)
        .into_iter()
        .map(|(node_ip, (node_id, meta))| MemberRow {
            node_ip,
            node_id,
            offers: meta.get(OFFERS_META).cloned(),
        })
        .collect();
    out.sort_by(|a, b| ip_key(&a.node_ip).cmp(&ip_key(&b.node_ip)));
    out
}

/// Reads metadata key `key` for every live compute member.
pub(crate) fn member_meta(
    snap: &Snapshot,
    group: &str,
    key: &str,
) -> BTreeMap<String, Option<String>> {
    member_rows(snap, group)
        .into_iter()
        .map(|(ip, (_, meta))| (ip, meta.get(key).cloned()))
        .collect()
}

/// Formats optional rank offers as `"any"`, `"1,3"`, or `"no rank"`.
pub(crate) fn format_offers(ranks: Option<&[u32]>) -> String {
    match ranks {
        None => "any".into(),
        Some([]) => "no rank".into(),
        Some(list) => list
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    }
}

/// Parses optional `tessera.offers` text into allowed rank indices.
pub(crate) fn parse_offers(text: Option<&str>) -> Result<Option<Vec<u32>>, PlanError> {
    match text.map(str::trim) {
        None | Some("any") => Ok(None),
        Some("") => Ok(Some(Vec::new())),
        Some(raw) => {
            let mut out = Vec::new();
            for part in raw.split(',').filter(|s| !s.is_empty()) {
                let rank = part
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| PlanError::NoAssignment(format!("bad rank offer {raw:?}")))?;
                out.push(rank);
            }
            Ok(Some(out))
        }
    }
}

/// Resolves `--head` from an IP literal or DNS hostname.
pub(crate) fn head_address(head: &str) -> io::Result<String> {
    if head.parse::<IpAddr>().is_ok() {
        return Ok(head.to_string());
    }
    let addrs: Vec<IpAddr> = (head, 0u16)
        .to_socket_addrs()
        .map_err(|e| io::Error::new(e.kind(), format!("--head {head} does not resolve ({e})")))?
        .map(|sa| sa.ip())
        .collect();
    if let Some(v4) = addrs.iter().find(|ip| ip.is_ipv4()) {
        return Ok(v4.to_string());
    }
    addrs
        .first()
        .map(ToString::to_string)
        .ok_or_else(|| io::Error::new(ErrorKind::NotFound, format!("--head {head} has no address")))
}

/// Assigns `0..ranks` pinning `head`, honoring narrowest offers first.
pub(crate) fn assign_ranks(
    ips: &[String],
    offers: &BTreeMap<String, Option<Vec<u32>>>,
    ranks: usize,
    head: Option<&str>,
) -> Result<Vec<String>, PlanError> {
    if ranks == 0 {
        return Err(PlanError::NoAssignment(
            "rank count must be positive".into(),
        ));
    }
    let mut sorted = ips.to_vec();
    sorted.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
    if sorted.len() != ranks {
        return Err(PlanError::NoAssignment(format!(
            "got {} members for {ranks} ranks ({})",
            sorted.len(),
            sorted.join(", ")
        )));
    }
    let describe = |why: String| -> PlanError {
        let list = sorted
            .iter()
            .map(|ip| {
                let off = offers.get(ip).and_then(|o| o.as_deref());
                format!("{ip} {}", format_offers(off))
            })
            .collect::<Vec<_>>()
            .join(", ");
        PlanError::NoAssignment(format!("{why}. Offers: {list}"))
    };
    let mut taken: BTreeMap<usize, String> = BTreeMap::new();
    if let Some(h) = head {
        if !sorted.iter().any(|ip| ip == h) {
            return Err(describe(format!("--head {h} is not a member")));
        }
        if offers
            .get(h)
            .and_then(|o| o.as_ref())
            .is_some_and(|list| !list.contains(&0))
        {
            return Err(describe(format!("--head {h} must accept rank 0")));
        }
        taken.insert(0, h.to_string());
    }
    let mut picky: Vec<&String> = sorted
        .iter()
        .filter(|ip| {
            offers.get(*ip).and_then(|o| o.as_ref()).is_some() && !taken.values().any(|t| t == *ip)
        })
        .collect();
    picky.sort_by_key(|ip| {
        offers
            .get(*ip)
            .and_then(|o| o.as_ref())
            .map_or(usize::MAX, Vec::len)
    });
    for ip in picky {
        let allowed = offers[ip].as_ref().expect("picky offer");
        let free = allowed
            .iter()
            .map(|&r| r as usize)
            .find(|&r| r < ranks && !taken.contains_key(&r));
        let Some(slot) = free else {
            return Err(describe(format!("no rank is left for {ip}")));
        };
        taken.insert(slot, ip.clone());
    }
    let free_slots: Vec<usize> = (0..ranks).filter(|r| !taken.contains_key(r)).collect();
    let rest: Vec<&String> = sorted
        .iter()
        .filter(|ip| !taken.values().any(|t| t == *ip))
        .collect();
    for (ip, slot) in rest.into_iter().zip(free_slots) {
        taken.insert(slot, ip.clone());
    }
    Ok((0..ranks).map(|r| taken[&r].clone()).collect())
}

/// Snapshot key compared across consecutive stability reads.
type StableKey = (Vec<MemberRow>, Vec<(String, Option<String>)>);

/// Waits until two consecutive snapshots agree, then returns elected ranks.
pub(crate) fn elect(
    daemon: &Daemon,
    opts: &ElectOpts,
    mut claim: Option<&mut ClaimLink>,
    abort: Option<&AtomicBool>,
    mut publish_roots: Option<&mut dyn FnMut() -> Result<(), PlanError>>,
) -> Result<ElectedCluster, PlanError> {
    if opts.ranks == 0 {
        return Err(PlanError::NoAssignment(
            "rank count must be positive".into(),
        ));
    }
    let t0 = Instant::now();
    let mut last: Option<StableKey> = None;
    loop {
        if is_aborted(abort) {
            return Err(PlanError::Aborted);
        }
        if let Some(pub_fn) = publish_roots.as_deref_mut() {
            pub_fn()?;
        }
        let mut last_err = String::new();
        let (snap, ms, roots) = match daemon.group_status(&opts.group) {
            Ok(s) => {
                let m = members(&s, &opts.group);
                let r = if opts.shape == ShapeMode::Ring {
                    member_meta(&s, &opts.group, ROOTS_META)
                } else {
                    BTreeMap::new()
                };
                (Some(s), m, r)
            }
            Err(e) => {
                last_err = e.to_string();
                (None, Vec::new(), BTreeMap::new())
            }
        };
        let lan_head = match opts.head.as_deref() {
            Some(h) => match head_address(h) {
                Ok(ip) => Some(ip),
                Err(e) => {
                    last_err = e.to_string();
                    None
                }
            },
            None => None,
        };
        if ms.len() > opts.ranks {
            let names = ms
                .iter()
                .map(|m| m.node_ip.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(PlanError::NoAssignment(format!(
                "group {} has {} members for {} ranks ({names})",
                opts.group,
                ms.len(),
                opts.ranks
            )));
        }
        let waited = t0.elapsed();
        if !opts.timeout.is_zero() && waited >= opts.timeout {
            let names = ms
                .iter()
                .map(|m| m.node_ip.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            let shown = if names.is_empty() { "none" } else { &names };
            let suffix = if last_err.is_empty() {
                String::new()
            } else {
                format!(": {last_err}")
            };
            return Err(PlanError::Timeout(format!(
                "waited {}s for {} members in group {}, have {} ({shown}){suffix}",
                waited.as_secs(),
                opts.ranks,
                opts.group,
                ms.len()
            )));
        }
        let offers_ready = !opts.require_offers || ms.iter().all(|m| m.offers.is_some());
        let roots_ready = opts.shape != ShapeMode::Ring
            || (!roots.is_empty() && roots.values().all(Option::is_some));
        let ready = snap.is_some()
            && ms.len() == opts.ranks
            && (opts.head.is_none() || lan_head.is_some())
            && offers_ready
            && roots_ready;
        if ready {
            let key = (
                ms.clone(),
                roots
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<Vec<_>>(),
            );
            if last.as_ref() == Some(&key) {
                let snap = snap.expect("ready snapshot");
                if opts.shape == ShapeMode::Ring {
                    let link = claim.as_deref_mut().ok_or_else(|| {
                        PlanError::NoAssignment("ring shape requires a ClaimLink".into())
                    })?;
                    let deadline = (!opts.timeout.is_zero()).then(|| t0 + opts.timeout);
                    return claim_ring(
                        daemon,
                        link,
                        opts,
                        &ms,
                        &snap,
                        lan_head.as_deref(),
                        deadline,
                        abort,
                    );
                }
                let ips: Vec<String> = ms.iter().map(|m| m.node_ip.clone()).collect();
                let mut offers_map = BTreeMap::new();
                for m in &ms {
                    offers_map.insert(m.node_ip.clone(), parse_offers(m.offers.as_deref())?);
                }
                let ordered = assign_ranks(&ips, &offers_map, opts.ranks, lan_head.as_deref())?;
                let id_of: BTreeMap<&str, &str> = ms
                    .iter()
                    .map(|m| (m.node_ip.as_str(), m.node_id.as_str()))
                    .collect();
                let node_ids: Vec<String> = ordered
                    .iter()
                    .map(|ip| id_of[ip.as_str()].to_string())
                    .collect();
                let view = rails_view(daemon, &snap, &node_ids);
                match member_rails(&view, &node_ids) {
                    RailPlan::TcpOnly => {
                        let ranks = ordered
                            .into_iter()
                            .zip(node_ids)
                            .map(|(node_ip, node_id)| ElectedRank {
                                node_ip,
                                node_id,
                                rails: Vec::new(),
                                prev_rails: Vec::new(),
                                next_rails: Vec::new(),
                            })
                            .collect();
                        return Ok(ElectedCluster {
                            ranks,
                            snapshot: view,
                            claim_tag: String::new(),
                        });
                    }
                    RailPlan::Selected(rail_map) => {
                        let ranks = ordered
                            .into_iter()
                            .zip(node_ids)
                            .map(|(node_ip, node_id)| ElectedRank {
                                rails: rail_map.get(&node_id).cloned().unwrap_or_default(),
                                node_ip,
                                node_id,
                                prev_rails: Vec::new(),
                                next_rails: Vec::new(),
                            })
                            .collect();
                        return Ok(ElectedCluster {
                            ranks,
                            snapshot: view,
                            claim_tag: String::new(),
                        });
                    }
                    RailPlan::Pending => {}
                }
            }
            last = Some(key);
        } else {
            last = None;
        }
        if wait_hold(opts.hold, abort) {
            return Err(PlanError::Aborted);
        }
    }
}

/// Checks whether the optional abort flag is set.
pub(crate) fn is_aborted(abort: Option<&AtomicBool>) -> bool {
    abort.is_some_and(|flag| flag.load(Ordering::Acquire))
}

/// Sleeps up to `dur`, returning true if aborted.
pub(crate) fn wait_hold(dur: Duration, abort: Option<&AtomicBool>) -> bool {
    if dur.is_zero() {
        return is_aborted(abort);
    }
    let end = Instant::now() + dur;
    while Instant::now() < end {
        if is_aborted(abort) {
            return true;
        }
        let left = end.saturating_duration_since(Instant::now());
        thread::sleep(left.min(Duration::from_millis(50)));
    }
    is_aborted(abort)
}
