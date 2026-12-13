//! RDMA rail selection, non-member head fallback, and probe diagnostics.

use super::elect::{ElectedRank, PlanError, ip_key};
use super::wire::{Daemon, Snapshot};
use crate::roce::roce_ports;
use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use tessera_engine::comm::{Fabric, Port};

/// Local daemon LAN and sorted RDMA IPv4 addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeView {
    pub(crate) node_ip: String,
    pub(crate) lan: String,
    pub(crate) rdma: Vec<String>,
}

/// Result of RDMA rail selection across elected cluster members.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RailPlan {
    TcpOnly,
    Pending,
    Selected(BTreeMap<String, Vec<String>>),
}

/// Extracts this daemon's LAN address and sorted RDMA IPv4 addresses.
pub(crate) fn node_view(snap: &Snapshot) -> NodeView {
    let lan = snap
        .addrs
        .iter()
        .find(|addr| {
            snap.addr_tags
                .get(*addr)
                .is_some_and(|tags| tags.iter().any(|t| t == "lan"))
        })
        .cloned()
        .unwrap_or_else(|| snap.node_ip.clone());
    NodeView {
        node_ip: snap.node_ip.clone(),
        lan,
        rdma: rdma_addrs(&snap.addr_tags),
    }
}

/// Numerically sorted IPv4 addresses tagged `"rdma"`.
pub(crate) fn rdma_addrs(tags: &BTreeMap<String, Vec<String>>) -> Vec<String> {
    let mut out: Vec<String> = tags
        .iter()
        .filter(|(addr, list)| addr.parse::<Ipv4Addr>().is_ok() && list.iter().any(|t| t == "rdma"))
        .map(|(addr, _)| addr.clone())
        .collect();
    out.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
    out
}

/// RDMA IPv4 addresses for `node_id` from a cluster snapshot.
pub(crate) fn rails_of(snap: &Snapshot, node_id: &str) -> Vec<String> {
    if node_id == snap.node_id {
        return rdma_addrs(&snap.addr_tags);
    }
    snap.peers
        .get(node_id)
        .map(|peer| rdma_addrs(&peer.addr_tags))
        .unwrap_or_default()
}

/// Fetches local `/status` when the mentat head is outside `node_ids`.
pub(crate) fn rails_view(daemon: &Daemon, snap: &Snapshot, node_ids: &[String]) -> Snapshot {
    if node_ids.iter().any(|id| id == &snap.node_id) {
        return snap.clone();
    }
    match daemon.local_status() {
        Ok(local) if node_ids.iter().any(|id| id == &local.node_id) => local,
        _ => snap.clone(),
    }
}

/// Normalizes a ConnectX netdev by stripping its `enP<n>` PCI prefix.
pub(crate) fn port_of(iface: &str) -> Option<String> {
    if iface.is_empty() {
        return None;
    }
    if let Some(rest) = iface.strip_prefix("enP") {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            return Some(format!("en{}", &rest[digits..]));
        }
    }
    Some(iface.to_string())
}

/// Whether `iface` carries an `enP<n>` PCI domain prefix.
fn is_pci_iface(iface: &str) -> bool {
    iface
        .strip_prefix("enP")
        .is_some_and(|rest| rest.as_bytes().first().is_some_and(u8::is_ascii_digit))
}

/// Per-local-RDMA map of reachable peer RDMA addresses.
pub(crate) type ReachTable = BTreeMap<String, BTreeMap<String, Vec<String>>>;

/// Maps each local RDMA address to reachable peer RDMA addresses.
pub(crate) fn reach(snap: &Snapshot, node_ids: &[String]) -> (ReachTable, Vec<String>) {
    let rails: BTreeMap<&str, Vec<String>> = node_ids
        .iter()
        .map(|n| (n.as_str(), rails_of(snap, n)))
        .collect();
    let others: Vec<String> = node_ids
        .iter()
        .filter(|n| n.as_str() != snap.node_id)
        .cloned()
        .collect();
    let mut table = BTreeMap::new();
    for local_ip in rdma_addrs(&snap.addr_tags) {
        let mut row = BTreeMap::new();
        for peer_id in &others {
            let probes = snap
                .peers
                .get(peer_id)
                .and_then(|p| p.probes.get(&local_ip));
            let hits = rails
                .get(peer_id.as_str())
                .map(|peer_rails| {
                    peer_rails
                        .iter()
                        .filter(|p| probes.and_then(|m| m.get(*p)).is_some_and(|r| r.ok))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            row.insert(peer_id.clone(), hits);
        }
        table.insert(local_ip, row);
    }
    (table, others)
}

/// Selects aligned RDMA rails per member or falls back.
pub(crate) fn member_rails(snap: &Snapshot, node_ids: &[String]) -> RailPlan {
    if node_ids.is_empty() {
        return RailPlan::TcpOnly;
    }
    let rails: BTreeMap<String, Vec<String>> = node_ids
        .iter()
        .map(|n| (n.clone(), rails_of(snap, n)))
        .collect();
    let min_len = rails.values().map(Vec::len).min().unwrap_or(0);
    if min_len == 0 {
        return RailPlan::TcpOnly;
    }
    let max_len = rails.values().map(Vec::len).max().unwrap_or(0);
    if max_len <= 2 && min_len == max_len {
        return RailPlan::Selected(rails);
    }
    let target = min_len.min(2);
    let (table, others) = reach(snap, node_ids);
    let me = &snap.node_id;
    let has_iface = table
        .keys()
        .any(|a| snap.addr_ifaces.get(a).is_some_and(|i| !i.is_empty()));
    if !rails.contains_key(me) || others.is_empty() || !has_iface {
        let fallback = rails
            .into_iter()
            .map(|(n, list)| (n, list.into_iter().take(target).collect()))
            .collect();
        return RailPlan::Selected(fallback);
    }
    let mut by_port: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (local_ip, hits) in &table {
        let Some(iface) = snap.addr_ifaces.get(local_ip).filter(|s| !s.is_empty()) else {
            continue;
        };
        if others
            .iter()
            .all(|n| hits.get(n).is_some_and(|v| v.len() == 1))
            && let Some(port) = port_of(iface)
        {
            by_port.entry(port).or_default().push(local_ip.clone());
        }
    }
    let Some(mine) = pick_pair(&by_port, &table, &others, snap, target) else {
        return RailPlan::Pending;
    };
    let mut out = BTreeMap::new();
    for peer_id in &others {
        let peer_rails = mine.iter().map(|a| table[a][peer_id][0].clone()).collect();
        out.insert(peer_id.clone(), peer_rails);
    }
    out.insert(me.clone(), mine);
    RailPlan::Selected(out)
}

/// Picks the lowest-IP qualifying local rail set across peers.
fn pick_pair(
    by_port: &BTreeMap<String, Vec<String>>,
    table: &ReachTable,
    others: &[String],
    snap: &Snapshot,
    target: usize,
) -> Option<Vec<String>> {
    let mut candidates: Vec<Vec<String>> = if target == 1 {
        by_port
            .values()
            .flatten()
            .map(|a| vec![a.clone()])
            .collect()
    } else {
        by_port
            .values()
            .filter(|v| v.len() == 2)
            .map(|v| {
                let mut pair = v.clone();
                pair.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
                pair
            })
            .collect()
    };
    if candidates.is_empty() && target == 2 {
        let mut found: Vec<String> = by_port.values().flatten().cloned().collect();
        found.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
        let has_pci = table
            .keys()
            .any(|a| snap.addr_ifaces.get(a).is_some_and(|i| is_pci_iface(i)));
        if found.len() < 2 || has_pci {
            return None;
        }
        candidates.push(found.into_iter().take(2).collect());
    }
    candidates.into_iter().min_by(|a, b| {
        let score = |pair: &[String]| {
            pair.iter()
                .flat_map(|local| {
                    std::iter::once(local.as_str())
                        .chain(others.iter().map(|n| table[local][n][0].as_str()))
                })
                .map(|s| {
                    let (k, n, text) = ip_key(s);
                    (k, n, text.to_string())
                })
                .min()
        };
        score(a).cmp(&score(b))
    })
}

/// Formats non-fatal cable and swapped-root warnings from local probes.
pub(crate) fn probe_problems(
    local: &Snapshot,
    ranks: &[ElectedRank],
    me: &str,
    my_rails: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    for rank in ranks {
        if rank.node_ip == me || rank.rails.len() != my_rails.len() {
            continue;
        }
        let Some(peer) = local.peers.get(&rank.node_id) else {
            continue;
        };
        for k in 0..my_rails.len() {
            let mine = &my_rails[k];
            let theirs = &rank.rails[k];
            let ok = peer
                .probes
                .get(mine)
                .and_then(|m| m.get(theirs))
                .map(|r| r.ok);
            if ok != Some(false) {
                continue;
            }
            let cross = (my_rails.len() == 2).then(|| {
                let other = &rank.rails[1 - k];
                let hit = peer
                    .probes
                    .get(mine)
                    .and_then(|m| m.get(other))
                    .is_some_and(|r| r.ok);
                (other, hit)
            });
            if let Some((other, true)) = cross {
                out.push(format!(
                    "rail {k}: {mine} reaches {} on rail {} ({other}), not {theirs}: PCIe roots swapped",
                    rank.node_ip,
                    1 - k
                ));
            } else {
                out.push(format!(
                    "rail {k}: mentat cannot reach {theirs} ({}) from {mine}",
                    rank.node_ip
                ));
            }
        }
    }
    out
}

/// Maps local RDMA IPv4 addresses into a `Fabric::Mesh` via sysfs.
pub(crate) fn mesh_fabric(local_rails: &[String]) -> Result<Option<Fabric>, PlanError> {
    if local_rails.is_empty() {
        return Ok(None);
    }
    mesh_fabric_with(local_rails, &roce_ports())
}

/// Maps local RDMA IPv4 addresses into `Fabric::Mesh` using `ports`.
pub(crate) fn mesh_fabric_with(
    local_rails: &[String],
    ports: &BTreeMap<Ipv4Addr, (Port, usize)>,
) -> Result<Option<Fabric>, PlanError> {
    if local_rails.is_empty() {
        return Ok(None);
    }
    Ok(Some(Fabric::Mesh(map_ports(local_rails, ports)?)))
}

/// Resolves IPv4 strings into `Port` entries from `ports`.
pub(crate) fn map_ports(
    ips: &[String],
    ports: &BTreeMap<Ipv4Addr, (Port, usize)>,
) -> Result<Vec<Port>, PlanError> {
    let mut out = Vec::with_capacity(ips.len());
    for ip_str in ips {
        let ip: Ipv4Addr = ip_str
            .parse()
            .map_err(|_| PlanError::NoAssignment(format!("bad RDMA IPv4 {ip_str:?}")))?;
        let Some((port, _)) = ports.get(&ip) else {
            return Err(PlanError::NoAssignment(format!(
                "no active RoCE v2 device for {ip}"
            )));
        };
        out.push(port.clone());
    }
    Ok(out)
}
