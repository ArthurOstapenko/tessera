//! Switchless RDMA ring claim, rotation planning, and diagnostics.

use super::claim::ClaimLink;
use super::elect::{
    ElectOpts, ElectedCluster, ElectedRank, MemberRow, PlanError, format_offers, ip_key,
    is_aborted, member_meta, parse_offers, wait_hold,
};
use super::rails::map_ports;
use super::wire::{ClaimShape, Daemon, ErrorCode, Snapshot, View, WireError};
use crate::roce::roce_ports;
use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv4Addr;
use std::sync::atomic::AtomicBool;
use std::time::Instant;
use tessera_engine::comm::{Fabric, Port};

/// Agent metadata key storing `ip=root,...` for active RoCE ports.
pub(crate) const ROOTS_META: &str = "tessera.roots";

/// Failure classification when planning a solved ring claim view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RingPlanError {
    Stale(String),
    Incomplete(String),
    NoAssignment(String),
}

/// Planned canonical rank order and per-rank ring lane IPs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RingPlan {
    pub(crate) order: Vec<String>,
    pub(crate) prev_rails: Vec<Vec<String>>,
    pub(crate) next_rails: Vec<Vec<String>>,
}

/// Formats active RoCE ports as `"ip=root,..."` in numeric IP order.
pub(crate) fn format_roots(ports: &BTreeMap<Ipv4Addr, (Port, usize)>) -> String {
    ports
        .iter()
        .map(|(ip, (_, root))| format!("{ip}={root}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Parses `"ip=root,..."` metadata into an IP-to-PCIe-root map.
pub(crate) fn parse_roots(text: &str) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for item in text.split(',').filter(|s| !s.is_empty()) {
        if let Some((addr, root)) = item.split_once('=')
            && let Ok(idx) = root.trim().parse::<usize>()
        {
            out.insert(addr.trim().to_string(), idx);
        }
    }
    out
}

/// Deterministic claim name for `group`, `ranks`, and retry `attempt`.
pub(crate) fn ring_name(group: &str, ranks: usize, attempt: usize) -> String {
    if attempt == 0 {
        format!("{group}-ring{ranks}")
    } else {
        format!("{group}-ring{ranks}-{attempt}")
    }
}

/// Extracts symmetric `(lan_a, lan_b) -> {(addr_a, addr_b)}` link pairs.
pub(crate) fn view_pairs(
    view: &View,
    lan_of: &BTreeMap<String, String>,
    set: &str,
) -> BTreeMap<(String, String), BTreeSet<(String, String)>> {
    let mut pairs: BTreeMap<(String, String), BTreeSet<(String, String)>> = BTreeMap::new();
    let Some(links) = view.links.get(set) else {
        return pairs;
    };
    for link in links {
        let Some(x) = lan_of.get(&link.a.node) else {
            continue;
        };
        let Some(y) = lan_of.get(&link.b.node) else {
            continue;
        };
        if x == y || link.a.addr.is_empty() || link.b.addr.is_empty() {
            continue;
        }
        pairs
            .entry((x.clone(), y.clone()))
            .or_default()
            .insert((link.a.addr.clone(), link.b.addr.clone()));
        pairs
            .entry((y.clone(), x.clone()))
            .or_default()
            .insert((link.b.addr.clone(), link.a.addr.clone()));
    }
    pairs
}

/// Diagnoses why probed RDMA links failed to form a ring.
pub(crate) fn ring_why(
    pairs: &BTreeMap<(String, String), BTreeSet<(String, String)>>,
    roots: &BTreeMap<String, BTreeMap<String, usize>>,
    ranks: usize,
    why: &str,
) -> String {
    let mut ips: Vec<&String> = roots.keys().collect();
    ips.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
    let mut nbrs: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for ip in &ips {
        let mut ns: Vec<&str> = pairs
            .keys()
            .filter(|(a, _)| a == *ip)
            .map(|(_, b)| b.as_str())
            .collect();
        ns.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
        ns.dedup();
        nbrs.insert(ip.as_str(), ns);
    }
    let short: Vec<&str> = ips
        .iter()
        .map(|s| s.as_str())
        .filter(|ip| nbrs[ip].len() < 2)
        .collect();
    let mut out = format!(
        "probed links of {} boxes do not form a ring of {ranks}",
        ips.len()
    );
    if short.len() == 2 && !nbrs[short[0]].contains(&short[1]) {
        out.push_str(&format!(
            ": no cable works between {} and {}",
            short[0], short[1]
        ));
    } else if !short.is_empty() {
        let detail = short
            .iter()
            .map(|ip| {
                let reached = if nbrs[ip].is_empty() {
                    "no box".into()
                } else {
                    nbrs[ip].join(" and ")
                };
                format!("{ip} reaches {reached}")
            })
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(&format!(": {detail}"));
    }
    let mut idle = Vec::new();
    for ip in &ips {
        let mut addrs: Vec<&String> = roots[*ip].keys().collect();
        addrs.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
        for addr in addrs {
            let used = pairs
                .iter()
                .filter(|((a, _), _)| a == *ip)
                .any(|(_, set)| set.iter().any(|(pa, _)| pa == addr));
            if !used {
                idle.push(format!("{addr} on {ip}"));
            }
        }
    }
    if !idle.is_empty() {
        out.push_str(&format!(". Idle ports: {}", idle.join(", ")));
    }
    let mut edges: Vec<(&str, &str)> = pairs
        .keys()
        .map(|(a, b)| {
            if ip_key(a) <= ip_key(b) {
                (a.as_str(), b.as_str())
            } else {
                (b.as_str(), a.as_str())
            }
        })
        .collect();
    edges.sort_by(|a, b| (ip_key(a.0), ip_key(a.1)).cmp(&(ip_key(b.0), ip_key(b.1))));
    edges.dedup();
    let edge_str = if edges.is_empty() {
        "none".into()
    } else {
        edges
            .iter()
            .map(|(a, b)| format!("{a}-{b}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("{out}. Links: {edge_str}. mentat: {why}")
}

/// Runs an ephemeral `layout: "any"` claim to diagnose ring failure.
pub(crate) fn why_no_ring(
    daemon: &Daemon,
    group: &str,
    ranks: usize,
    ids: &BTreeMap<String, String>,
    roots: &BTreeMap<String, BTreeMap<String, usize>>,
    why: &str,
) -> String {
    let cid = format!("tessera-ring-why-{}", std::process::id());
    let mut link = ClaimLink::new(daemon.clone(), group, cid);
    let reply = link.claim(&format!("{group}-ring-why"), &ClaimShape::any(ranks as u32));
    link.close();
    let lan_of: BTreeMap<String, String> = ids
        .iter()
        .map(|(lan, nid)| (nid.clone(), lan.clone()))
        .collect();
    let mut pairs = match reply {
        Ok(cv) => view_pairs(&cv.view, &lan_of, "ring"),
        Err(_) => BTreeMap::new(),
    };
    for ((lan_a, lan_b), set) in &mut pairs {
        let ra = roots.get(lan_a);
        let rb = roots.get(lan_b);
        set.retain(|(pa, pb)| {
            ra.is_some_and(|m| m.contains_key(pa)) && rb.is_some_and(|m| m.contains_key(pb))
        });
    }
    pairs.retain(|_, set| !set.is_empty());
    ring_why(&pairs, roots, ranks, why)
}

/// Plans canonical ring rank order and paired prev/next lane IPs.
pub(crate) fn ring_plan(
    view: &View,
    ids: &BTreeMap<String, String>,
    roots: &BTreeMap<String, BTreeMap<String, usize>>,
    ranks: usize,
    offers: &BTreeMap<String, Option<Vec<u32>>>,
    head: Option<&str>,
) -> Result<RingPlan, RingPlanError> {
    if !(2..=4).contains(&ranks) {
        return Err(RingPlanError::NoAssignment(format!(
            "ring shape supports 2..=4 ranks, got {ranks}"
        )));
    }
    let mut ips: Vec<String> = ids.keys().cloned().collect();
    ips.sort_by(|a, b| ip_key(a).cmp(&ip_key(b)));
    let lan_of: BTreeMap<String, String> = ids
        .iter()
        .map(|(lan, nid)| (nid.clone(), lan.clone()))
        .collect();
    let nodes: Vec<String> = view
        .sets
        .get("ring")
        .map(|list| list.iter().map(|m| m.node.clone()).collect())
        .unwrap_or_default();
    let mut got_ids = nodes.clone();
    got_ids.sort();
    let mut want_ids: Vec<String> = ids.values().cloned().collect();
    want_ids.sort();
    if got_ids != want_ids || nodes.len() != ranks {
        let hosts = nodes
            .iter()
            .map(|x| lan_of.get(x).map_or(x.as_str(), String::as_str))
            .collect::<Vec<_>>()
            .join(", ");
        let shown = if hosts.is_empty() { "empty" } else { &hosts };
        return Err(RingPlanError::Stale(format!(
            "mentat ring ({shown}) does not match group members ({})",
            ips.join(", ")
        )));
    }
    if let Some(h) = head
        && !ids.contains_key(h)
    {
        return Err(RingPlanError::NoAssignment(format!(
            "--head {h} is not a member ({})",
            ips.join(", ")
        )));
    }
    let cycle: Vec<String> = nodes.iter().map(|x| lan_of[x].clone()).collect();
    let rev: Vec<String> = cycle.iter().rev().cloned().collect();
    let mut candidates = Vec::new();
    for dir in [&cycle, &rev] {
        for shift in 0..ranks {
            let mut rot = Vec::with_capacity(ranks);
            rot.extend_from_slice(&dir[shift..]);
            rot.extend_from_slice(&dir[..shift]);
            let head_ok = head.is_none_or(|h| rot[0] == h);
            let offers_ok = rot.iter().enumerate().all(|(r, ip)| {
                offers
                    .get(ip)
                    .and_then(|o| o.as_ref())
                    .is_none_or(|list| list.contains(&(r as u32)))
            });
            if head_ok && offers_ok {
                candidates.push(rot);
            }
        }
    }
    let Some(order) = candidates
        .into_iter()
        .min_by(|a, b| a.iter().map(|s| ip_key(s)).cmp(b.iter().map(|s| ip_key(s))))
    else {
        let off_list = ips
            .iter()
            .map(|ip| {
                let off = offers.get(ip).and_then(|o| o.as_deref());
                format!("{ip} {}", format_offers(off))
            })
            .collect::<Vec<_>>()
            .join(", ");
        return Err(RingPlanError::NoAssignment(format!(
            "no ring order along {} fits offers: {off_list}",
            cycle.join(" - ")
        )));
    };
    let raw_pairs = view_pairs(view, &lan_of, "ring");
    let mut edges: Vec<Vec<(String, String)>> = Vec::with_capacity(ranks);
    for r in 0..ranks {
        let a = &order[r];
        let b = &order[(r + 1) % ranks];
        let lanes = edge_lanes(&raw_pairs, roots, a, b)?;
        edges.push(lanes);
    }
    let min_lanes = edges.iter().map(Vec::len).min().unwrap_or(0);
    let max_lanes = edges.iter().map(Vec::len).max().unwrap_or(0);
    let dual_root_boxes = ranks >= 3
        && order.iter().all(|ip| {
            let Some(m) = roots.get(ip) else {
                return false;
            };
            let distinct: BTreeSet<usize> = m.values().copied().collect();
            distinct.len() >= 2 && m.len() >= 4
        });
    if min_lanes < max_lanes || (dual_root_boxes && min_lanes < 2) {
        return Err(RingPlanError::Incomplete(format!(
            "ring edges have incomplete lane counts ({min_lanes}..={max_lanes}); waiting for probes"
        )));
    }
    let mut prev_rails = Vec::with_capacity(ranks);
    let mut next_rails = Vec::with_capacity(ranks);
    for r in 0..ranks {
        let next_edge = &edges[r][..min_lanes];
        let prev_edge = &edges[(r + ranks - 1) % ranks][..min_lanes];
        let next: Vec<String> = next_edge.iter().map(|(pa, _)| pa.clone()).collect();
        let prev: Vec<String> = prev_edge.iter().map(|(_, pb)| pb.clone()).collect();
        if ranks >= 3 {
            let next_set: BTreeSet<&str> = next.iter().map(String::as_str).collect();
            if let Some(dup) = prev.iter().find(|p| next_set.contains(p.as_str())) {
                return Err(RingPlanError::NoAssignment(format!(
                    "{} reaches both ring neighbors from {dup}",
                    order[r]
                )));
            }
        }
        prev_rails.push(prev);
        next_rails.push(next);
    }
    Ok(RingPlan {
        order,
        prev_rails,
        next_rails,
    })
}

/// Picks sorted disjoint lane pairs for edge `a -> b`.
fn edge_lanes(
    pairs: &BTreeMap<(String, String), BTreeSet<(String, String)>>,
    roots: &BTreeMap<String, BTreeMap<String, usize>>,
    a: &str,
    b: &str,
) -> Result<Vec<(String, String)>, RingPlanError> {
    let ra = roots.get(a);
    let rb = roots.get(b);
    let mut ps: Vec<(usize, usize, String, String)> = pairs
        .get(&(a.to_string(), b.to_string()))
        .into_iter()
        .flatten()
        .filter_map(|(pa, pb)| {
            let root_a = *ra?.get(pa)?;
            let root_b = *rb?.get(pb)?;
            Some((root_a, root_b, pa.clone(), pb.clone()))
        })
        .collect();
    ps.sort_by(|x, y| {
        (x.0, x.1, ip_key(&x.2), ip_key(&x.3)).cmp(&(y.0, y.1, ip_key(&y.2), ip_key(&y.3)))
    });
    if ps.is_empty() {
        return Err(RingPlanError::NoAssignment(format!(
            "no active RoCE link between {a} and {b}"
        )));
    }
    let mut used_a = BTreeSet::new();
    let mut used_b = BTreeSet::new();
    let mut lanes = Vec::new();
    for (_, _, pa, pb) in ps {
        if !used_a.contains(&pa) && !used_b.contains(&pb) {
            used_a.insert(pa.clone());
            used_b.insert(pb.clone());
            lanes.push((pa, pb));
        }
    }
    Ok(lanes)
}

/// Maps ring prev/next IPv4 slices into `Fabric::Ring` via sysfs.
pub(crate) fn ring_fabric(
    prev_rails: &[String],
    next_rails: &[String],
) -> Result<Fabric, PlanError> {
    ring_fabric_with(prev_rails, next_rails, &roce_ports())
}

/// Maps ring prev/next IPv4 slices into `Fabric::Ring` from `ports`.
pub(crate) fn ring_fabric_with(
    prev_rails: &[String],
    next_rails: &[String],
    ports: &BTreeMap<Ipv4Addr, (Port, usize)>,
) -> Result<Fabric, PlanError> {
    if prev_rails.is_empty() || prev_rails.len() != next_rails.len() {
        return Err(PlanError::NoAssignment(
            "ring fabric requires matching non-empty prev and next lanes".into(),
        ));
    }
    Ok(Fabric::Ring {
        prev: map_ports(prev_rails, ports)?,
        next: map_ports(next_rails, ports)?,
    })
}

/// Claims a switchless RDMA ring with stale and probe retries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn claim_ring(
    daemon: &Daemon,
    link: &mut ClaimLink,
    opts: &ElectOpts,
    ms: &[MemberRow],
    snap: &Snapshot,
    head: Option<&str>,
    deadline: Option<Instant>,
    abort: Option<&AtomicBool>,
) -> Result<ElectedCluster, PlanError> {
    if !(2..=4).contains(&opts.ranks) {
        return Err(PlanError::NoAssignment(format!(
            "ring shape supports 2..=4 ranks, got {}",
            opts.ranks
        )));
    }
    let ids: BTreeMap<String, String> = ms
        .iter()
        .map(|m| (m.node_ip.clone(), m.node_id.clone()))
        .collect();
    let mut offers = BTreeMap::new();
    for m in ms {
        offers.insert(m.node_ip.clone(), parse_offers(m.offers.as_deref())?);
    }
    let roots: BTreeMap<String, BTreeMap<String, usize>> =
        member_meta(snap, &opts.group, ROOTS_META)
            .into_iter()
            .filter(|(ip, _)| ids.contains_key(ip))
            .map(|(ip, raw)| (ip, parse_roots(raw.as_deref().unwrap_or(""))))
            .collect();
    let shape = ClaimShape::ring(opts.ranks as u32);
    let mut attempt = 0usize;
    let mut unsolved: Option<Instant> = None;
    loop {
        if is_aborted(abort) {
            return Err(PlanError::Aborted);
        }
        let name = ring_name(&opts.group, opts.ranks, attempt);
        match link.claim(&name, &shape) {
            Ok(cv) => {
                if !cv.has_links() {
                    return Err(PlanError::NoAssignment(
                        "ring claim view lacks links; needs mentatd 0.24.0 or later".into(),
                    ));
                }
                match ring_plan(&cv.view, &ids, &roots, opts.ranks, &offers, head) {
                    Ok(plan) => {
                        let ranks = plan
                            .order
                            .into_iter()
                            .zip(plan.prev_rails)
                            .zip(plan.next_rails)
                            .map(|((node_ip, prev_rails), next_rails)| ElectedRank {
                                node_id: ids[&node_ip].clone(),
                                node_ip,
                                rails: Vec::new(),
                                prev_rails,
                                next_rails,
                            })
                            .collect();
                        return Ok(ElectedCluster {
                            ranks,
                            snapshot: snap.clone(),
                            claim_tag: cv.tag(),
                        });
                    }
                    Err(RingPlanError::Stale(msg)) => {
                        link.close();
                        if deadline.is_some_and(|d| Instant::now() >= d) {
                            return Err(PlanError::Timeout(msg));
                        }
                        if wait_hold(opts.hold, abort) {
                            return Err(PlanError::Aborted);
                        }
                    }
                    Err(RingPlanError::Incomplete(msg)) => {
                        attempt += 1;
                        if attempt >= opts.ring_attempts {
                            return Err(PlanError::NoAssignment(format!(
                                "{msg} ({} attempts)",
                                opts.ring_attempts
                            )));
                        }
                        if deadline.is_some_and(|d| Instant::now() >= d) {
                            return Err(PlanError::Timeout(msg));
                        }
                        if wait_hold(opts.ring_retry, abort) {
                            return Err(PlanError::Aborted);
                        }
                    }
                    Err(RingPlanError::NoAssignment(msg)) => {
                        return Err(PlanError::NoAssignment(msg));
                    }
                }
            }
            Err(WireError::Refused(refusal)) => {
                let kind = refusal.code_kind();
                if !kind.is_retryable() {
                    return Err(PlanError::NoAssignment(format!(
                        "ring claim {name} refused ({}): {}",
                        kind.as_str(),
                        refusal.error
                    )));
                }
                if kind == ErrorCode::UnsolvableClaim {
                    let first = *unsolved.get_or_insert_with(Instant::now);
                    if first.elapsed() >= opts.ring_settle {
                        let diag = why_no_ring(
                            daemon,
                            &opts.group,
                            opts.ranks,
                            &ids,
                            &roots,
                            &refusal.error,
                        );
                        return Err(PlanError::NoAssignment(diag));
                    }
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(PlanError::Timeout(format!(
                        "ring claim {} timed out ({}): {}",
                        opts.group,
                        kind.as_str(),
                        refusal.error
                    )));
                }
                if wait_hold(opts.hold, abort) {
                    return Err(PlanError::Aborted);
                }
            }
            Err(err) => {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(PlanError::Timeout(format!(
                        "ring claim {} timed out: {err}",
                        opts.group
                    )));
                }
                if wait_hold(opts.hold, abort) {
                    return Err(PlanError::Aborted);
                }
            }
        }
    }
}
