//! Mentat cluster session orchestration for serving and rendezvous.

use super::agent::{Agent, AgentConfig};
use super::agree::{ClusterSpec, agree};
use super::claim::ClaimLink;
use super::elect::{ElectOpts, ElectedRank, PlanError, ShapeMode, elect};
use super::rails::{mesh_fabric_with, node_view, probe_problems};
use super::ring::{ROOTS_META, format_roots, ring_fabric_with};
use super::wire::{Daemon, Gpu, Machine};
use crate::roce::roce_ports;
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tessera_engine::Settings;
use tessera_engine::comm::{Fabric, Port, Transport};

/// Default TCP port for multi-rank peer rendezvous.
const DEFAULT_PEER_PORT: u16 = 29500;

/// Default election timeout in seconds (`0` waits forever).
const DEFAULT_JOIN_TIMEOUT: u64 = 600;

/// Mentat cluster flags and environment defaults for one server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MentatConfig {
    /// Daemon host or `host:port`.
    pub addr: Option<String>,
    /// Cluster group name.
    pub group: Option<String>,
    /// Target cluster rank count.
    pub ranks: Option<u32>,
    /// Optional rank-0 IP or DNS hostname.
    pub head: Option<String>,
    /// Optional topology shape (`mesh` or `ring`).
    pub shape: Option<ShapeMode>,
    /// Optional TCP rendezvous peer port.
    pub peer_port: Option<u16>,
    /// Optional join timeout in seconds (`0` waits forever).
    pub join_timeout: Option<u64>,
}

impl MentatConfig {
    /// Whether mentat discovery or announcement is active.
    pub fn enabled(&self) -> bool {
        self.addr.is_some()
    }

    /// Active rank count, defaulting to 1 for solo announcement.
    pub fn effective_ranks(&self) -> u32 {
        self.ranks.unwrap_or(1)
    }

    /// Checks flag combinations and bounds before starting mentat.
    pub fn validate(&self, has_peers: bool, rank_set: bool) -> Result<(), String> {
        if self.ranks == Some(0) {
            return Err("--ranks must be at least 1".into());
        }
        if self.peer_port == Some(0) {
            return Err("--peer-port must be positive".into());
        }
        if let Some(addr) = self.addr.as_deref() {
            if has_peers || rank_set {
                return Err("cannot combine --mentat with --peers or --rank".into());
            }
            Daemon::parse(addr).map_err(|e| format!("--mentat {addr}: {e}"))?;
            let ranks = self.effective_ranks();
            if self.shape == Some(ShapeMode::Ring) && !(2..=4).contains(&ranks) {
                return Err(format!(
                    "--mentat-shape ring requires 2..=4 ranks, got {ranks}"
                ));
            }
        } else {
            if self.shape == Some(ShapeMode::Ring) {
                return Err("--mentat-shape ring requires --mentat".into());
            }
            if self.ranks.is_some_and(|n| n > 1) && !has_peers {
                return Err("--ranks > 1 requires --mentat or --peers".into());
            }
        }
        Ok(())
    }
}

/// Resolved rank assignment, peers, and RDMA fabric from mentat.
#[derive(Clone, Debug)]
pub struct ResolvedCluster {
    pub rank: u32,
    pub peers: Vec<SocketAddr>,
    pub fabric: Option<Fabric>,
}

/// Live mentat compute agent, optional ring claim, and API agent.
pub struct ClusterSession {
    daemon: Daemon,
    group: String,
    local_lan: String,
    spec: Option<ClusterSpec>,
    auto_mesh: bool,
    compute: Mutex<Option<Agent>>,
    api: Mutex<Option<Agent>>,
    claim: Mutex<Option<ClaimLink>>,
    serving: AtomicBool,
    stopped: AtomicBool,
}

impl ClusterSession {
    /// Registers with mentatd and elects peers when multi-rank.
    pub fn start(
        cfg: &MentatConfig,
        model: &str,
        parts: &[u32],
        has_fabric: bool,
        settings: &Settings,
        log: &dyn Fn(&str),
    ) -> Result<(Arc<Self>, Option<ResolvedCluster>), String> {
        Self::start_with(
            cfg,
            model,
            parts,
            has_fabric,
            machine_info(settings),
            None,
            None,
            &roce_ports,
            log,
        )
    }

    /// Starts a session with injectable machine, timers, and RoCE ports.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with(
        cfg: &MentatConfig,
        model: &str,
        parts: &[u32],
        has_fabric: bool,
        machine: Machine,
        hold: Option<Duration>,
        abort: Option<&AtomicBool>,
        ports_fn: &dyn Fn() -> BTreeMap<Ipv4Addr, (Port, usize)>,
        log: &dyn Fn(&str),
    ) -> Result<(Arc<Self>, Option<ResolvedCluster>), String> {
        let addr = cfg
            .addr
            .as_deref()
            .ok_or_else(|| "mentat is not configured".to_string())?;
        let daemon = Daemon::parse(addr).map_err(|e| format!("--mentat {addr}: {e}"))?;
        let group = cfg
            .group
            .clone()
            .filter(|g| !g.trim().is_empty())
            .unwrap_or_else(|| group_slug(model));
        let ranks = cfg.effective_ranks();
        let shape = cfg.shape.unwrap_or(ShapeMode::Mesh);
        let peer_port = cfg.peer_port.unwrap_or(DEFAULT_PEER_PORT);
        let timeout = Duration::from_secs(cfg.join_timeout.unwrap_or(DEFAULT_JOIN_TIMEOUT));

        let (mut local_lan, local_node_ip, local_node_id) = match daemon.local_status() {
            Ok(snap) => {
                let nv = node_view(&snap);
                (nv.lan, snap.node_ip, snap.node_id)
            }
            Err(_) => (String::new(), String::new(), String::new()),
        };

        let mut agent_cfg = AgentConfig::compute(daemon.clone(), &group, &local_lan, machine);
        agent_cfg
            .meta
            .insert("tessera.state".into(), "joining".into());
        agent_cfg
            .meta
            .insert("tessera.ranks".into(), ranks.to_string());
        agent_cfg
            .meta
            .insert("tessera.shape".into(), shape.name().into());
        agent_cfg.meta.insert("tessera.model".into(), model.into());
        if !parts.is_empty() {
            agent_cfg
                .meta
                .insert("tessera.parts".into(), format_parts(parts));
        }
        let compute = Agent::start(agent_cfg);

        if ranks <= 1 {
            compute.set_meta([("tessera.state", "loading"), ("tessera.rank", "0")]);
            log(&format!("mentat: group {group} solo (rank 0/1)"));
            let session = Arc::new(Self {
                daemon,
                group,
                local_lan,
                spec: None,
                auto_mesh: false,
                compute: Mutex::new(Some(compute)),
                api: Mutex::new(None),
                claim: Mutex::new(None),
                serving: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
            });
            return Ok((session, None));
        }

        let mut opts = ElectOpts::new(&group, ranks as usize);
        opts.head = cfg.head.clone();
        opts.shape = shape;
        opts.timeout = timeout;
        if let Some(h) = hold {
            opts.hold = h;
            opts.ring_retry = h;
            opts.ring_settle = h;
        }

        let mut claim = (shape == ShapeMode::Ring).then(|| {
            ClaimLink::new(
                daemon.clone(),
                &group,
                format!("tessera-ring-{}", std::process::id()),
            )
        });
        let mut last_roots: Option<String> = None;
        let mut publish = || -> Result<(), PlanError> {
            let ports = ports_fn();
            if ports.is_empty() {
                return Err(PlanError::NoAssignment(
                    "ring shape requires active RoCE v2 ports".into(),
                ));
            }
            let next = format_roots(&ports);
            if last_roots.as_deref() != Some(next.as_str()) {
                compute.set_meta([(ROOTS_META, next.as_str())]);
                last_roots = Some(next);
            }
            Ok(())
        };
        let elected = if shape == ShapeMode::Ring {
            elect(&daemon, &opts, claim.as_mut(), abort, Some(&mut publish))
        } else {
            elect(&daemon, &opts, None, abort, None)
        }
        .map_err(|e| e.to_string())?;

        let my_rank = resolve_rank(
            &elected.ranks,
            &local_lan,
            &local_node_ip,
            &local_node_id,
            compute.node_id().as_deref(),
        )
        .ok_or_else(|| format!("local host was not elected into mentat group {group}"))?;

        let mine = &elected.ranks[my_rank];
        local_lan = mine.node_ip.clone();
        let peers = build_peers(&elected.ranks, peer_port)?;

        let auto_mesh = shape == ShapeMode::Mesh && !has_fabric;
        let fabric = if has_fabric {
            None
        } else if shape == ShapeMode::Ring {
            let ports = ports_fn();
            Some(
                ring_fabric_with(&mine.prev_rails, &mine.next_rails, &ports)
                    .map_err(|e| e.to_string())?,
            )
        } else {
            for warn in probe_problems(
                &elected.snapshot,
                &elected.ranks,
                &mine.node_ip,
                &mine.rails,
            ) {
                log(&format!("mentat: warning: {warn}"));
            }
            let ports = ports_fn();
            mesh_fabric_with(&mine.rails, &ports).map_err(|e| e.to_string())?
        };

        let rail_ips = if auto_mesh {
            elected.ranks.iter().map(|r| r.rails.clone()).collect()
        } else {
            Vec::new()
        };
        let spec = ClusterSpec {
            model: model.to_string(),
            claim_tag: elected.claim_tag,
            rail_ips,
        };

        let rank_str = my_rank.to_string();
        compute.set_meta([
            ("tessera.state", "loading"),
            ("tessera.rank", rank_str.as_str()),
        ]);
        let transport = if fabric.is_some() { "rdma" } else { "tcp" };
        let peer_list = peers
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        log(&format!(
            "mentat: group {group} rank {my_rank}/{ranks} ({}, {transport}) peers: {peer_list}",
            shape.name()
        ));

        let session = Arc::new(Self {
            daemon,
            group,
            local_lan,
            spec: Some(spec),
            auto_mesh,
            compute: Mutex::new(Some(compute)),
            api: Mutex::new(None),
            claim: Mutex::new(claim),
            serving: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        });
        let resolved = ResolvedCluster {
            rank: my_rank as u32,
            peers,
            fabric,
        };
        Ok((session, Some(resolved)))
    }

    /// Runs pre-RDMA agreement and returns the authoritative fabric.
    pub fn agree_fabric(
        &self,
        boot: &mut dyn Transport,
        current: Option<&Fabric>,
    ) -> Result<Option<Fabric>, String> {
        self.agree_with(boot, current, &roce_ports)
    }

    /// Runs pre-RDMA agreement with injectable sysfs RoCE ports.
    pub(crate) fn agree_with(
        &self,
        boot: &mut dyn Transport,
        current: Option<&Fabric>,
        ports_fn: &dyn Fn() -> BTreeMap<Ipv4Addr, (Port, usize)>,
    ) -> Result<Option<Fabric>, String> {
        let Some(spec) = &self.spec else {
            return Ok(current.cloned());
        };
        let agreed = agree(boot, spec).map_err(|e| e.to_string())?;
        if !self.auto_mesh {
            return Ok(current.cloned());
        }
        let ports = ports_fn();
        mesh_fabric_with(&agreed.my_rails, &ports).map_err(|e| e.to_string())
    }

    /// Releases any held ring claim once peer join completes.
    pub fn release_claim(&self) {
        if let Some(mut link) = self.claim.lock().unwrap_or_else(|e| e.into_inner()).take() {
            link.close();
        }
    }

    /// Marks the compute agent as serving without API announcement.
    pub fn mark_serving(&self) {
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        if let Some(agent) = self
            .compute
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            agent.set_meta([("tessera.state", "serving")]);
        }
    }

    /// Marks serving and starts the GPU-less `services.openai` agent once.
    pub fn announce_serving(&self, port: u16) {
        if self.stopped.load(Ordering::Acquire) || self.serving.swap(true, Ordering::AcqRel) {
            return;
        }
        self.mark_serving();
        let lan = if !self.local_lan.is_empty() {
            self.local_lan.clone()
        } else {
            self.daemon
                .local_status()
                .ok()
                .map(|s| node_view(&s).lan)
                .unwrap_or_default()
        };
        let cfg = AgentConfig::api(self.daemon.clone(), &self.group, lan, port, "tessera");
        let agent = Agent::start(cfg);
        let mut slot = self.api.lock().unwrap_or_else(|e| e.into_inner());
        if self.stopped.load(Ordering::Acquire) {
            drop(agent);
            return;
        }
        *slot = Some(agent);
    }

    /// Stops API agent, releases claim, and stops compute agent.
    pub fn stop(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(mut api) = self.api.lock().unwrap_or_else(|e| e.into_inner()).take() {
            api.stop();
        }
        self.release_claim();
        if let Some(mut compute) = self
            .compute
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            compute.stop();
        }
    }
}

impl Drop for ClusterSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Builds a sanitized default `tessera-<slug>` group name from `model`.
pub(crate) fn group_slug(model: &str) -> String {
    let tail = model
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(model);
    let mut slug = String::new();
    let mut dash = false;
    for ch in tail.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || matches!(lower, '.' | '_' | '-') {
            if lower == '-' {
                if !slug.is_empty() && !dash {
                    slug.push('-');
                    dash = true;
                }
            } else {
                slug.push(lower);
                dash = false;
            }
        } else if !slug.is_empty() && !dash {
            slug.push('-');
            dash = true;
        }
    }
    let clean = slug.trim_matches('-');
    let body = if clean.is_empty() { "model" } else { clean };
    let mut out = format!("tessera-{body}");
    if out.len() > 64 {
        out.truncate(64);
        while out.ends_with('-') {
            out.pop();
        }
    }
    out
}

/// Reads host RAM, CPU count, and GPU info from `sizer`.
pub(crate) fn machine_info(settings: &Settings) -> Machine {
    let p = tessera_engine::sizer::platform(settings);
    let [host_total, _] = tessera_engine::sizer::host();
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let vendor = match p.backend.as_str() {
        "cuda" => "nvidia",
        "rocm" => "amd",
        "intel" => "intel",
        "metal" => "apple",
        other => other,
    };
    let index = settings.device.unwrap_or(0) as u32;
    let memory = if p.memory > 0 { p.memory } else { host_total };
    let uma = p.integrated || matches!(p.backend.as_str(), "host" | "cpu");
    Machine {
        memory: host_total,
        cpus,
        gpus: vec![Gpu {
            index,
            vendor: vendor.into(),
            name: p.name,
            memory,
            uma,
        }],
    }
}

/// Formats `--parts` shares as a comma-separated string.
fn format_parts(parts: &[u32]) -> String {
    parts
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// Finds this host's index in the elected rank list.
fn resolve_rank(
    ranks: &[ElectedRank],
    local_lan: &str,
    local_node_ip: &str,
    local_node_id: &str,
    agent_node_id: Option<&str>,
) -> Option<usize> {
    if !local_lan.is_empty()
        && let Some(i) = ranks.iter().position(|r| r.node_ip == local_lan)
    {
        return Some(i);
    }
    if !local_node_ip.is_empty()
        && let Some(i) = ranks.iter().position(|r| r.node_ip == local_node_ip)
    {
        return Some(i);
    }
    if !local_node_id.is_empty()
        && let Some(i) = ranks.iter().position(|r| r.node_id == local_node_id)
    {
        return Some(i);
    }
    agent_node_id.and_then(|id| ranks.iter().position(|r| r.node_id == id))
}

/// Builds rank-ordered `SocketAddr` peers on `peer_port`.
fn build_peers(ranks: &[ElectedRank], peer_port: u16) -> Result<Vec<SocketAddr>, String> {
    ranks
        .iter()
        .map(|r| {
            let ip: IpAddr = r
                .node_ip
                .parse()
                .map_err(|_| format!("invalid elected peer IP {:?}", r.node_ip))?;
            Ok(SocketAddr::new(ip, peer_port))
        })
        .collect()
}
