//! One served model over several ranks.

use std::net::{SocketAddr, TcpListener};
use std::time::Duration;
use tessera_engine::DType;
use tessera_engine::comm::{Error as CommError, Fabric, Transport};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::sums::Sum;
use tessera_engine::{Engine, Graph, Grid, Knobs, MoeShard, Place, Recipe, Settings};
use tessera_frontend_comm::{
    LinkInfo, Sums, arx_sums, choose_sums, exchange_caps, grid, join, meet, p2p, ports, resident,
    resolve_link, sockets, sockets_within, sum_wire_flag, sums_flag,
};

/// The flags for `Ranks::flag`.
pub const FLAGS: &str = "[--rank <n> --peers <ip:port>,... [--parts <a>,<b>,...] \
[--verbs <dev>[:<gid>],... | --ring <prev>,.../<next>,...] [--sums auto|host|grid|arx|p2p|whole] \
[--sum-wire f32|bf16|f16|fp8] [--moe ep|ep+<n>|tp|tp<n>]]";

/// Sums and control transports, any grid, and resolved link speed.
pub(crate) type Links = ([Box<dyn Transport>; 2], Grids, LinkInfo);

/// How long a reload waits for peers that still load.
const REJOIN: Duration = Duration::from_secs(3600);

/// A grid for the sums, or for resident steps.
pub(crate) enum Grids {
    None,
    Sums(Box<dyn Sum>),
    DualSums(Box<dyn Sum>, Box<dyn Sum>),
    Steps(Box<dyn Grid>),
}

/// This rank among its peers. No peers: one engine alone.
#[derive(Default)]
pub struct Ranks {
    rank: u32,
    /// Each rank's address, in rank order.
    peers: Vec<SocketAddr>,
    /// Each rank's share of split weights. Empty: even shares.
    parts: Vec<u32>,
    /// RDMA ports for the sums, after the ranks meet.
    fabric: Option<Fabric>,
    /// How sums run across ranks.
    sums: Sums,
    /// The dtype unpinned sums' parts cross as. `None`: the transport's.
    sum_wire: Option<DType>,
    /// The recipe's resident grid runs each step, sums inside.
    whole: bool,
    /// How routed experts split across ranks.
    moe: MoeShard,
    /// A bound listener for this rank. `None`: bind at join.
    listener: Option<TcpListener>,
}

impl Ranks {
    /// Takes `flag value`. `None` if either is bad.
    pub(crate) fn flag(&mut self, flag: &str, value: &str) -> Option<()> {
        match flag {
            "--rank" => self.rank = value.parse().ok()?,
            "--peers" => {
                let peers = value.split(',').map(|a| a.parse().ok());
                self.peers = peers.collect::<Option<_>>()?;
            }
            "--parts" => {
                let parts = value.split(',').map(|p| p.parse().ok());
                self.parts = parts.collect::<Option<_>>()?;
            }
            "--sums" if value == "whole" => self.whole = true,
            "--sums" => self.sums = sums_flag(value)?,
            "--sum-wire" => self.sum_wire = Some(sum_wire_flag(value)?),
            "--moe" => {
                self.moe = match value {
                    "ep" => MoeShard::Ep,
                    "tp" => MoeShard::Tp,
                    v if v.starts_with("ep+") => {
                        MoeShard::EpBal(v[3..].parse().ok().filter(|&n| n > 0)?)
                    }
                    v => MoeShard::Grid(v.strip_prefix("tp")?.parse().ok().filter(|&n| n > 0)?),
                };
            }
            "--verbs" => self.fabric = Some(Fabric::Mesh(ports(value).ok()?)),
            "--ring" => {
                let (prev, next) = value.split_once('/')?;
                let (prev, next) = (ports(prev).ok()?, ports(next).ok()?);
                self.fabric = Some(Fabric::Ring { prev, next });
            }
            _ => return None,
        }
        Some(())
    }

    /// Joins on `listener` instead of binding this rank's address.
    #[cfg(test)]
    pub(crate) fn listen(&mut self, listener: TcpListener) {
        self.listener = Some(listener);
    }

    /// One engine, with no peers.
    pub(crate) fn alone(&self) -> bool {
        self.peers.is_empty() && self.rank == 0
    }

    /// Total ranks in this run.
    pub(crate) fn count(&self) -> usize {
        self.peers.len().max(1)
    }

    /// This rank runs rank 0's launches and serves nothing.
    pub(crate) fn follows(&self) -> bool {
        self.rank != 0 && !tessera_engine::sizer::counting()
    }

    /// This rank's zero-based index.
    pub fn rank(&self) -> u32 {
        self.rank
    }

    /// How routed experts split across ranks.
    pub fn moe(&self) -> MoeShard {
        self.moe
    }

    /// The dtype unpinned sums' parts cross as, from `--sum-wire`.
    pub fn sum_wire(&self) -> Option<DType> {
        self.sum_wire
    }

    /// Each rank's share of split weights, from `--parts`.
    pub fn parts(&self) -> &[u32] {
        &self.parts
    }

    /// Joins the peers, if any, before a long load.
    pub(crate) fn join(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        progress: &Progress,
    ) -> Result<Option<Links>, String> {
        self.joined(settings, knobs, progress, None, false)
    }

    /// Joins again under `recipe`'s shape, waiting for slower peers.
    pub(crate) fn rejoin(
        &self,
        settings: &Settings,
        recipe: &Recipe,
    ) -> Result<Option<Links>, String> {
        let progress = &Progress::default();
        self.joined(settings, &recipe.shape, progress, Some(REJOIN), false)
    }

    /// Joins peers with optional patience and dual ARX grid.
    pub(crate) fn joined(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        progress: &Progress,
        wait: Option<Duration>,
        dual_arx: bool,
    ) -> Result<Option<Links>, String> {
        if self.peers.is_empty() && self.rank == 0 {
            return Ok(None);
        }
        if self.rank as usize >= self.peers.len() {
            return Err(format!("--rank {} needs --peers with it", self.rank));
        }
        if tessera_engine::sizer::counting() {
            let ranks = self.peers.len() as u32;
            let dry = || {
                Box::new(DryRank {
                    rank: self.rank,
                    ranks,
                }) as Box<dyn Transport>
            };
            return Ok(Some(([dry(), dry()], Grids::None, LinkInfo::default())));
        }
        let joining = progress.step("join ranks", Unit::Items, None);
        let links = self.join_peers(settings, knobs, wait, dual_arx)?;
        joining.finish();
        Ok(Some(links))
    }

    /// This rank's sockets to each peer, within `wait` if given.
    fn met(&self, wait: Option<Duration>) -> Result<Box<dyn Transport>, String> {
        let listener = match (&self.listener, wait) {
            (None, None) => {
                let met = meet(self.rank, &self.peers, None).map_err(|e| e.to_string())?;
                return Ok(Box::new(met));
            }
            (Some(l), _) => l.try_clone(),
            (None, Some(_)) => TcpListener::bind(self.peers[self.rank as usize]),
        };
        let addr = self.peers[self.rank as usize];
        let listener =
            listener.map_err(|e| format!("rank {} failed binding {addr}: {e}", self.rank))?;
        let met = match wait {
            Some(wait) => sockets_within(self.rank, listener, &self.peers, wait, None),
            None => sockets(self.rank, listener, &self.peers),
        };
        Ok(Box::new(met.map_err(|e| e.to_string())?))
    }

    fn join_peers(
        &self,
        settings: &Settings,
        knobs: &Knobs,
        wait: Option<Duration>,
        dual_arx: bool,
    ) -> Result<Links, String> {
        if (self.whole || matches!(self.sums, Sums::Grid | Sums::Arx)) && self.fabric.is_none() {
            return Err("--sums grid, arx or whole needs --verbs or --ring".into());
        }
        let mut met = self.met(wait)?;
        let loopback = self.peers.iter().all(|a| a.ip().is_loopback());
        let caps = exchange_caps(&mut *met, settings, self.fabric.as_ref(), loopback)
            .map_err(|e| e.to_string())?;
        if self.whole {
            let fabric = self.fabric.as_ref().expect("fabric checked");
            let steps = resident(&mut *met, fabric, settings)
                .map(Grids::Steps)
                .map_err(|e| e.to_string())?;
            let link = resolve_link(&mut *met, Sums::Grid, &caps, Some(fabric))
                .map_err(|e| e.to_string())?;
            let both = join(met, None).map_err(|e| e.to_string())?;
            return Ok((both, steps, link));
        }
        let auto = self.sums == Sums::Auto;
        let mut chosen = choose_sums(self.sums, &caps);
        let grids = match (chosen, &self.fabric) {
            (Sums::P2p, _) => match p2p(&mut *met, settings, knobs) {
                Ok(s) => Grids::Sums(s),
                Err(e) if auto => {
                    if self.rank == 0 {
                        eprintln!("rank 0: p2p unavailable ({e}), falling back to host");
                    }
                    chosen = Sums::Host;
                    Grids::None
                }
                Err(e) => return Err(e.to_string()),
            },
            (Sums::Grid, Some(fabric)) => grid(&mut *met, fabric, settings, knobs)
                .map(Grids::Sums)
                .map_err(|e| e.to_string())?,
            (Sums::Arx, Some(fabric)) => {
                let main =
                    arx_sums(&mut *met, fabric, settings, knobs).map_err(|e| e.to_string())?;
                match dual_arx {
                    true => Grids::DualSums(
                        main,
                        arx_sums(&mut *met, fabric, settings, knobs).map_err(|e| e.to_string())?,
                    ),
                    false => Grids::Sums(main),
                }
            }
            (Sums::Grid | Sums::Arx, None) => {
                return Err("--sums grid, arx or whole needs --verbs or --ring".into());
            }
            (Sums::Host | Sums::Auto, _) => Grids::None,
        };
        let link = resolve_link(&mut *met, chosen, &caps, self.fabric.as_ref())
            .map_err(|e| e.to_string())?;
        if self.rank == 0 {
            self.log_comms(auto, chosen, &grids, link);
        }
        let fabric = matches!(grids, Grids::None)
            .then_some(self.fabric.as_ref())
            .flatten();
        let both = join(met, fabric).map_err(|e| e.to_string())?;
        Ok((both, grids, link))
    }

    fn log_comms(&self, auto: bool, chosen: Sums, grids: &Grids, link: LinkInfo) {
        let wire = self
            .sum_wire
            .or_else(|| match grids {
                Grids::Sums(s) | Grids::DualSums(s, _) => Some(s.wire()),
                _ => None,
            })
            .map_or("auto", DType::name);
        if auto {
            eprintln!(
                "rank 0: sums auto -> {} (wire {wire}, link {})",
                chosen.name(),
                link.describe()
            );
        } else {
            eprintln!(
                "rank 0: sums {} (wire {wire}, link {})",
                chosen.name(),
                link.describe()
            );
        }
    }

    /// The engine, over `links` if the rank joined peers.
    pub(crate) fn open(
        &self,
        links: Option<Links>,
        graph: Graph,
        context: usize,
        (recipe, settings): (&Recipe, &Settings),
    ) -> Result<Engine, String> {
        let opened = match links {
            None => Engine::open(graph, context, recipe, settings),
            Some(([sums, control], grids, link)) => {
                let gpu = settings.gpu().is_some();
                let place = Place::mesh(self.peers.len(), self.parts.clone(), gpu).with_link(
                    link.latency,
                    link.rate,
                    link.tag,
                );
                if let MoeShard::Grid(tp) = self.moe
                    && tp > 1
                    && tp as usize != place.parts.ranks()
                    && place.parts.group(tp, 0).is_none()
                {
                    let n = place.parts.ranks();
                    return Err(format!(
                        "--moe tp{tp} requires even parts divisible by {tp} across {n} ranks"
                    ));
                }
                if let MoeShard::EpBal(x) = self.moe
                    && (place.parts.ranks() < 2 || place.parts.0.windows(2).any(|w| w[0] != w[1]))
                {
                    return Err(format!(
                        "--moe ep+{x} requires even parts across >= 2 ranks"
                    ));
                }
                let (sums_grid, steps) = match grids {
                    Grids::None => (None, None),
                    Grids::Sums(s) | Grids::DualSums(s, _) => (Some(s), None),
                    Grids::Steps(g) => (None, Some(g)),
                };
                let place = (place.with_grid(sums_grid))
                    .with_moe(self.moe)
                    .with_wire(self.sum_wire);
                let opened =
                    Engine::open_ranked(graph, context, (recipe, settings), place, sums, control);
                opened.and_then(|mut e| {
                    steps.map(|g| e.persist(g)).transpose()?;
                    Ok(e)
                })
            }
        };
        opened.map_err(|e| e.to_string())
    }
}

/// Offline transport used when sizing a ranked layout.
struct DryRank {
    rank: u32,
    ranks: u32,
}

impl Transport for DryRank {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.ranks
    }

    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        Ok(vec![mine.to_vec(); self.ranks as usize])
    }
}
