//! Dual-root RoCE link driven by a host proxy thread.

use crate::fabric::Fabric;
use crate::pace::{Pace, Spinning, Step};
use crate::pin::Pinning;
use crate::pin_cpu;
use crate::verbs::{Engine, Region};
use crate::{Error, Transport};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Send buffer bytes per parity.
pub const SEND_BYTES: usize = 64 << 20;
/// Receive slot bytes per peer per parity.
pub const SLOT_BYTES: usize = 16 << 20;
/// Maximum ranks supported by arx.
pub const MAX_RANKS: usize = 8;

/// Control word indexes in region 3.
const CTL_STOP: usize = 5;
const CTL_ERR: usize = 7;
const CTL_GPU_ERR: usize = 8;
/// Word offset of the 64-entry work ring in region 3.
const CTL_RING: usize = 16;
const RING_CAP: usize = 64;
const WORK_WORDS: usize = 7;

/// Scatter piece op posted by the GPU.
const MODE_SCATTER_PIECE: u64 = 3;
/// Single-lane full send op for small mesh collectives.
const MODE_FULL_SINGLE: u64 = 5;
/// Ring reduce-scatter hop 1 to paired neighbor.
const MODE_RS_RING_HOP1: u64 = 6;
/// Ring reduce-scatter hop 2 to cross neighbor.
const MODE_RS_RING_HOP2: u64 = 7;
/// Non-canonical NaN prefix tagging inline RDMA tail words.
const TAIL_TAG: u64 = 0x7FF5_D1A9_0000_0000;

/// Flag value encoding matching arx.cu (`seq * 32 + piece + 1`).
const FLAG_STRIDE: u64 = 32;

/// Device addresses and topology exposed to GPU kernels.
#[derive(Clone, Copy, Debug)]
pub struct ArxMem {
    pub send: u64,
    pub recv: u64,
    pub flag: u64,
    pub ctl: u64,
    pub rank: u32,
    pub ranks: u32,
    pub lanes: u32,
    pub mesh: bool,
}

/// Pinned RDMA buffers with a dedicated proxy thread.
pub struct ArxLink {
    mem: ArxMem,
    ctl: *const AtomicU64,
    fault: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
}

// The proxy thread owns the regions until drop joins it.
unsafe impl Send for ArxLink {}

impl ArxLink {
    pub const SEND_BYTES: usize = SEND_BYTES;
    pub const SLOT_BYTES: usize = SLOT_BYTES;

    /// Connects RDMA lanes over pinned memory and spawns the proxy.
    pub fn connect(
        rank: u32,
        ranks: u32,
        fabric: &Fabric,
        boot: &mut dyn Transport,
        pinning: Option<Arc<dyn Pinning>>,
    ) -> Result<Self, Error> {
        if ranks < 2 || ranks as usize > MAX_RANKS || rank >= ranks {
            let what = format!("arx rank {rank} of {ranks} (supports 2..={MAX_RANKS})");
            return Err(Error::Fit(what));
        }
        let pin = pinning
            .as_ref()
            .ok_or_else(|| Error::Fit("arx needs GPU pinned memory".into()))?;
        let sizes = [2 * SEND_BYTES, 2 * ranks as usize * SLOT_BYTES, 4096, 4096];
        let regions: Result<Vec<Region>, Error> =
            sizes.iter().map(|&n| Region::new(n, Some(pin))).collect();
        let engine = Engine::connect(rank, ranks, fabric, SLOT_BYTES, regions?, boot)?;
        let dev = |i: usize| {
            engine.regions[i]
                .device()
                .ok_or_else(|| Error::Fit(format!("arx region {i} has no device address")))
        };
        let mem = ArxMem {
            send: dev(0)?,
            recv: dev(1)?,
            flag: dev(2)?,
            ctl: dev(3)?,
            rank,
            ranks,
            lanes: engine.lanes as u32,
            mesh: engine.wiring.relay.is_none(),
        };
        let ctl = engine.regions[3].base as *const AtomicU64;
        let fault = Arc::new(Mutex::new(None));
        let shared = Arc::clone(&fault);
        let ready = Arc::new(AtomicBool::new(false));
        let ready_tx = Arc::clone(&ready);
        let thread = thread::Builder::new()
            .name(format!("arx-proxy-{rank}"))
            .spawn(move || run_proxy(engine, shared, ready_tx))?;
        while !ready.load(Ordering::Acquire) {
            thread::yield_now();
        }
        Ok(Self {
            mem,
            ctl,
            fault,
            thread: Some(thread),
        })
    }

    pub fn mem(&self) -> ArxMem {
        self.mem
    }

    /// Returns any proxy or GPU wait error.
    pub fn check(&self) -> Result<(), Error> {
        let ctl = |i: usize| unsafe { &*self.ctl.add(i) };
        if ctl(CTL_ERR).load(Ordering::Acquire) != 0 {
            let msg = self
                .fault
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "arx proxy stopped".into());
            return Err(Error::Link(msg));
        }
        let gpu = ctl(CTL_GPU_ERR).load(Ordering::Acquire);
        if gpu != 0 {
            let why = match gpu {
                1 => "saw proxy error",
                2 => "timed out waiting for peers",
                _ => "failed",
            };
            return Err(Error::Link(format!("arx rank {} GPU {why}", self.mem.rank)));
        }
        Ok(())
    }
}

impl Drop for ArxLink {
    fn drop(&mut self) {
        let stop = unsafe { &*self.ctl.add(CTL_STOP) };
        stop.store(1, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn record_fault(engine: &Engine, fault: &Mutex<Option<String>>, err: Error) {
    let msg = format!("arx rank {} proxy: {err}", engine.rank);
    eprintln!("{msg}");
    if let Ok(mut slot) = fault.lock() {
        *slot = Some(msg);
    }
    engine.regions[3].word(CTL_ERR).store(1, Ordering::Release);
}

fn run_proxy(mut engine: Engine, fault: Arc<Mutex<Option<String>>>, ready: Arc<AtomicBool>) {
    let _pin = pin_cpu::isolate_current_thread();
    ready.store(true, Ordering::Release);
    if let Err(err) = proxy_loop(&mut engine, Spinning::default()) {
        record_fault(&engine, &fault, err);
    }
}

fn flag_val(seq: u64, piece: u64) -> u64 {
    seq * FLAG_STRIDE + piece + 1
}

#[derive(Clone, Copy)]
struct RelayWork {
    seq: u64,
    piece: u64,
    lo: usize,
    hi: usize,
    scatter: bool,
}

struct RingHop {
    op: u64,
    flag: u64,
    par: usize,
    slice: usize,
    lo: usize,
    len: usize,
    slot: usize,
}

fn post_ring_rs(
    engine: &mut Engine,
    hop: RingHop,
    (from, to): (usize, usize),
) -> Result<(), Error> {
    let RingHop {
        op,
        flag,
        par,
        slice,
        lo,
        len,
        slot,
    } = hop;
    let rank = engine.rank;
    let (pair_ch, cross_ch) = if rank.is_multiple_of(2) {
        (to, from)
    } else {
        (from, to)
    };
    let pair_peer = engine.wiring.channels[pair_ch].peer;
    let cross_peer = engine.wiring.channels[cross_ch].peer;
    if op == MODE_RS_RING_HOP1 {
        let opp = ((rank + 2) % engine.ranks) as usize;
        let opp_src = opp * slice + lo;
        return engine.post(
            pair_ch,
            (0, par * SEND_BYTES + opp_src),
            len,
            engine.slot(par, pair_peer) + lo,
            pair_peer,
            flag,
        );
    }
    let cross_src = cross_peer as usize * slice + lo;
    let pair_src = pair_peer as usize * slice + lo;
    engine.post(
        cross_ch,
        (0, par * SEND_BYTES + cross_src),
        len,
        slot,
        rank,
        flag,
    )?;
    engine.post(
        pair_ch,
        (0, par * SEND_BYTES + pair_src),
        len,
        slot,
        rank,
        flag,
    )
}

/// Assigns a balanced RDMA lane for single-lane mesh traffic.
pub fn single_lane_for(rank: usize, peer: usize, ranks: usize, lanes: usize) -> usize {
    if lanes <= 1 || ranks < 2 {
        return 0;
    }
    let dist = (peer + ranks - rank) % ranks;
    let full = ((ranks - 1) / lanes) * lanes;
    if dist <= full {
        return (dist - 1) % lanes;
    }
    let rem = dist - full - 1;
    let off = rem + usize::from(lanes.is_multiple_of(2) && rem >= lanes / 2);
    (rank + lanes - (off % lanes)) % lanes
}

fn post_work(
    engine: &mut Engine,
    sends: &[usize],
    base: usize,
    poll: bool,
) -> Result<Option<RelayWork>, Error> {
    let w = |i: usize| engine.regions[3].word(base + i).load(Ordering::Relaxed);
    let op = w(0);
    let seq = w(1);
    let piece = w(2);
    let slice = w(3) as usize;
    let lo = w(4) as usize;
    let hi = w(5) as usize;
    let par = (seq & 1) as usize;
    let len = hi.saturating_sub(lo);
    let rank = engine.rank;
    let slot = engine.slot(par, rank) + lo;
    let flag = flag_val(seq, piece);
    if matches!(op, MODE_RS_RING_HOP1 | MODE_RS_RING_HOP2)
        && let Some(relay) = engine.wiring.relay
    {
        let hop = RingHop {
            op,
            flag,
            par,
            slice,
            lo,
            len,
            slot,
        };
        post_ring_rs(engine, hop, relay)?;
        if poll {
            engine.poll()?;
        }
        return Ok(None);
    }
    let send_base = par * SEND_BYTES + lo;
    let tail_off = (len + 7) & !7;
    if op == MODE_FULL_SINGLE {
        engine.regions[0]
            .word((send_base + tail_off) / 8)
            .store(flag ^ TAIL_TAG, Ordering::Release);
    }
    let scatter = op == MODE_SCATTER_PIECE;
    if scatter && let Some((from, to)) = engine.wiring.relay {
        // Balance ring links: even clockwise, odd counter-clockwise.
        let hop = if rank.is_multiple_of(2) { to } else { from };
        let via = engine.wiring.channels[hop].peer;
        let opp = (rank + 2) % engine.ranks;
        let src = opp as usize * slice + lo;
        engine.post(
            hop,
            (0, par * SEND_BYTES + src),
            len,
            engine.slot(par, via) + lo,
            via,
            flag,
        )?;
    }
    for &c in sends {
        let peer = engine.wiring.channels[c].peer as usize;
        if op == MODE_FULL_SINGLE {
            let lane = single_lane_for(rank as usize, peer, engine.ranks as usize, engine.lanes);
            engine.post_lane_raw(c, lane, (0, send_base), tail_off + 8, slot)?;
        } else {
            let src = match scatter {
                true => peer * slice + lo,
                false => lo,
            };
            engine.post(c, (0, par * SEND_BYTES + src), len, slot, rank, flag)?;
        }
    }
    if poll {
        engine.poll()?;
    }
    Ok(Some(RelayWork {
        seq,
        piece,
        lo,
        hi,
        scatter,
    }))
}

fn proxy_loop(engine: &mut Engine, mut pace: impl Pace) -> Result<(), Error> {
    let mut ring_done = 0u64;
    let mut pending: VecDeque<RelayWork> = VecDeque::with_capacity(32);
    let sends = engine.wiring.sends.clone();
    let relay = engine.wiring.relay;
    while engine.regions[3].word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if let Some((from, to)) = relay {
            let prev = engine.wiring.channels[from].peer;
            let next = engine.wiring.channels[to].peer;
            let rank = engine.rank;
            while let Some(&item) = pending.front() {
                let par = (item.seq & 1) as usize;
                let flag = flag_val(item.seq, item.piece);
                let (src_peer, out_ch, dst_peer) = match item.scatter {
                    true if rank.is_multiple_of(2) => (rank, from, next),
                    true => (rank, to, prev),
                    false => (prev, to, prev),
                };
                if !engine.arrived(src_peer, flag) {
                    break;
                }
                pending.pop_front();
                let src_slot = engine.slot(par, src_peer) + item.lo;
                let dst_slot = engine.slot(par, dst_peer) + item.lo;
                let len = item.hi.saturating_sub(item.lo);
                engine.post(out_ch, (1, src_slot), len, dst_slot, dst_peer, flag)?;
                pace.worked();
            }
        }
        let ring_base = CTL_RING + (ring_done as usize % RING_CAP) * WORK_WORDS;
        let tag = engine.regions[3]
            .word(ring_base + WORK_WORDS - 1)
            .load(Ordering::Acquire);
        if tag == ring_done + 1 {
            pace.worked();
            ring_done += 1;
            if let Some(item) = post_work(engine, &sends, ring_base, ring_done.is_multiple_of(16))?
                && relay.is_some()
            {
                pending.push_back(item);
            }
            continue;
        }
        match pace.idle(relay.is_some() && !pending.is_empty()) {
            Step::Spin => std::hint::spin_loop(),
            Step::Poll => engine.poll()?,
            Step::Nap(nap) => {
                engine.poll()?;
                thread::sleep(nap);
            }
        }
    }
    Ok(())
}
