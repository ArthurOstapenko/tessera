//! Dual-root RoCE link driven by a host proxy thread.

use crate::fabric::Fabric;
use crate::pace::{Pace, Spinning, Step};
use crate::pin::Pinning;
use crate::pin_cpu;
use crate::verbs::Engine;
use crate::{Error, Transport};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

/// Send buffer bytes per parity.
pub const SEND_BYTES: usize = 64 << 20;
/// Epilogue-direct staging slots appended after parity buffers.
pub const DIRECT_SLOTS: usize = 3;
/// Byte stride per epilogue-direct staging slot.
pub const DIRECT_SLOT_BYTES: usize = 256 << 10;
/// Receive slot bytes per peer per parity.
pub const SLOT_BYTES: usize = 16 << 20;
/// Maximum ranks supported by arx.
pub const MAX_RANKS: usize = 8;

/// Control word indexes in region 3.
const CTL_STOP: usize = 5;
const CTL_ERR: usize = 7;
const CTL_GPU_ERR: usize = 8;
const CTL_DIRECT_ACK: usize = 9;
const CTL_QUIESCED: usize = 11;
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
/// Direct-staged full send from a fixed slot in region 0.
const MODE_DIRECT_FULL: u64 = 8;
/// Tag bit marking signaled direct-stage send completions.
const DIRECT_WR_TAG: u64 = 1u64 << 63;
const DIRECT_QP_SHIFT: u32 = 55;
const DIRECT_SEQ_MASK: u64 = (1u64 << DIRECT_QP_SHIFT) - 1;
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
    pub const DIRECT_SLOTS: usize = DIRECT_SLOTS;
    pub const DIRECT_SLOT_BYTES: usize = DIRECT_SLOT_BYTES;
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
        let send_total = 2 * SEND_BYTES + DIRECT_SLOTS * DIRECT_SLOT_BYTES;
        let sizes = [send_total, 2 * ranks as usize * SLOT_BYTES, 4096, 4096];
        let engine =
            Engine::connect_regions(rank, ranks, fabric, SLOT_BYTES, &sizes, Some(pin), boot)?;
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

fn direct_wr_id(qp_idx: usize, seq: u64) -> u64 {
    DIRECT_WR_TAG | ((qp_idx as u64) << DIRECT_QP_SHIFT) | (seq & DIRECT_SEQ_MASK)
}

fn retire_tag(inflight: &mut VecDeque<(u64, u128)>, id: u64) {
    if (id & DIRECT_WR_TAG) == 0 {
        return;
    }
    let qp_idx = ((id >> DIRECT_QP_SHIFT) & 0x7F) as u32;
    let seq = id & DIRECT_SEQ_MASK;
    if let Some((_, mask)) = inflight.iter_mut().find(|(s, _)| *s == seq) {
        *mask &= !(1u128 << qp_idx);
    }
}

fn clear_reset(inflight: &mut VecDeque<(u64, u128)>, reset: u128) {
    for (_, mask) in inflight.iter_mut() {
        *mask &= !reset;
    }
    inflight.retain(|&(_, mask)| mask != 0);
}

fn publish_acked(engine: &Engine, inflight: &mut VecDeque<(u64, u128)>) {
    let mut acked = None;
    while let Some(&(seq, mask)) = inflight.front() {
        if mask != 0 {
            break;
        }
        inflight.pop_front();
        acked = Some(seq);
    }
    if let Some(seq) = acked {
        engine.regions[3]
            .word(CTL_DIRECT_ACK)
            .store(seq, Ordering::Release);
    }
}

fn wait_stop(
    engine: &mut Engine,
    inflight: &mut VecDeque<(u64, u128)>,
    fault: Option<(&Mutex<Option<String>>, Error)>,
) {
    let (all_ok, reset) = engine.quiesce();
    clear_reset(inflight, reset);
    if let Some((slot, err)) = fault {
        record_fault(engine, slot, err);
    }
    let mut quiesced = all_ok || inflight.is_empty();
    if quiesced {
        engine.regions[3]
            .word(CTL_QUIESCED)
            .store(1, Ordering::Release);
    }
    let started = std::time::Instant::now();
    while engine.regions[3].word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if !quiesced {
            engine.poll_drain(|id| retire_tag(inflight, id));
            let (ok, r) = engine.quiesce();
            clear_reset(inflight, r);
            if ok || inflight.is_empty() || started.elapsed() >= std::time::Duration::from_secs(10)
            {
                quiesced = true;
                engine.regions[3]
                    .word(CTL_QUIESCED)
                    .store(1, Ordering::Release);
            }
        }
        thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn run_proxy(mut engine: Engine, fault: Arc<Mutex<Option<String>>>, ready: Arc<AtomicBool>) {
    let _pin = pin_cpu::isolate_current_thread();
    ready.store(true, Ordering::Release);
    let mut direct_inflight: VecDeque<(u64, u128)> = VecDeque::with_capacity(8);
    if let Err(err) = proxy_loop(&mut engine, Spinning::default(), &mut direct_inflight) {
        wait_stop(&mut engine, &mut direct_inflight, Some((&fault, err)));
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

fn drain_direct(engine: &Engine, inflight: &mut VecDeque<(u64, u128)>) -> Result<(), Error> {
    let res = engine.poll_with(|id| retire_tag(inflight, id));
    if res.is_ok() {
        publish_acked(engine, inflight);
    }
    res
}

fn post_work(
    engine: &mut Engine,
    sends: &[usize],
    base: usize,
    poll: bool,
    inflight: &mut VecDeque<(u64, u128)>,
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
            drain_direct(engine, inflight)?;
        }
        return Ok(None);
    }
    let direct = op == MODE_DIRECT_FULL;
    let single = op == MODE_FULL_SINGLE;
    if direct {
        let off = slice.checked_sub(2 * SEND_BYTES);
        let ok = lo == 0
            && off.is_some_and(|o| {
                o.is_multiple_of(DIRECT_SLOT_BYTES) && o / DIRECT_SLOT_BYTES < DIRECT_SLOTS
            })
            && len <= DIRECT_SLOT_BYTES;
        if !ok {
            return Err(Error::Link("arx direct send offset out of bounds".into()));
        }
    }
    let send_base = if direct { slice } else { par * SEND_BYTES + lo };
    let tail_off = (len + 7) & !7;
    if single {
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
    let mut direct_mask = 0u128;
    for &c in sends {
        let peer = engine.wiring.channels[c].peer as usize;
        if single {
            let lane = single_lane_for(rank as usize, peer, engine.ranks as usize, engine.lanes);
            engine.post_lane_raw(c, lane, (0, send_base), tail_off + 8, slot)?;
        } else if direct {
            match engine.post_direct(c, (0, send_base), len, slot, rank, flag, |q| {
                direct_wr_id(q, seq)
            }) {
                Ok(m) => direct_mask |= m,
                Err((m, err)) => {
                    let mask = direct_mask | m;
                    if mask != 0 {
                        inflight.push_back((seq & DIRECT_SEQ_MASK, mask));
                    }
                    return Err(err);
                }
            }
        } else {
            let src = match scatter {
                true => par * SEND_BYTES + peer * slice + lo,
                false => send_base,
            };
            engine.post(c, (0, src), len, slot, rank, flag)?;
        }
    }
    if direct {
        if direct_mask == 0 {
            engine.regions[3]
                .word(CTL_DIRECT_ACK)
                .store(seq, Ordering::Release);
        } else {
            inflight.push_back((seq & DIRECT_SEQ_MASK, direct_mask));
        }
    }
    if poll || !inflight.is_empty() {
        drain_direct(engine, inflight)?;
    }
    Ok(Some(RelayWork {
        seq,
        piece,
        lo,
        hi,
        scatter,
    }))
}

fn proxy_loop(
    engine: &mut Engine,
    mut pace: impl Pace,
    direct_inflight: &mut VecDeque<(u64, u128)>,
) -> Result<(), Error> {
    let mut ring_done = 0u64;
    let mut pending: VecDeque<RelayWork> = VecDeque::with_capacity(32);
    let sends = engine.wiring.sends.clone();
    let relay = engine.wiring.relay;
    while engine.regions[3].word(CTL_STOP).load(Ordering::Acquire) == 0 {
        if engine.regions[3].word(CTL_GPU_ERR).load(Ordering::Acquire) != 0 {
            wait_stop(engine, direct_inflight, None);
            return Ok(());
        }
        if !direct_inflight.is_empty() {
            drain_direct(engine, direct_inflight)?;
        }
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
            if let Some(item) = post_work(
                engine,
                &sends,
                ring_base,
                ring_done.is_multiple_of(16),
                direct_inflight,
            )? && relay.is_some()
            {
                pending.push_back(item);
            }
            continue;
        }
        let busy = (relay.is_some() && !pending.is_empty()) || !direct_inflight.is_empty();
        match pace.idle(busy) {
            Step::Spin => std::hint::spin_loop(),
            Step::Poll => drain_direct(engine, direct_inflight)?,
            Step::Nap(nap) => {
                drain_direct(engine, direct_inflight)?;
                thread::sleep(nap);
            }
        }
    }
    Ok(())
}
