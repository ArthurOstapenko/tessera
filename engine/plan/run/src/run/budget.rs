//! Memory budget, drafter reserve, and ledger methods on `Base`.

use super::Base;
use crate::Error;
use crate::held::Holds;
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::Platform;

/// Rounds growing integrated-memory scratch allocations to avoid bucket thrash.
pub fn unified_scratch_grow(
    bytes: usize,
    holds: Holds,
    table: Option<usize>,
    slack: &mut u64,
) -> usize {
    let target = match holds {
        _ if *slack == 0 => return bytes,
        Holds::Other if (4 << 20..256 << 20).contains(&bytes) => 256 << 20,
        Holds::Other if (256 << 20..512 << 20).contains(&bytes) => 512 << 20,
        Holds::Other if bytes >= (512 << 20) => bytes.next_multiple_of(256 << 20),
        Holds::Control if table != Some(bytes) && (4 << 10..1 << 20).contains(&bytes) => 4 << 20,
        Holds::Control if table != Some(bytes) && (1 << 20..16 << 20).contains(&bytes) => 16 << 20,
        _ => return bytes,
    };
    let add = target.saturating_sub(bytes) as u64;
    if add == 0 || add > *slack {
        return bytes;
    }
    *slack -= add;
    target
}

/// Budget bytes charged for a `peak` reserve.
pub fn reserve_charge(memory: Memory, peak: u64, leased: u64) -> u64 {
    match memory {
        Memory::Device => peak.saturating_sub(leased.min(peak)),
        _ => peak,
    }
}

/// Reserve bytes kept spare under [`Memory::Device`].
pub fn device_reserve(memory: u64, integrated: bool) -> u64 {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let five_pct = memory / 20;
    if integrated {
        let three_pct = ((u128::from(memory) * 3) / 100) as u64;
        (2 * GIB).min((512 * MIB).min(five_pct).max(three_pct))
    } else {
        (2560 * MIB).min(five_pct)
    }
}

/// Plan memory budget for `memory` on `mem` bytes.
pub fn device_budget(memory: Memory, mem: u64, integrated: bool) -> Option<u64> {
    match memory {
        Memory::Off => None,
        Memory::Bytes(bytes) => Some(bytes),
        Memory::Device if mem == 0 => None,
        Memory::Device => Some(mem.saturating_sub(device_reserve(mem, integrated))),
    }
}

impl Base {
    /// Empty, with the plan budget `memory` gives on `platform`.
    pub fn new(memory: Memory, platform: &Platform) -> Self {
        Self {
            budget: device_budget(memory, platform.memory, platform.integrated),
            device_memory: memory == Memory::Device,
            ..Self::default()
        }
    }

    /// Empty, sharing `settings.ledger` on `platform`.
    pub fn for_settings(settings: &Settings, platform: &Platform) -> Self {
        let mut base = Self::new(settings.memory, platform);
        base.lease = Some(settings.ledger.claim(&platform.backend));
        base
    }

    /// Peer ordinary and carveout bytes on this backend.
    pub fn other_pair(&self) -> (u64, u64) {
        self.lease.as_ref().map_or((0, 0), |l| l.others_pair())
    }

    /// Bytes currently reserved by this runner in the ledger.
    pub fn reserved_bytes(&self) -> u64 {
        self.lease.as_ref().map_or(0, |l| l.get())
    }

    /// Peer bytes charged against `self.budget`, floored by `reserve_charged`.
    pub fn peer_charge(&self) -> u64 {
        let (ord, attic) = self.other_pair();
        ord.max(self.reserve_charged)
            .saturating_add(attic.saturating_sub(self.attic_open))
    }

    /// Remaining budget after peers, reserved peak, and host pool.
    pub fn avail_budget(&self) -> Option<u64> {
        self.budget.map(|l| {
            l.saturating_sub(self.peer_charge())
                .saturating_sub(self.host_pool)
        })
    }

    /// Over-budget error when `local`, host pool, and peers exceed budget.
    pub fn over_budget(&self, local: u64) -> Option<Error> {
        let (budget, planned) = (
            self.budget?,
            local
                .saturating_add(self.host_pool)
                .saturating_add(self.peer_charge()),
        );
        (planned > budget).then_some(Error::OverBudget { planned, budget })
    }

    /// Atomically checks `self.budget` and reserves `local` plus host pool.
    pub fn try_reserve(&self, local: u64) -> Result<(), Error> {
        let need = local.saturating_add(self.host_pool);
        match &self.lease {
            Some(l) => l
                .try_reserve_floor(need, self.budget, self.reserve_charged, self.attic_open)
                .map(|_| ())
                .map_err(|(planned, budget)| Error::OverBudget { planned, budget }),
            None => self.over_budget(local).map_or(Ok(()), Err),
        }
    }

    /// Live bytes held or planned plus host pool and `extra`.
    pub fn live_bytes(&self, extra: u64) -> u64 {
        let held = self.held.total() + self.held.pending_var_bytes() + self.beside + self.stage;
        held.max(self.planned())
            .saturating_add(self.host_pool)
            .saturating_add(extra)
    }

    /// Reserves `bytes` for a unified-memory host pool with `attic` credit.
    pub fn set_host_pool_net(&mut self, bytes: u64, attic: u64) -> Result<(), Error> {
        let local = self.live_bytes(0).saturating_sub(self.host_pool);
        let need = local.saturating_add(bytes);
        match &self.lease {
            Some(l) => l
                .try_reserve_floor(need, self.budget, self.reserve_charged, self.attic_open)
                .map(|_| ())
                .map_err(|(planned, budget)| Error::OverBudget { planned, budget })?,
            None => {
                if let Some(budget) = self.budget {
                    let planned = need.saturating_add(self.peer_charge());
                    if planned > budget {
                        return Err(Error::OverBudget { planned, budget });
                    }
                }
            }
        }
        self.host_pool = bytes;
        self.sync_ledger_net(0, attic);
        Ok(())
    }

    /// Updates this runner's reservation in the shared backend ledger.
    pub fn sync_ledger(&self, extra: u64) {
        self.sync_ledger_net(extra, 0);
    }

    /// Updates this runner's ordinary-memory reservation net of `attic` bytes.
    pub fn sync_ledger_net(&self, extra: u64, attic: u64) {
        if let Some(lease) = &self.lease {
            let live = self.live_bytes(extra);
            let credit = attic.min(live);
            lease.set_net(live - credit, credit);
        }
    }

    /// Extends a device-derived budget with external carveout bytes.
    pub fn extend_budget(&mut self, extra: u64) {
        self.budget = self.budget.map(|b| b.saturating_add(extra));
    }

    /// Sets device budget and reserve from `s` and `avail`.
    pub fn set_device_reserve(&mut self, s: &Settings, avail: u64) {
        if s.memory == Memory::Device {
            self.extend_budget(avail);
            self.attic_open = self.other_pair().1;
        } else {
            self.attic_open = 0;
        }
        let (m, p) = (s.memory, s.memory_reserve);
        let l = if m == Memory::Device {
            s.memory_reserve_attic.min(p)
        } else {
            0
        };
        self.record_reserve(p, s.memory_held, l, reserve_charge(m, p, l));
    }

    /// Records the reserve's parts without touching the raw budget.
    pub fn record_reserve(&mut self, peak: u64, held: u64, leased: u64, charged: u64) {
        (self.reserve, self.reserve_charged) = (peak, charged);
        (self.reserve_held, self.reserve_attic) = (held.min(peak), leased.min(peak));
    }

    /// Raw memory budget in bytes, if bounded.
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }
}

/// Breakdown when staging exceeds the memory cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageReject {
    pub projected: u64,
    pub cap: u64,
    pub delta: u64,
    pub largest: u64,
    pub high: [u64; 5],
    pub kept_ov: u64,
    pub total: u64,
    pub live_avail: Option<u64>,
}

/// Checks staged weight fit, returning rejection details on failure.
pub(crate) fn stage_fits_res(
    runner: &dyn super::Run,
    (net_extra, largest): (u64, u64),
    (full, kept_overlap): ([u64; 5], u64),
    ((knob_reserve, held_reserve), live_avail): ((u64, u64), Option<u64>),
) -> Result<u64, StageReject> {
    let pending = runner.held().pending_var_bytes();
    if net_extra == 0 && pending == 0 {
        return Ok(0);
    }
    let base = runner.base();
    let Some(budget) = base.budget() else {
        return Ok(0);
    };
    let platform = runner.platform();
    let beside = base
        .beside
        .saturating_add(base.stage)
        .saturating_add(base.host_pool);
    let [bw, bk, bt, bn, bc, bp] = crate::sizer::plan_parts(runner.plan());
    let rounded_base = [bw, pending, bk, bt, bn, bc, bp, beside]
        .into_iter()
        .fold(0u64, u64::saturating_add);
    let base_bytes = runner
        .held()
        .total()
        .saturating_add(pending)
        .saturating_add(beside)
        .max(rounded_base)
        .max(base.planned().saturating_add(pending));
    // Non-zoned scratch drops before growing, avoiding overlap spikes.
    let grow = |f: u64, b: u64| {
        if f > b {
            f.saturating_mul(2).saturating_sub(b)
        } else {
            0
        }
    };
    let sgrow: fn(u64, u64) -> u64 = if runner.plan().zoned() {
        grow
    } else {
        u64::saturating_sub
    };
    let [fk, ft, fn_, fc, fp] = full;
    let unified = platform.integrated || platform.backend == "host";
    let disjoint = unified && !runner.plan().zoned() && !runner.plan().kept_pool_caps.is_empty();
    let (gt, gn) = (grow(ft, bt), grow(fn_, bn));
    let scratch_grow = sgrow(fc, bc).saturating_add(sgrow(fp, bp));
    let kv_scratch = if fk > bk {
        let (ov, base_kv) = (kept_overlap.min(fk), fk.saturating_sub(bk));
        if disjoint {
            base_kv.saturating_add(ov.max(scratch_grow))
        } else {
            base_kv.saturating_add(ov).saturating_add(scratch_grow)
        }
    } else {
        scratch_grow
    };
    let need_extra = [net_extra, kv_scratch, gt, gn]
        .into_iter()
        .fold(0u64, u64::saturating_add);
    let peak = base.reserve.max(knob_reserve);
    let held = base.reserve_held.max(held_reserve).min(peak);
    let leased = if base.device_memory {
        base.reserve_attic.min(peak)
    } else {
        0
    };
    let memory = if base.device_memory {
        Memory::Device
    } else {
        Memory::Off
    };
    let charged = reserve_charge(memory, peak, leased);
    let (peers, peer_attic) = base.other_pair();
    let attic_delta = peer_attic.saturating_sub(base.attic_open);
    let total = if base.device_memory {
        charged
            .max(peers)
            .max(base.live)
            .saturating_add(attic_delta)
    } else {
        charged.max(peers).saturating_add(attic_delta)
    };
    let reject = |projected, cap| StageReject {
        projected,
        cap,
        delta: net_extra,
        largest,
        high: full,
        kept_ov: kept_overlap,
        total,
        live_avail,
    };
    let mem = platform.memory;
    if unified {
        // Unified RAM also holds OS, load copies, and drafters.
        let spare = device_reserve(mem, platform.integrated);
        let base_cap = if mem > 0 {
            budget.min(mem.saturating_sub(spare))
        } else {
            budget
        };
        let mut cap = base_cap.saturating_sub(total);
        let unheld = peak.saturating_sub(held);
        if let Some(avail) = live_avail {
            let held_now = runner.held().total().saturating_add(base.host_pool);
            let live_spare = spare.min(device_reserve(
                avail.saturating_add(held_now),
                platform.integrated,
            ));
            let live = avail
                .saturating_add(held_now)
                .saturating_sub(live_spare)
                .saturating_sub(unheld);
            cap = cap.min(live);
        }
        let load_pk = base_bytes.saturating_add(net_extra).saturating_add(largest);
        let run_pk = base_bytes.saturating_add(need_extra);
        let projected = if runner.held().weights_loaded() {
            run_pk
        } else {
            load_pk.max(run_pk)
        };
        return if projected <= cap {
            Ok(if live_avail.is_some() {
                projected.saturating_add(unheld)
            } else {
                0
            })
        } else {
            Err(reject(projected, cap))
        };
    }
    let (projected, cap) = (
        base_bytes.saturating_add(need_extra),
        budget.saturating_sub(total),
    );
    if projected <= cap {
        Ok(0)
    } else {
        Err(reject(projected, cap))
    }
}
