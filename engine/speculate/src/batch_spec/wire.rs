//! Wire codec and rank loop for batched speculative rounds.

use super::mode::Lone;
use super::tuned::Policy;
use super::{Admitted, BatchCore, BatchMtp, retire_from};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Event, ExactAdopt, Reason, Request};
use tessera_run::Error as RunError;
use tessera_speculate_core::spec_len::LoadDepth;

/// Shared coordinator and follower lifecycle for batched speculative loops.
pub trait RoundHost<'a> {
    fn core(&mut self) -> &mut BatchCore<'a>;
    /// Solo mode thresholds of MTP batches.
    fn lone(&mut self) -> Option<&mut Lone> {
        None
    }
    /// The MTP depth policy of this batch.
    fn load(&mut self) -> Option<&mut LoadDepth> {
        None
    }
    fn counts(&self) -> (usize, usize);
    fn collect_cancelled(&self) -> Vec<u32>;
    fn admit_local(&mut self) -> Vec<Admitted>;
    fn retire_slots(&mut self, slots: &[u32]);
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        None
    }
    fn apply_timing(&mut self, _timing: Option<(u32, f64)>) {}
    fn take_ttt(&mut self) -> Vec<u8> {
        Vec::new()
    }
    fn apply_ttt(&mut self, _bytes: &[u8]) {}
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error>;
}

/// Executes one coordinator round on `host`.
pub fn drive_step<'a>(host: &mut impl RoundHost<'a>) -> Result<bool, Error> {
    host.core().target.settle()?;
    if host.counts() == (0, 0) {
        host.core().load.set((0, 0), 0);
        return Ok(false);
    }
    let (cancelled, admitted, timing, ttt) = (
        host.collect_cancelled(),
        host.admit_local(),
        host.take_timing(),
        host.take_ttt(),
    );
    let (hash, policy) = (host.core().hash, Policy::of(host));
    let target = &mut host.core().target;
    for a in &admitted {
        target.set_slot_visual(a.slot, a.request.visual.clone());
    }
    if target.rank().is_some() {
        let msg = encode_round(hash, &cancelled, &admitted, timing, policy, &ttt);
        let _ = target.told(&msg)?;
    }
    host.apply_timing(timing);
    host.apply_ttt(&ttt);
    host.retire_slots(&cancelled);
    let counts = host.counts();
    host.core().load.set(counts, admitted.len());
    let res = host.run_round(admitted, false);
    let counts = host.counts();
    host.core().load.set(counts, 0);
    res?;
    host.core().target.settle()?;
    Ok(true)
}

/// Runs the follower rank loop on `host`.
pub fn drive_follow<'a>(host: &mut impl RoundHost<'a>) -> Result<(), Error> {
    loop {
        let target = &mut host.core().target;
        let mine = target.take_held().map_or_else(Vec::new, |p| p.to_bytes());
        let Some(told) = target.told(&mine)? else {
            return Ok(());
        };
        let Some((want_hash, cancelled, admitted, timing, policy, ttt)) = decode_round(&told)
        else {
            return Ok(());
        };
        if want_hash != host.core().hash {
            return Err(RunError::OutputsDisagree.into());
        }
        policy.set(host);
        host.apply_timing(timing);
        host.apply_ttt(&ttt);
        host.retire_slots(&cancelled);
        host.run_round(admitted, true)?;
    }
}

/// Wire tag identifying a batched speculative round header.
const BATCH_STEP_TAG: u32 = 2;

pub(crate) fn encode_round(
    hash: u32,
    cancelled: &[u32],
    admitted: &[Admitted],
    timing: Option<(u32, f64)>,
    policy: Policy,
    ttt: &[u8],
) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.u32(BATCH_STEP_TAG)
        .u32(hash)
        .u32s(cancelled)
        .u32(admitted.len() as u32);
    for a in admitted {
        w.u32(a.slot).u32(a.adopt.skip as u32);
        a.request.encode(&mut w);
    }
    match timing {
        Some((rows, ms)) => w.u32(1).u32(rows).f64(ms),
        None => w.u32(0),
    };
    policy.encode(&mut w);
    if !ttt.is_empty() {
        w.bytes(ttt);
    }
    w.0
}

pub(crate) type DecodedRound = (
    u32,
    Vec<u32>,
    Vec<Admitted>,
    Option<(u32, f64)>,
    Policy,
    Vec<u8>,
);

pub(crate) fn decode_round(bytes: &[u8]) -> Option<DecodedRound> {
    let mut r = Reader(bytes);
    if r.u32()? != BATCH_STEP_TAG {
        return None;
    }
    let (hash, cancelled, n) = (r.u32()?, r.u32s()?, r.u32()? as usize);
    let mut admitted = Vec::with_capacity(n);
    for _ in 0..n {
        let (slot, skip, request) = (r.u32()?, r.u32()? as usize, Request::decode(&mut r)?);
        admitted.push(Admitted {
            slot,
            adopt: ExactAdopt::plain(slot, skip),
            request,
            sink: None,
        });
    }
    let timing = match r.u32()? {
        0 => None,
        1 => Some((r.u32()?, r.f64()?)),
        _ => return None,
    };
    let policy = Policy::decode(&mut r)?;
    let ttt = if r.0.is_empty() {
        Vec::new()
    } else {
        r.bytes()?.to_vec()
    };
    r.0.is_empty()
        .then_some((hash, cancelled, admitted, timing, policy, ttt))
}

impl<'a> RoundHost<'a> for BatchMtp<'a> {
    fn core(&mut self) -> &mut BatchCore<'a> {
        &mut self.core
    }
    fn lone(&mut self) -> Option<&mut Lone> {
        Some(&mut self.mode)
    }
    fn counts(&self) -> (usize, usize) {
        let running = self.active.len() + self.prefilling.len();
        let waiting =
            self.core.waiting.len() + self.paused_active.len() + self.paused_prefill.len();
        (running, waiting)
    }
    fn collect_cancelled(&self) -> Vec<u32> {
        self.active
            .iter()
            .filter(|s| s.cancelled)
            .map(|s| s.slot)
            .collect()
    }
    fn admit_local(&mut self) -> Vec<Admitted> {
        if self.active.iter().any(|s| s.cancelled) || self.has_paused() {
            return Vec::new();
        }
        if self.core.target.rank().is_some() || self.dual.is_some() {
            self.core.waiting.retain_mut(|(r, sink)| {
                if r.guide.is_some() || r.min_tokens > 0 {
                    let _ = sink(Event::Done(Reason::Guide));
                    return false;
                }
                true
            });
        }
        self.admit_coalesced()
    }
    fn retire_slots(&mut self, slots: &[u32]) {
        for s in retire_from(&mut self.active, slots, |s| s.slot) {
            self.retire_slot(s.slot, s.history, s.mtp_valid);
        }
    }
    fn load(&mut self) -> Option<&mut LoadDepth> {
        self.load.as_mut()
    }
    fn take_timing(&mut self) -> Option<(u32, f64)> {
        self.take_round_ms()
    }
    fn apply_timing(&mut self, timing: Option<(u32, f64)>) {
        self.fold_round_ms(timing);
    }
    fn take_ttt(&mut self) -> Vec<u8> {
        self.dual
            .as_mut()
            .map_or_else(Vec::new, |p| p.dflash.ttt.take_wire())
    }
    fn apply_ttt(&mut self, bytes: &[u8]) {
        if let Some(p) = &mut self.dual {
            p.dflash.ttt.apply_wire(bytes);
        }
    }
    fn run_round(&mut self, admitted: Vec<Admitted>, follower: bool) -> Result<(), Error> {
        self.exec_round(admitted, follower)
    }
}
