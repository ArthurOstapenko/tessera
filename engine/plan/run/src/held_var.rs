//! Variable-size compressed weight buffer helpers for [`Held`].

use crate::Error;
use crate::held::Held;
use std::borrow::Cow;
use std::collections::HashMap;
use tessera_lower::{Plan, Slot};
use tessera_mem::Buffer;

const LEAST: usize = 4;

/// Whether `form` uses variable compressed weight buffers.
pub fn is_var_weight(form: &str) -> bool {
    form == "ec_mxfp8"
}

/// Expected allocated bytes for a variable-size compressed weight slot.
pub(crate) fn est_var_bytes(slot: Slot) -> usize {
    let est = (slot.len as f64 * slot.form.element_bytes()).ceil() as usize;
    est.max(LEAST).next_multiple_of(256)
}

impl Held {
    /// Splits variable-size weights into dedicated per-weight buffers.
    pub fn split_var_weights<'a>(&self, plan: &'a Plan, estimate: bool) -> Cow<'a, Plan> {
        if !plan
            .weights
            .iter()
            .any(|l| l.part.is_none() && is_var_weight(l.slot.form.name()))
        {
            return Cow::Borrowed(plan);
        }
        let mut out = plan.clone();
        let mut by_buf: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, l) in out.weights.iter().enumerate() {
            by_buf.entry(l.slot.buffer).or_default().push(i);
        }
        let mut remap: HashMap<(u32, usize), (u32, usize)> = HashMap::new();
        let mut bufs: Vec<u32> = by_buf.keys().copied().collect();
        bufs.sort_unstable();
        for b in bufs {
            let idxs = &by_buf[&b];
            if !idxs.iter().any(|&i| {
                out.weights[i].part.is_none() && is_var_weight(out.weights[i].slot.form.name())
            }) {
                continue;
            }
            let zone = out.zone(b);
            let has_keep = idxs.iter().any(|&i| {
                !(out.weights[i].part.is_none() && is_var_weight(out.weights[i].slot.form.name()))
            });
            let mut reuse_b = (!has_keep).then_some(b);
            let mut cursor = 0usize;
            let mut seen_keep: HashMap<usize, usize> = HashMap::new();
            let mut seen_var: HashMap<usize, u32> = HashMap::new();
            for &i in idxs {
                let l = &mut out.weights[i];
                let old_off = l.slot.offset;
                if l.part.is_none() && is_var_weight(l.slot.form.name()) {
                    let new_b = if let Some(&nb) = seen_var.get(&old_off) {
                        nb
                    } else {
                        let est = self
                            .var_weights
                            .get(&(l.weight, l.part, l.bytes()))
                            .copied()
                            .unwrap_or_else(|| {
                                if estimate {
                                    est_var_bytes(l.slot)
                                } else {
                                    LEAST
                                }
                            });
                        let nb = if let Some(rb) = reuse_b.take() {
                            out.buffers[rb as usize] = est;
                            rb
                        } else {
                            let nb = out.buffers.len() as u32;
                            if !out.zones.is_empty() {
                                out.zones.push(zone);
                            } else if zone != 0 {
                                out.zones.resize(out.buffers.len(), 0);
                                out.zones.push(zone);
                            }
                            out.buffers.push(est);
                            nb
                        };
                        seen_var.insert(old_off, nb);
                        nb
                    };
                    if new_b != b || old_off != 0 {
                        remap.insert((b, old_off), (new_b, 0));
                        l.slot.buffer = new_b;
                        l.slot.offset = 0;
                    }
                } else {
                    let new_off = *seen_keep.entry(old_off).or_insert_with(|| {
                        let off = cursor;
                        cursor += l.bytes().max(1).next_multiple_of(256);
                        off
                    });
                    if new_off != old_off {
                        remap.insert((b, old_off), (b, new_off));
                        l.slot.offset = new_off;
                    }
                }
            }
            if has_keep {
                out.buffers[b as usize] = cursor;
            }
        }
        for step in &mut out.steps {
            for r in &mut step.reads {
                if let Some(&(nb, noff)) = remap.get(&(r.buffer, r.offset)) {
                    r.buffer = nb;
                    r.offset = noff;
                }
            }
        }
        for o in &mut out.outputs {
            if let Some(&(nb, noff)) = remap.get(&(o.slot.buffer, o.slot.offset)) {
                o.slot.buffer = nb;
                o.slot.offset = noff;
            }
        }
        Cow::Owned(out)
    }

    /// Whether any buffer is currently bound for `weight`.
    pub fn has_weight(&self, weight: u32) -> bool {
        self.weights.keys().any(|&(w, _)| w == weight)
    }

    /// Resolved byte span for `l` inside `plan`.
    fn plan_slot_bytes(
        &self,
        l: &tessera_lower::Loaded,
        sized: &impl Fn(u32, Option<u8>) -> Option<usize>,
    ) -> usize {
        sized(l.weight, l.part)
            .or_else(|| self.paged_slots.get(&(l.weight, l.part)).copied())
            .unwrap_or_else(|| l.bytes())
    }

    /// Total physical buffer bytes live after binding `plan`.
    pub fn plan_bytes(&self, plan: &Plan, sized: impl Fn(u32, Option<u8>) -> Option<usize>) -> u64 {
        let count = plan.buffers.len();
        let mut weights = vec![Vec::new(); count];
        let mut var_only = vec![false; count];
        let mut kept: Vec<Vec<(u32, usize)>> = vec![Vec::new(); count];
        for l in &plan.weights {
            let b = l.slot.buffer as usize;
            let is_var = l.part.is_none() && is_var_weight(l.slot.form.name());
            let bytes = self.plan_slot_bytes(l, &sized);
            if weights[b].is_empty() && is_var {
                var_only[b] = true;
            } else if !is_var {
                var_only[b] = false;
            }
            weights[b].push(((l.weight, l.part), l.slot.start(), bytes));
        }
        for &(index, slot) in &plan.kept {
            kept[slot.buffer as usize].push((index, slot.start()));
        }
        let mut reused_w = std::collections::HashSet::new();
        let mut reused_k = std::collections::HashSet::new();
        let mut replaced_k = std::collections::HashSet::new();
        let mut seen_scratch: HashMap<(u32, bool), usize> = HashMap::new();
        let mut total = 0u64;
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            let zone = plan.zone(b as u32);
            if !weights[b].is_empty() {
                let single_var = var_only[b] && weights[b].len() == 1;
                let uploaded = single_var
                    .then(|| {
                        let e = weights[b][0];
                        self.var_weights.get(&(e.0.0, e.0.1, e.2)).copied()
                    })
                    .flatten();
                let lazy = single_var && uploaded.is_none();
                let need = if lazy {
                    LEAST
                } else {
                    uploaded.unwrap_or(bytes).max(LEAST)
                };
                if let Some(ob) = self.match_weight_buf(zone, need, &weights[b]) {
                    if reused_w.insert(ob) {
                        total = total.saturating_add(self.all[ob].bytes() as u64);
                    }
                } else {
                    total = total.saturating_add(bytes as u64);
                }
            } else if !kept[b].is_empty() {
                let entries = crate::held::kept_spans(&mut kept[b], bytes);
                let need = bytes.max(LEAST);
                let hit = self.kept.get(&entries[0].0).copied().filter(|first| {
                    let buf = &self.all[first.buffer];
                    buf.zone == zone
                        && buf.bytes() >= need
                        && entries.iter().all(|&(index, offset, len)| {
                            self.kept.get(&index)
                                == Some(&crate::held::Place {
                                    buffer: first.buffer,
                                    offset,
                                    bytes: len,
                                })
                        })
                });
                if let Some(first) = hit {
                    if reused_k.insert(first.buffer) {
                        total = total.saturating_add(self.all[first.buffer].bytes() as u64);
                    }
                } else {
                    for &(index, _, _) in &entries {
                        replaced_k.insert(index);
                    }
                    total = total.saturating_add(need as u64);
                }
            } else if plan.table.is_some_and(|s| s.buffer as usize == b) {
                total = total.saturating_add(bytes.max(LEAST) as u64);
            } else if plan.counters.is_some_and(|s| s.buffer as usize == b) {
                let need = bytes.max(LEAST);
                let live = self
                    .counters
                    .filter(|&at| self.all[at].zone == zone && self.all[at].bytes() >= need)
                    .map_or_else(|| need.next_power_of_two(), |at| self.all[at].bytes());
                total = total.saturating_add(live as u64);
            } else {
                let key = (zone, crate::held::is_control(plan, b));
                let slot = seen_scratch.entry(key).or_insert(0);
                let idx = *slot;
                *slot += 1;
                let held = self
                    .scratch
                    .get(&key)
                    .and_then(|s| s.get(idx))
                    .map_or(0, |&at| self.all[at].bytes());
                let live = if held > 0 && held >= bytes {
                    held
                } else {
                    crate::held::scratch_size(bytes)
                };
                total = total.saturating_add(live as u64);
            }
        }
        total = total.saturating_add(self.retained_extras(
            plan,
            &reused_w,
            &reused_k,
            &replaced_k,
            &seen_scratch,
        ));
        total
    }

    /// Held buffers staying live when not bound by `plan`.
    fn retained_extras(
        &self,
        plan: &Plan,
        reused_w: &std::collections::HashSet<usize>,
        reused_k: &std::collections::HashSet<usize>,
        replaced_k: &std::collections::HashSet<u32>,
        seen_scratch: &HashMap<(u32, bool), usize>,
    ) -> u64 {
        let mut total = 0u64;
        let mut extra_w = std::collections::HashSet::new();
        for places in self.weights.values() {
            for pl in places {
                if !reused_w.contains(&pl.buffer) && extra_w.insert(pl.buffer) {
                    total = total.saturating_add(self.all[pl.buffer].bytes() as u64);
                }
            }
        }
        let mut extra_k = std::collections::HashSet::new();
        for (&index, pl) in &self.kept {
            if !replaced_k.contains(&index)
                && !reused_k.contains(&pl.buffer)
                && extra_k.insert(pl.buffer)
            {
                total = total.saturating_add(self.all[pl.buffer].bytes() as u64);
            }
        }
        if plan.table.is_none()
            && let Some(at) = self.table
        {
            total = total.saturating_add(self.all[at].bytes() as u64);
        }
        if plan.counters.is_none()
            && let Some(at) = self.counters
        {
            total = total.saturating_add(self.all[at].bytes() as u64);
        }
        for (key, slots) in &self.scratch {
            let used = seen_scratch.get(key).copied().unwrap_or(0);
            for &at in slots.iter().skip(used) {
                total = total.saturating_add(self.all[at].bytes() as u64);
            }
        }
        total
    }

    /// Bytes once `plans` bind in turn, then most old scratch.
    pub fn bind_bytes(&self, plans: &[&Plan]) -> [u64; 2] {
        let mut slots: HashMap<(u32, bool), Vec<usize>> = HashMap::new();
        for (&key, held) in &self.scratch {
            slots.insert(key, held.iter().map(|&at| self.all[at].bytes()).collect());
        }
        let (mut fixed, mut most) = (0u64, 0);
        for plan in plans {
            let split = self.split_var_weights(plan, false);
            let plan = self.reuse_weights(&split, |_, _| None);
            let (mut grown, mut freed) = (0, 0);
            for (key, idx, bytes) in crate::held::scratch_needs(&plan) {
                let held = self.scratch_held(key, idx).unwrap_or(0);
                if held < bytes {
                    grown += crate::held::scratch_size(bytes) - held;
                }
                let slot = slots.entry(key).or_default();
                if slot.len() <= idx {
                    slot.resize(idx + 1, 0);
                }
                if slot[idx] < bytes {
                    freed += slot[idx];
                    slot[idx] = crate::held::scratch_size(bytes);
                }
            }
            // `plan_bytes` less every scratch slot: weights and kept rows.
            let bytes = self.plan_bytes(&plan, |_, _| None);
            fixed = fixed.max(bytes.saturating_sub(self.scratch_bytes() + grown as u64));
            most = most.max(freed);
        }
        let scratch: usize = slots.values().flatten().sum();
        [fixed + scratch as u64, most as u64]
    }

    /// Total bytes currently held by scratch buffers.
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch
            .values()
            .flatten()
            .map(|&at| self.all[at].bytes() as u64)
            .sum()
    }

    /// Scratch bytes reclaimable for `plan` by dropping oversized scratch.
    pub fn scratch_reclaimable(&self, plan: &Plan) -> u64 {
        if self.scratch.is_empty() {
            return 0;
        }
        let mut special = vec![false; plan.buffers.len()];
        for l in &plan.weights {
            special[l.slot.buffer as usize] = true;
        }
        for &(_, s) in &plan.kept {
            special[s.buffer as usize] = true;
        }
        if let Some(s) = plan.table {
            special[s.buffer as usize] = true;
        }
        if let Some(s) = plan.counters {
            special[s.buffer as usize] = true;
        }
        let mut seen: HashMap<(u32, bool), usize> = HashMap::new();
        let mut saved = 0u64;
        for (b, &bytes) in plan.buffers.iter().enumerate() {
            if special[b] {
                continue;
            }
            let key = (plan.zone(b as u32), crate::held::is_control(plan, b));
            let slot = seen.entry(key).or_insert(0);
            let idx = *slot;
            *slot += 1;
            let held = self
                .scratch
                .get(&key)
                .and_then(|s| s.get(idx))
                .map_or(0, |&at| self.all[at].bytes());
            if held > 0 && held >= bytes {
                saved = saved
                    .saturating_add(held.saturating_sub(crate::held::scratch_size(bytes)) as u64);
            }
        }
        for (key, slots) in &self.scratch {
            let used = seen.get(key).copied().unwrap_or(0);
            for &at in slots.iter().skip(used) {
                saved = saved.saturating_add(self.all[at].bytes() as u64);
            }
        }
        saved
    }

    /// Estimated pending growth of all held unloaded variable-size weights.
    pub fn pending_var_bytes(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        let mut total = 0u64;
        for (&(w, p), places) in &self.weights {
            for pl in places {
                let key = (w, p, pl.bytes);
                if self.var_weights.contains_key(&key) || !seen.insert(pl.buffer) {
                    continue;
                }
                if let Some(&est) = self.var_est.get(&key) {
                    let cur = self.all[pl.buffer].bytes();
                    total = total.saturating_add(est.saturating_sub(cur) as u64);
                }
            }
        }
        total
    }

    /// Peak bytes needed to replace matching variable-size places.
    pub fn var_delta(&self, weight: u32, slot_bytes: usize, need: usize) -> u64 {
        let mut bufs: Vec<usize> = self
            .weights
            .get(&(weight, None))
            .map(|ps| {
                ps.iter()
                    .filter(|p| p.offset == 0 && p.bytes == slot_bytes)
                    .map(|p| p.buffer)
                    .collect()
            })
            .unwrap_or_default();
        bufs.sort_unstable();
        bufs.dedup();
        bufs.into_iter()
            .map(|at| {
                let cur = self.all[at].bytes();
                if cur == need {
                    0
                } else if cur <= LEAST {
                    need.saturating_sub(cur) as u64
                } else {
                    need as u64
                }
            })
            .sum()
    }

    /// Uploads `bytes` in place when `slot`'s buffer matches `need`.
    pub fn upload_var_in_place(
        &mut self,
        weight: u32,
        slot: Slot,
        bytes: &[u8],
    ) -> Result<bool, Error> {
        let need = bytes.len().max(LEAST);
        let at = self.bound[slot.buffer as usize];
        if self.all[at].bytes() != need {
            return Ok(false);
        }
        debug_assert!(
            self.weights
                .iter()
                .all(|(&k, ps)| k == (weight, None) || !ps.iter().any(|p| p.buffer == at)),
            "variable-size weight buffer {at} must not be shared"
        );
        self.all[at].backing_mut().upload(0, bytes)?;
        self.filling.remove(&at);
        let slot_bytes = self
            .weights
            .get(&(weight, None))
            .and_then(|ps| ps.iter().find(|p| p.buffer == at && p.offset == 0))
            .map_or_else(|| slot.bytes(), |p| p.bytes);
        self.kept_spans.insert((at, 0), need);
        self.var_weights.insert((weight, None, slot_bytes), need);
        Ok(true)
    }

    /// Replaces a dedicated variable-size weight buffer with exact `bytes`.
    pub fn replace_var_weight(
        &mut self,
        weight: u32,
        slot: Slot,
        mut buf: Buffer,
        bytes: &[u8],
    ) -> Result<Buffer, Error> {
        buf.backing_mut().upload(0, bytes)?;
        let at = self.bound[slot.buffer as usize];
        debug_assert!(
            self.weights
                .iter()
                .all(|(&k, ps)| k == (weight, None) || !ps.iter().any(|p| p.buffer == at)),
            "variable-size weight buffer {at} must not be shared"
        );
        let slot_bytes = self
            .weights
            .get(&(weight, None))
            .and_then(|ps| ps.iter().find(|p| p.buffer == at && p.offset == 0))
            .map_or_else(|| slot.bytes(), |p| p.bytes);
        let alloc = buf.bytes();
        let old = std::mem::replace(&mut self.all[at], buf);
        self.filling.remove(&at);
        self.kept_spans.insert((at, 0), alloc);
        self.var_weights.insert((weight, None, slot_bytes), alloc);
        self.generation = self.generation.wrapping_add(1);
        Ok(old)
    }

    /// Replaces matching held buffers for variable-size `weight` with `bytes`.
    pub fn replace_var_places(
        &mut self,
        weight: u32,
        slot_bytes: usize,
        bytes: &[u8],
        mut alloc: impl FnMut(u32, usize) -> Result<Buffer, Error>,
    ) -> Result<Vec<Buffer>, Error> {
        let mut bufs: Vec<usize> = self
            .weights
            .get(&(weight, None))
            .map(|ps| {
                ps.iter()
                    .filter(|p| p.offset == 0 && p.bytes == slot_bytes)
                    .map(|p| p.buffer)
                    .collect()
            })
            .unwrap_or_default();
        bufs.sort_unstable();
        bufs.dedup();
        let mut ready = Vec::new();
        let mut inplace = Vec::new();
        let need = bytes.len().max(LEAST);
        for at in bufs {
            debug_assert!(
                self.weights
                    .iter()
                    .all(|(&k, ps)| k == (weight, None) || !ps.iter().any(|p| p.buffer == at)),
                "variable-size weight buffer {at} must not be shared"
            );
            if self.all[at].bytes() == need {
                inplace.push(at);
            } else {
                let zone = self.all[at].zone;
                let mut buf = alloc(zone, need)?;
                buf.backing_mut().upload(0, bytes)?;
                ready.push((at, buf));
            }
        }
        for at in inplace {
            self.all[at].backing_mut().upload(0, bytes)?;
            self.filling.remove(&at);
            self.kept_spans.insert((at, 0), need);
            self.var_weights.insert((weight, None, slot_bytes), need);
        }
        let mut retired = Vec::with_capacity(ready.len());
        for (at, buf) in ready {
            let len = buf.bytes();
            retired.push(std::mem::replace(&mut self.all[at], buf));
            self.filling.remove(&at);
            self.kept_spans.insert((at, 0), len);
            self.var_weights.insert((weight, None, slot_bytes), len);
            self.generation = self.generation.wrapping_add(1);
        }
        Ok(retired)
    }
}
