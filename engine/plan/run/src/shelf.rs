//! Expert slots filled from weight files on shared-memory devices.

use crate::Error;
use crate::run::Base;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_lower::{Filed, Loaded, Plan, Slot, Step};
use tessera_mem::{Backing, Reads};
use tessera_steps::paging::{HEAD, Layout, TABLE};

/// Buffers that hold the slots. A shrink frees whole buffers.
const BUFFERS: usize = 256;
const PAGED_FLAG: u32 = 0x8000_0000;
const NONE: u32 = u32::MAX;

/// Slots in order of last use.
struct Recent {
    links: Vec<[u32; 2]>,
    /// The oldest and the newest slot.
    ends: [u32; 2],
}

impl Recent {
    fn new(slots: usize) -> Self {
        let last = slots as u32 - 1;
        let link = |i: u32| [i.wrapping_sub(1), if i == last { NONE } else { i + 1 }];
        Self {
            links: (0..=last).map(link).collect(),
            ends: [0, last],
        }
    }

    fn oldest(&self) -> usize {
        self.ends[0] as usize
    }

    /// Makes `slot` the newest.
    fn touch(&mut self, slot: usize) {
        let at = slot as u32;
        if self.ends[1] == at {
            return;
        }
        let [prev, next] = self.links[slot];
        match prev {
            NONE => self.ends[0] = next,
            p => self.links[p as usize][1] = next,
        }
        self.links[next as usize][0] = prev;
        self.links[slot] = [self.ends[1], NONE];
        self.links[self.ends[1] as usize][1] = at;
        self.ends[1] = at;
    }
}

/// One weight's experts: its file, table address and slots.
struct Book {
    weight: u32,
    file: Option<Arc<dyn Filed>>,
    desc_ptr: u64,
    slot_of: Vec<u32>,
}

/// A step that picks experts, and the weights read next.
#[derive(Clone)]
pub struct Gate {
    pub step: usize,
    pub ids: Slot,
    weights: Vec<usize>,
}

/// One expert's file bytes and slot.
struct Fetch {
    weight: usize,
    expert: usize,
    slot: usize,
}

/// Expert slots in shared memory, filled from files before use.
pub struct Shelf<D: Device> {
    layout: Layout,
    stride: usize,
    chunks: Vec<DeviceBuffer<D>>,
    per_chunk: usize,
    books: Vec<Book>,
    owner: Vec<Option<(usize, usize)>>,
    recent: Recent,
    gates: HashMap<u64, Vec<Gate>>,
    reads: Reads,
    readers: usize,
}

/// Opens `shelf` if needed, returning the rewritten plan.
pub fn prepare<'a, D: Device>(
    shelf: &mut Option<Shelf<D>>,
    ctx: &D,
    plan: Cow<'a, Plan>,
    base: &Base,
    reserve: u64,
) -> Result<Cow<'a, Plan>, Error> {
    if shelf.is_none()
        && D::BACKEND == Backend::Metal
        && !base.held.weights_loaded()
        && base.streams
        && let Some(limit) = base.avail_budget()
    {
        *shelf = Shelf::open(ctx, &plan, limit.saturating_sub(reserve), base.reads)?;
    }
    match shelf {
        Some(s) => Ok(Cow::Owned(s.rewrite(&plan)?)),
        None => Ok(plan),
    }
}

fn planned(plan: &Plan) -> u64 {
    plan.buffers.iter().map(|&b| b as u64).sum()
}

impl<D: Device> Shelf<D> {
    /// Opens slots when `plan` passes the limit.
    pub fn open(ctx: &D, plan: &Plan, limit: u64, reads: Reads) -> Result<Option<Self>, Error> {
        if planned(plan) <= limit {
            return Ok(None);
        }
        let Some(layout) = Layout::build(plan) else {
            return Ok(None);
        };
        // A file holds whole experts, not one rank's share.
        let split = |l: &Loaded| l.share.is_some() && layout.by_weight.contains_key(&l.weight);
        if plan.weights.iter().any(split) {
            return Ok(None);
        }
        let Some(stride) = layout.specs.iter().map(|s| s.stride).max() else {
            return Ok(None);
        };
        let experts: usize = layout.specs.iter().map(|s| s.experts).sum();
        let fixed = planned(&layout.rewrite(plan));
        let slots = (limit.saturating_sub(fixed) as usize / stride).min(experts);
        let per_chunk = slots.div_ceil(BUFFERS).max(1);
        let count = slots / per_chunk;
        if count == 0 {
            return Err(Error::Streaming {
                planned: planned(plan),
                budget: limit,
            });
        }
        let mut chunks = Vec::with_capacity(count);
        for _ in 0..count {
            // Pinned buffers stay resident for reads by address.
            chunks.push(DeviceBuffer::pinned(ctx, per_chunk * stride)?);
        }
        let slots = count * per_chunk;
        let books = (layout.specs.iter())
            .map(|s| Book {
                weight: 0,
                file: None,
                desc_ptr: 0,
                slot_of: vec![NONE; s.experts],
            })
            .collect();
        eprintln!(
            "tessera: {slots} of {experts} expert parts fit in memory. The rest load from files"
        );
        Ok(Some(Self {
            layout,
            stride,
            chunks,
            per_chunk,
            books,
            owner: vec![None; slots],
            recent: Recent::new(slots),
            gates: HashMap::new(),
            reads,
            readers: std::thread::available_parallelism().map_or(1, usize::from),
        }))
    }

    pub fn bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.size() as u64).sum()
    }

    /// Bytes of the table that stands in for a weight.
    pub fn slot_bytes(&self, weight: u32, part: Option<u8>) -> Option<usize> {
        let idx = *self.layout.by_weight.get(&weight)?;
        part.is_none().then(|| self.layout.specs[idx].desc_size)
    }

    /// Moves expert weights of `plan` to tables and finds gates.
    pub fn rewrite(&mut self, plan: &Plan) -> Result<Plan, Error> {
        let out = self.layout.rewrite(plan);
        let gates = find_gates(&out, &self.layout)?;
        self.gates.insert(plan.id, gates);
        Ok(out)
    }

    pub fn rewrite_layout(&self, plan: &Plan) -> Plan {
        self.layout.rewrite(plan)
    }

    pub fn gates(&self, plan: u64, steps: &Range<usize>) -> Vec<Gate> {
        let all = self.gates.get(&plan).into_iter().flatten();
        all.filter(|g| steps.contains(&g.step)).cloned().collect()
    }

    /// Frees slot buffers until `need` fits beside them.
    pub fn fit(&mut self, need: u64, budget: u64) -> Result<bool, Error> {
        let over = (need + self.bytes()).saturating_sub(budget);
        if over == 0 {
            return Ok(false);
        }
        let drop = (over as usize).div_ceil(self.per_chunk * self.stride);
        if drop >= self.chunks.len() {
            return Err(Error::Streaming {
                planned: need + self.bytes(),
                budget,
            });
        }
        self.chunks.truncate(self.chunks.len() - drop);
        let slots = self.chunks.len() * self.per_chunk;
        for (weight, expert) in self.owner.drain(slots..).flatten() {
            self.books[weight].slot_of[expert] = NONE;
        }
        self.recent = Recent::new(slots);
        Ok(true)
    }

    fn slot_ptr(&self, slot: usize) -> u64 {
        let chunk = &self.chunks[slot / self.per_chunk];
        chunk.device_ptr() + (slot % self.per_chunk * self.stride) as u64
    }

    /// Takes a weight's file, writes its table and fills slots.
    pub fn adopt(
        &mut self,
        ctx: &D,
        weight: u32,
        desc_ptr: u64,
        file: &Arc<dyn Filed>,
    ) -> Result<bool, Error> {
        let Some(&idx) = self.layout.by_weight.get(&weight) else {
            return Ok(false);
        };
        let spec = &self.layout.specs[idx];
        let (experts, stride) = (spec.experts, spec.stride);
        if file.bytes() != HEAD + experts * stride {
            return Err(Error::WeightSize {
                weight,
                form: "paged expert file",
            });
        }
        let mut desc = vec![0u8; spec.desc_size];
        (file.read_at(0, &mut desc[..HEAD], self.reads))
            .map_err(|e| Error::WeightRead(weight, e))?;
        let side = u32::from_le_bytes([desc[8], desc[9], desc[10], desc[11]]) | PAGED_FLAG;
        desc[8..12].copy_from_slice(&side.to_le_bytes());
        ctx.upload(desc_ptr, &desc)?;
        let book = &mut self.books[idx];
        (book.weight, book.desc_ptr) = (weight, desc_ptr);
        book.file = Some(file.clone());
        for slot in std::mem::replace(&mut book.slot_of, vec![NONE; experts]) {
            if slot != NONE {
                self.owner[slot as usize] = None;
            }
        }
        // Each weight starts with an equal share of the slots.
        let books = self.books.len();
        let first = self.owner.len() * idx / books;
        let share = self.owner.len() * (idx + 1) / books - first;
        let mut jobs = Vec::new();
        for expert in 0..share.min(experts) {
            let slot = first + expert;
            self.assign(idx, expert, slot);
            jobs.push(Fetch {
                weight: idx,
                expert,
                slot,
            });
        }
        self.fetch(ctx, jobs)?;
        Ok(true)
    }

    fn assign(&mut self, weight: usize, expert: usize, slot: usize) {
        if let Some((w, e)) = self.owner[slot].replace((weight, expert)) {
            self.books[w].slot_of[e] = NONE;
        }
        self.books[weight].slot_of[expert] = slot as u32;
    }

    /// Loads the experts that `gate` picked. The device is idle.
    pub fn fill(&mut self, ctx: &D, gate: &Gate, mut ids: Vec<u32>) -> Result<(), Error> {
        ids.sort_unstable();
        ids.dedup();
        // Routers mark rows with invalid scores by the expert count.
        let books = gate.weights.iter().map(|&w| self.books[w].slot_of.len());
        let experts = books.min().unwrap_or(0);
        ids.retain(|&id| (id as usize) < experts);
        let need = ids.len() * gate.weights.len();
        if need > self.owner.len() {
            return Err(Error::Streaming {
                planned: (need * self.stride) as u64,
                budget: self.bytes(),
            });
        }
        let mut missing = Vec::new();
        for &weight in &gate.weights {
            for &id in &ids {
                let expert = id as usize;
                let slots = &self.books[weight].slot_of;
                assert!(expert < slots.len(), "picked expert past its weight");
                match slots[expert] {
                    NONE => missing.push((weight, expert)),
                    slot => self.recent.touch(slot as usize),
                }
            }
        }
        let mut jobs = Vec::with_capacity(missing.len());
        for (weight, expert) in missing {
            let slot = self.recent.oldest();
            self.assign(weight, expert, slot);
            self.recent.touch(slot);
            jobs.push(Fetch {
                weight,
                expert,
                slot,
            });
        }
        self.fetch(ctx, jobs)
    }

    /// Reads each job's bytes to its slot, then sets tables.
    fn fetch(&mut self, ctx: &D, mut jobs: Vec<Fetch>) -> Result<(), Error> {
        if jobs.is_empty() {
            return Ok(());
        }
        let done = self.read_jobs(&mut jobs);
        if done.is_err() {
            for job in &jobs {
                self.owner[job.slot] = None;
                self.books[job.weight].slot_of[job.expert] = NONE;
            }
            return done;
        }
        for job in &jobs {
            let desc = self.books[job.weight].desc_ptr;
            let delta = self.slot_ptr(job.slot).wrapping_sub(desc);
            let at = desc + (TABLE + job.expert * 8) as u64;
            ctx.upload(at, &delta.to_le_bytes())?;
        }
        Ok(())
    }

    fn read_jobs(&mut self, jobs: &mut [Fetch]) -> Result<(), Error> {
        jobs.sort_unstable_by_key(|j| j.slot);
        let (stride, per_chunk, reads) = (self.stride, self.per_chunk, self.reads);
        let mut work = Vec::with_capacity(jobs.len());
        let mut left = &*jobs;
        for (c, chunk) in self.chunks.iter_mut().enumerate() {
            let count = left.partition_point(|j| j.slot / per_chunk == c);
            let (here, rest) = left.split_at(count);
            left = rest;
            if here.is_empty() {
                continue;
            }
            let mut slots = chunk
                .mapped_mut()
                .expect("slot buffer is host-mapped")
                .chunks_exact_mut(stride);
            let mut next = 0;
            for job in here {
                let at = job.slot % per_chunk;
                let into = slots.nth(at - next).expect("slot in its buffer");
                next = at + 1;
                let bytes = self.layout.specs[job.weight].stride;
                let file = self.books[job.weight].file.as_ref();
                let file = file.expect("a loaded expert weight");
                let weight = self.books[job.weight].weight;
                work.push((weight, file, HEAD + job.expert * bytes, &mut into[..bytes]));
            }
        }
        let readers = self.readers.min(work.len());
        let queue = std::sync::Mutex::new(work.into_iter());
        let read = || -> Result<(), Error> {
            loop {
                let job = queue.lock().expect("read queue").next();
                let Some((weight, file, at, into)) = job else {
                    return Ok(());
                };
                (file.read_at(at, into, reads)).map_err(|e| Error::WeightRead(weight, e))?;
            }
        };
        std::thread::scope(|s| {
            let helpers: Vec<_> = (1..readers).map(|_| s.spawn(read)).collect();
            let mine = read();
            let join = |h: std::thread::ScopedJoinHandle<'_, _>| h.join().expect("a file reader");
            helpers
                .into_iter()
                .map(join)
                .fold(mine, |all, r| all.and(r))
        })
    }
}

/// The last step before `at` that writes `slot`.
fn maker(plan: &Plan, at: usize, slot: &Slot) -> Option<usize> {
    let writes = |s: &Step| s.write == *slot || s.also.contains(slot);
    plan.steps[..at].iter().rposition(writes)
}

/// The picks that step `at` reads, and their maker.
fn picks_of(plan: &Plan, at: usize) -> Option<(usize, Slot)> {
    let ids = plan.steps[at]
        .reads
        .iter()
        .find(|s| s.form.name() == "u32")?;
    Some((maker(plan, at, ids)?, *ids))
}

/// Finds the step that picks experts for each paged read.
fn find_gates(plan: &Plan, layout: &Layout) -> Result<Vec<Gate>, Error> {
    let mut tables = HashMap::new();
    for l in &plan.weights {
        if let Some(&idx) = layout.by_weight.get(&l.weight) {
            tables.insert((l.slot.buffer, l.slot.offset), idx);
        }
    }
    let mut gates: Vec<Gate> = Vec::new();
    let mut current = 0;
    for (at, step) in plan.steps.iter().enumerate() {
        let paged = |s: &Slot| tables.get(&(s.buffer, s.offset)).copied();
        let weights: Vec<usize> = step.reads.iter().filter_map(paged).collect();
        if weights.is_empty() {
            continue;
        }
        let direct = picks_of(plan, at);
        // Grouped kernels read the picks through a grouping step.
        let grouped = || {
            let made = step.reads.iter().filter_map(|r| maker(plan, at, r));
            made.filter_map(|i| picks_of(plan, i)).next()
        };
        let source = direct.or_else(grouped);
        let (from, ids) = source.ok_or(Error::Inconsistent)?;
        // A later gate can replace an earlier gate's experts.
        if from < current {
            return Err(Error::Inconsistent);
        }
        current = from;
        match gates.iter_mut().find(|g| g.step == from) {
            Some(gate) => {
                for w in weights {
                    if !gate.weights.contains(&w) {
                        gate.weights.push(w);
                    }
                }
            }
            None => gates.push(Gate {
                step: from,
                ids,
                weights,
            }),
        }
    }
    Ok(gates)
}
