//! Parallel byte-budgeted weight streaming and background paging.

use crate::names::Rule;
use crate::{Failure, Stream, Weights, arch, names, numbered, pins};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::Graph;
use tessera_engine::form::{F32_FORM, Load};
use tessera_engine::progress::{self, Progress, Step, Unit};
use tessera_engine::{Batch, Engine, Reads, Tensor, Weight, WeightShare};

/// Host RAM budget for prefetched weights in parallel streaming.
const PREFETCH_BYTES: usize = 256 << 20;

/// Channel depth between background pager and serve upload loop.
const PAGE_QUEUE: usize = 4;

/// Send-safe weight payload before wrapping floats in a `Tensor`.
pub(crate) type RawWeight = Weight<(Vec<usize>, Vec<f32>)>;

/// Send-safe loaded weight before wrapping in a `Tensor`.
pub struct Loaded(pub(crate) RawWeight);

impl Loaded {
    /// Converts a `Weight` into a send-safe `Loaded` value.
    pub fn from_weight(w: Weight) -> Self {
        Self(match w {
            Weight::Floats(t) => {
                Weight::Floats((t.shape.clone(), t.floats().unwrap_or_default().to_vec()))
            }
            Weight::Packed(form, bytes) => Weight::Packed(form, bytes),
            Weight::Filed(form, file) => Weight::Filed(form, file),
        })
    }

    pub(crate) fn form(&self) -> &'static dyn Load {
        match &self.0 {
            Weight::Floats(_) => F32_FORM,
            Weight::Packed(form, _) | Weight::Filed(form, _) => *form,
        }
    }

    pub(crate) fn host_bytes(&self) -> usize {
        match &self.0 {
            Weight::Floats((_, v)) => v.len() * 4,
            Weight::Packed(_, b) => b.len(),
            Weight::Filed(_, _) => 0,
        }
    }

    pub fn into_weight(self) -> Weight {
        match self.0 {
            Weight::Floats((shape, v)) => Weight::Floats(Tensor::f32(shape, v)),
            Weight::Packed(form, b) => Weight::Packed(form, b),
            Weight::Filed(form, file) => Weight::Filed(form, file),
        }
    }
}

/// Estimated host storage without opening any backing files.
pub(crate) fn claim_host_bytes(
    graph: &Graph,
    by_name: &HashMap<&str, &Slice>,
    claim: &names::Claim,
    at: usize,
    share: Option<WeightShare>,
) -> usize {
    let slice = by_name[claim.name.as_str()];
    let packed = match slice.stored {
        Stored::Form(form) if form.name() != "f32" => Some(form),
        _ => None,
    };
    let bytes = |part: &Slice, cut: Option<(usize, usize)>| {
        let mut elems = 1usize;
        for (axis, &dim) in part.shape.iter().enumerate() {
            let len = match cut {
                Some((a, count)) if axis == a && dim != 0 => count,
                _ => dim,
            };
            elems = elems.saturating_mul(len);
        }
        match packed {
            Some(form) if elems != usize::MAX => form.bytes(elems),
            _ => elems.saturating_mul(4),
        }
    };
    let shape: Option<Vec<_>> = share.and_then(|_| {
        graph.weights[at]
            .ty
            .shape
            .0
            .iter()
            .map(|e| e.value(&graph.dims, &|_| None).map(|n| n as usize))
            .collect()
    });
    let shape = shape.as_deref();
    if !claim.parts.is_empty() {
        let mut parts = claim.parts.as_slice();
        let mut inner = None;
        let outer = shape.and_then(|d| d.first()) == Some(&parts.len());
        let row_cat = (!outer)
            .then(|| crate::parts::row_cat_rows(by_name, parts, shape))
            .flatten();
        if let (Some(pr), Some(s)) = (row_cat, share)
            && s.outer.is_none()
            && s.axis == 0
            && s.first + s.count <= parts.len() * pr
        {
            let spans = crate::parts::row_cat_spans(parts, pr, s.first, s.count);
            let header = packed.map_or(0, |form| form.bytes(0));
            let mut total = 0usize;
            for (i, &(name, _, cnt)) in spans.iter().enumerate() {
                let cut = (cnt != pr).then_some((0, cnt));
                let size = bytes(by_name[name], cut);
                total = total.saturating_add(if i == 0 {
                    size
                } else {
                    size.saturating_sub(header)
                });
            }
            return total;
        }
        if let Some(s) = share
            && row_cat.is_none()
            && let Some((&outer_n, member)) = shape.and_then(|d| d.split_first())
            && outer_n == parts.len()
        {
            let subset =
                |(first, count): (usize, usize)| parts.get(first..first.checked_add(count)?);
            if s.axis == 0 && s.outer.is_none() {
                parts = subset((s.first, s.count)).unwrap_or(parts);
            } else if s.axis > 0
                && packed.is_some()
                && let Some(sub) = subset(s.outer.unwrap_or((0, outer_n)))
                && sub.iter().all(|p| by_name[p.as_str()].shape == member)
            {
                parts = sub;
                inner = Some((s.axis as usize - 1, s.count));
            }
        }
        // Joined NVFP4 matrices share one header.
        let header = packed.map_or(0, |form| form.bytes(0));
        let mut total = 0usize;
        for (i, p) in parts.iter().enumerate() {
            let size = bytes(by_name[p.as_str()], inner);
            total = total.saturating_add(if i == 0 {
                size
            } else {
                size.saturating_sub(header)
            });
        }
        return total;
    }
    let axis0 = share.filter(|s| s.axis == 0 && s.outer.is_none());
    let rows = match claim.rows {
        Some((_, len)) => Some(axis0.map_or(len, |s| s.count)),
        None => match share {
            Some(s)
                if packed.is_some()
                    && s.outer.is_some()
                    && shape.is_none_or(|d| d == slice.shape) =>
            {
                s.outer.map(|(_, count)| count)
            }
            _ if shape.is_none_or(|d| !d.is_empty() && d.first() == slice.shape.first()) => {
                axis0.map(|s| s.count)
            }
            _ => None,
        },
    };
    bytes(slice, rows.map(|count| (0, count)))
}

struct Window {
    next: usize,
    head: usize,
    bytes: u128,
    /// Cache the next estimate across wakeups.
    pending: Option<u128>,
    ready: BTreeMap<usize, (Result<Loaded, Failure>, u128)>,
    stop: bool,
    panicked: bool,
}

impl Window {
    /// Reserve space before the worker allocates its payload.
    fn reserve(
        &mut self,
        window: usize,
        budget: u128,
        estimate: &impl Fn(usize) -> usize,
    ) -> Option<(usize, u128)> {
        let at = self.next;
        let est = *self.pending.get_or_insert_with(|| estimate(at) as u128);
        // An oversized claim must run alone.
        if at - self.head >= window
            || (at > self.head && (self.bytes >= budget || self.bytes + est > budget))
        {
            return None;
        }
        self.bytes += est;
        self.next += 1;
        self.pending = None;
        Some((at, est))
    }

    /// Replace a reservation with the actual resident bytes.
    fn finish(&mut self, at: usize, est: u128, res: Result<Loaded, Failure>) {
        self.bytes -= est;
        if !self.stop {
            let cost = res.as_ref().map_or(0, Loaded::host_bytes) as u128;
            self.bytes += cost;
            self.ready.insert(at, (res, cost));
        }
    }
}

struct PanicGuard<'a>(&'a (Mutex<Window>, Condvar));

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut st = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            st.panicked = true;
            self.0.1.notify_all();
        }
    }
}

/// Runs `load` across `workers` threads, delivering `0..count` in order.
pub(crate) fn each_parallel(
    count: usize,
    workers: usize,
    estimate: impl Fn(usize) -> usize + Sync,
    load: impl Fn(usize) -> Result<Loaded, Failure> + Sync,
    take: impl FnMut(usize, Loaded) -> Result<(), Failure>,
) -> Result<(), Failure> {
    each_parallel_budget(count, workers, PREFETCH_BYTES, estimate, load, take)
}

pub(crate) fn each_parallel_budget(
    count: usize,
    workers: usize,
    budget: usize,
    estimate: impl Fn(usize) -> usize + Sync,
    load: impl Fn(usize) -> Result<Loaded, Failure> + Sync,
    mut take: impl FnMut(usize, Loaded) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let workers = workers.min(count);
    if workers <= 1 {
        for at in 0..count {
            take(at, load(at)?)?;
        }
        return Ok(());
    }
    let budget = budget as u128;
    let window = (workers * 2).max(4);
    let track = progress::read_step();
    let shared = (
        Mutex::new(Window {
            next: 0,
            head: 0,
            bytes: 0,
            pending: None,
            ready: BTreeMap::new(),
            stop: false,
            panicked: false,
        }),
        Condvar::new(),
    );
    std::thread::scope(|scope| {
        let _consumer_guard = PanicGuard(&shared);
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let track = track.clone();
            let shared = &shared;
            let load = &load;
            let estimate = &estimate;
            let spawned = std::thread::Builder::new().spawn_scoped(scope, move || {
                let _worker_guard = PanicGuard(shared);
                let _guard = track.map(progress::track_reads);
                loop {
                    let (at, est) = {
                        let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if st.stop || st.next >= count {
                                return;
                            }
                            if let Some(claim) = st.reserve(window, budget, estimate) {
                                break claim;
                            }
                            st = shared.1.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let res = load(at);
                    let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                    st.finish(at, est, res);
                    shared.1.notify_all();
                }
            });
            if let Ok(h) = spawned {
                handles.push(h);
            }
        }
        if handles.is_empty() {
            for at in 0..count {
                take(at, load(at)?)?;
            }
            return Ok(());
        }
        let mut out = Ok(());
        for at in 0..count {
            let res = {
                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                while !st.ready.contains_key(&at) && !st.panicked {
                    st = shared.1.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                if st.panicked {
                    break;
                }
                let (res, cost) = st.ready.remove(&at).expect("ready item");
                st.bytes -= cost;
                st.head = at + 1;
                shared.1.notify_all();
                res
            };
            let step = res.and_then(|item| take(at, item));
            if let Err(e) = step {
                let mut st = shared.0.lock().unwrap_or_else(|e| e.into_inner());
                st.stop = true;
                shared.1.notify_all();
                out = Err(e);
                break;
            }
        }
        let mut panic = None;
        for h in handles {
            if let Err(p) = h.join()
                && panic.is_none()
            {
                panic = Some(p);
            }
        }
        if let Some(p) = panic {
            std::panic::resume_unwind(p);
        }
        out
    })
}

/// Background weight reader for lazy mmap serving.
pub struct Pager<'a> {
    rx: Option<mpsc::Receiver<Result<(u32, Loaded), Failure>>>,
    handle: Option<std::thread::ScopedJoinHandle<'a, ()>>,
    weights_step: Arc<Step>,
    read_step: Arc<Step>,
    done: bool,
}

impl Weights {
    /// Streams every weight into `engine` using its rank shares.
    pub fn load_engine(
        &self,
        engine: &mut Engine,
        progress: &Progress,
        count: u32,
    ) -> Result<(), Failure> {
        let shares: Vec<_> = (0..count).map(|at| engine.share(at)).collect();
        self.each_counted(
            progress,
            count,
            |at| shares[at as usize],
            |at, w| engine.load_weight(at, w),
        )?;
        engine.mark_weights_loaded();
        Ok(())
    }
}

impl<'a> Pager<'a> {
    /// Whether lazy background mmap paging applies to this load.
    pub fn eligible(reads: Reads, weights: &Weights, tune: bool) -> bool {
        reads == Reads::Mmap
            && weights.stream_ref().is_some()
            && !tune
            && !tessera_engine::sizer::counting()
            && !tessera_engine::check::active()
    }

    /// Spawns a background pager for `engine` when `enabled`.
    pub fn spawn_for<'env: 'a>(
        scope: &'a std::thread::Scope<'a, 'env>,
        enabled: bool,
        weights: &'env Weights,
        engine: &Engine,
        progress: &Progress,
        count: u32,
    ) -> Option<Self> {
        if !enabled {
            return None;
        }
        let shares: Vec<_> = (0..count).map(|at| engine.share(at)).collect();
        Self::spawn(scope, weights, shares, progress, count)
    }

    /// Advances lazy weight paging before stepping `batch`.
    pub fn advance(
        pager: &mut Option<Self>,
        batch: &mut Batch<'_>,
        ranked: bool,
    ) -> Result<bool, Failure> {
        let Some(p) = pager.as_mut() else {
            return Ok(false);
        };
        if batch.busy() {
            p.drain_all(|at, w| batch.load_weight(at, w))?;
        } else if p.step_idle(Duration::from_millis(5), |at, w| batch.load_weight(at, w))? {
            return Ok(true);
        }
        *pager = None;
        if ranked {
            batch.ready()?;
        }
        Ok(false)
    }

    /// Spawns a background reader streaming `weights` into a bounded queue.
    pub fn spawn<'env: 'a>(
        scope: &'a std::thread::Scope<'a, 'env>,
        weights: &'env Weights,
        shares: Vec<Option<WeightShare>>,
        progress: &Progress,
        count: u32,
    ) -> Option<Self> {
        let stream = weights.stream_ref()?;
        let weights_step = Arc::new(progress.step("weights", Unit::Items, Some(count.into())));
        let read_step = Arc::new(weights_step.progress().step("read", Unit::Bytes, None));
        let (tx, rx) = mpsc::sync_channel::<Result<(u32, Loaded), Failure>>(PAGE_QUEUE);
        let track = read_step.clone();
        let handle = scope.spawn(move || {
            let _guard = progress::track_reads(track);
            let res = stream.stream(
                &|at| shares.get(at as usize).copied().flatten(),
                &mut |at, w| {
                    tx.send(Ok((at, Loaded::from_weight(w))))
                        .map_err(|_| Failure::from("pager stopped"))
                },
            );
            if let Err(e) = res {
                let _ = tx.send(Err(e));
            }
        });
        Some(Self {
            rx: Some(rx),
            handle: Some(handle),
            weights_step,
            read_step,
            done: false,
        })
    }

    /// True once every weight has been delivered.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Uploads one available weight, waiting briefly while idle.
    pub fn step_idle<E: Into<Failure>>(
        &mut self,
        timeout: Duration,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<bool, Failure> {
        if self.done {
            return Ok(false);
        }
        let Some(rx) = &self.rx else {
            self.complete();
            return Ok(false);
        };
        match rx.recv_timeout(timeout) {
            Ok(Ok((at, item))) => {
                take(at, &item.into_weight()).map_err(Into::into)?;
                self.weights_step.add(1);
                Ok(true)
            }
            Ok(Err(e)) => {
                self.cancel();
                Err(e)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(true),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                self.complete();
                Ok(false)
            }
        }
    }

    /// Drains all remaining weights into `take` and finishes progress.
    pub fn drain_all<E: Into<Failure>>(
        &mut self,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Failure> {
        if self.done {
            return Ok(());
        }
        let Some(rx) = self.rx.take() else {
            self.complete();
            return Ok(());
        };
        while let Ok(item) = rx.recv() {
            let (at, loaded) = match item {
                Ok(pair) => pair,
                Err(e) => {
                    drop(rx);
                    self.join();
                    return Err(e);
                }
            };
            if let Err(e) = take(at, &loaded.into_weight()) {
                drop(rx);
                self.join();
                return Err(e.into());
            }
            self.weights_step.add(1);
        }
        self.complete();
        Ok(())
    }

    fn complete(&mut self) {
        self.rx.take();
        self.join();
        tessera_checkpoint::trim_read_buffers();
        tessera_engine::trim_heap();
        self.read_step.done();
        self.weights_step.done();
        self.done = true;
    }

    fn cancel(&mut self) {
        if self.done {
            return;
        }
        self.rx.take();
        self.join();
        tessera_checkpoint::trim_read_buffers();
        tessera_engine::trim_heap();
        self.done = true;
    }

    fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Pager<'_> {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Weights streamed one tensor at a time from an `Offer`.
struct Staged {
    graph: Graph,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Stream for Staged {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        numbered(
            &self.graph,
            self.offer.as_ref(),
            &[&self.rules],
            shares,
            take,
        )
    }

    fn offer(&self) -> Option<&dyn Offer> {
        Some(self.offer.as_ref())
    }
    fn decoded_float(&self) -> Vec<bool> {
        names::decoded_float(&self.graph, self.offer.as_ref(), &[&self.rules])
    }
}

/// Streams `graph`'s weights from `offer` with `rules`.
pub fn streamed(
    graph: Graph,
    offer: Box<dyn Offer>,
    layers: u64,
    rules: Vec<Rule>,
) -> Result<arch::Built, Failure> {
    let pins = pins(&graph, offer.as_ref(), layers, &[&rules])?;
    let stream = Staged {
        graph: graph.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(stream)), pins))
}
