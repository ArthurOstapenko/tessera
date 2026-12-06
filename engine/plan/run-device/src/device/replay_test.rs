use super::l2::l2_persist_bytes_for;
use super::{Runner, replay_chunks_for};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tessera_engine_settings::Settings;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Caches, Device};
use tessera_gpukit::launch::{KernelArgs, Launch as GpuLaunch};
use tessera_gpukit::{Error as GpuError, Platform};
use tessera_lower::{
    Arg, ByBackend, KeptInfo, Kernel, KernelRef, Knobs, Launch, Loaded, Plan, Shape, Slot, Source,
    Step, knobs,
};
use tessera_run::{Backed, Error as RunError, HostPool, Run};

#[test]
fn replay_knobs_isolated() {
    let all = knobs();
    let first = all
        .iter()
        .find(|k| k.kernel == "metal_replay" && k.name == "first_chunk")
        .expect("metal_replay:first_chunk registered");
    assert_eq!((first.least, first.most), (8, 256));
    let next = all
        .iter()
        .find(|k| k.kernel == "metal_replay" && k.name == "next_chunk")
        .expect("metal_replay:next_chunk registered");
    assert_eq!((next.least, next.most), (32, 2048));

    let mut runner_a = Knobs::default();
    runner_a.parse("metal_replay:first_chunk=8").unwrap();
    runner_a.parse("metal_replay:next_chunk=32").unwrap();

    let mut runner_b = Knobs::default();
    runner_b.parse("metal_replay:first_chunk=128").unwrap();
    runner_b.parse("metal_replay:next_chunk=1024").unwrap();

    let cpu_runner = Knobs::default();

    assert_eq!(replay_chunks_for(&runner_a, "apple9", 1), (8, 32));
    assert_eq!(replay_chunks_for(&cpu_runner, "cpu", 1), (64, 512));
    assert_eq!(replay_chunks_for(&runner_b, "apple9", 1), (128, 1024));
    // First runner stays intact after CPU and second runner open.
    assert_eq!(replay_chunks_for(&runner_a, "apple9", 1), (8, 32));
}

#[test]
fn replay_knobs_scoped() {
    let mut k = Knobs::default();
    k.parse("metal_replay:first_chunk=8,rows=1..2048").unwrap();
    k.parse("metal_replay:first_chunk=128,rows=2049..8192")
        .unwrap();
    k.parse("metal_replay:next_chunk=1024,chip=apple9").unwrap();

    assert_eq!(replay_chunks_for(&k, "apple9", 1), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 2048), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 4096), (128, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 16384), (64, 1024));
    assert_eq!(replay_chunks_for(&k, "apple8", 1), (8, 512));
}

#[derive(Default)]
struct LaneState {
    lane: AtomicU8,
    launches: AtomicUsize,
    fail_on: AtomicUsize,
    fail_finish: AtomicBool,
    finishes: AtomicUsize,
    unified: AtomicBool,
    queued: AtomicU64,
    finished: AtomicU64,
    log: Mutex<Vec<(&'static str, u8)>>,
    pins: Mutex<HashMap<u64, usize>>,
    pin_calls: AtomicUsize,
    unpin_calls: AtomicUsize,
    peak_pins: AtomicUsize,
    in_flight: Mutex<Vec<(u64, usize)>>,
    observed: Mutex<Vec<Vec<u8>>>,
    l2_persist: Mutex<Vec<(u64, usize, usize)>>,
}

#[derive(Clone, Default)]
struct LaneMock(Arc<LaneState>);

impl LaneMock {
    fn reset(&self, fail_on: usize, fail_finish: bool) {
        self.0.lane.store(0, Ordering::SeqCst);
        self.0.launches.store(0, Ordering::SeqCst);
        self.0.fail_on.store(fail_on, Ordering::SeqCst);
        self.0.fail_finish.store(fail_finish, Ordering::SeqCst);
        self.0.finishes.store(0, Ordering::SeqCst);
        self.0.log.lock().unwrap().clear();
        self.0.in_flight.lock().unwrap().clear();
        self.0.observed.lock().unwrap().clear();
        self.0.l2_persist.lock().unwrap().clear();
    }
}

impl Device for LaneMock {
    type Kernel = ();
    type Graph = ();
    const BACKEND: Backend = Backend::Cuda;

    fn open() -> Result<Self, GpuError> {
        Ok(Self::default())
    }
    fn error(_: String) -> GpuError {
        GpuError::Gpu("mock")
    }
    fn caches() -> &'static Caches<Self> {
        static C: OnceLock<Caches<LaneMock>> = OnceLock::new();
        C.get_or_init(Caches::new)
    }
    fn name(&self) -> String {
        "lane-mock".into()
    }
    fn platform(&self) -> Platform {
        Platform::default()
    }
    fn unified(&self) -> bool {
        self.0.unified.load(Ordering::SeqCst)
    }
    fn alloc(&self, _: usize) -> Result<u64, GpuError> {
        Ok(4096)
    }
    fn free(&self, _: u64) {}
    fn pin(&self, size: usize) -> Result<(u64, u64), GpuError> {
        let len = size.max(1);
        let ptr = unsafe { alloc_zeroed(Layout::from_size_align(len, 16).unwrap()) } as u64;
        if ptr == 0 {
            return Err(GpuError::Gpu("pin alloc failed"));
        }
        let mut pins = self.0.pins.lock().unwrap();
        pins.insert(ptr, len);
        self.0.pin_calls.fetch_add(1, Ordering::SeqCst);
        self.0.peak_pins.fetch_max(pins.len(), Ordering::SeqCst);
        Ok((ptr, ptr))
    }
    fn unpin(&self, host: u64) {
        if let Some(len) = self.0.pins.lock().unwrap().remove(&host) {
            self.0.unpin_calls.fetch_add(1, Ordering::SeqCst);
            unsafe { dealloc(host as *mut u8, Layout::from_size_align(len, 16).unwrap()) };
        }
    }
    fn upload(&self, _: u64, _: &[u8]) -> Result<(), GpuError> {
        Ok(())
    }
    fn download(&self, _: u64, _: &mut [u8]) -> Result<(), GpuError> {
        Ok(())
    }
    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), GpuError> {
        if size > 0 && dst != src {
            self.0.in_flight.lock().unwrap().push((dst, size));
        }
        Ok(())
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), GpuError> {
        if self
            .0
            .pins
            .lock()
            .unwrap()
            .get(&ptr)
            .is_some_and(|&c| size <= c)
        {
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, size) };
        }
        Ok(())
    }
    fn compile(&self, _: &str, _: &str) -> Result<(), GpuError> {
        Ok(())
    }
    fn note_queued(&self) -> u64 {
        self.0
            .queued
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                Some(v.saturating_add(1))
            })
            .map_or(u64::MAX, |v| v.saturating_add(1))
    }
    fn finished_ticket(&self) -> u64 {
        self.0.finished.load(Ordering::Acquire)
    }
    fn finish(&self) -> Result<Option<f64>, GpuError> {
        let target = self.0.queued.load(Ordering::Acquire).min(u64::MAX - 1);
        self.0.finishes.fetch_add(1, Ordering::SeqCst);
        self.0
            .log
            .lock()
            .unwrap()
            .push(("finish", self.active_lane()));
        if self.0.fail_finish.load(Ordering::SeqCst) {
            return Err(GpuError::Gpu("finish failed"));
        }
        let jobs = std::mem::take(&mut *self.0.in_flight.lock().unwrap());
        let pins = self.0.pins.lock().unwrap();
        let mut obs = self.0.observed.lock().unwrap();
        for (ptr, len) in jobs {
            assert!(pins.get(&ptr).is_some_and(|&c| len <= c), "dead {ptr:#x}");
            obs.push(unsafe { std::slice::from_raw_parts(ptr as *const u8, len) }.to_vec());
        }
        self.0.finished.fetch_max(target, Ordering::Release);
        Ok(None)
    }
    fn has_lanes(&self) -> bool {
        true
    }
    fn set_lane(&self, lane: u8) {
        self.0.lane.store(lane, Ordering::SeqCst);
        self.0.log.lock().unwrap().push(("lane", lane));
    }
    fn active_lane(&self) -> u8 {
        self.0.lane.load(Ordering::SeqCst)
    }
    fn with_l2_persist<T, E: From<GpuError>>(
        &self,
        l2: (u64, usize, usize),
        f: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.0.l2_persist.lock().unwrap().push(l2);
        f()
    }
}

impl GpuLaunch for LaneMock {
    type Kernel = ();
    fn launch(
        &self,
        _: &(),
        _: (u32, u32, u32),
        _: (u32, u32, u32),
        _: u32,
        args: &mut KernelArgs,
    ) -> Result<(), GpuError> {
        let n = self.0.launches.fetch_add(1, Ordering::SeqCst) + 1;
        self.0
            .log
            .lock()
            .unwrap()
            .push(("launch", self.active_lane()));
        if n == self.0.fail_on.load(Ordering::SeqCst) {
            return Err(GpuError::Gpu("injected launch failure"));
        }
        let pins = self.0.pins.lock().unwrap();
        let mut inflight = self.0.in_flight.lock().unwrap();
        for arg in args.bound() {
            if let tessera_gpukit::launch::Bound::Pointer(p) = arg
                && pins.get(&p).is_some_and(|&c| c >= 4)
            {
                inflight.push((p, 4));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OneLaunch(&'static str);

impl Kernel for OneLaunch {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            entry: self.0,
            text: ByBackend::only(Backend::Cuda, "mock"),
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let args = step
            .reads
            .iter()
            .chain(step.table.iter())
            .chain(std::iter::once(&step.write))
            .map(|&s| Arg::at(s, 0))
            .collect();
        vec![Launch {
            args,
            shape: Shape::Line(1),
        }]
    }
}

fn mk_step(lane: u8, reads: Vec<Slot>, write: Slot, table: Option<Slot>) -> Step {
    Step {
        kernel: KernelRef::new(OneLaunch("step")),
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane,
        table,
        index_table: None,
    }
}

fn lane_plan() -> Plan {
    Plan {
        id: Plan::fresh(),
        buffers: vec![64; 3],
        zones: vec![0; 3],
        steps: (0u8..3)
            .map(|l| mk_step(l, Vec::new(), Slot::floats(u32::from(l), 4), None))
            .collect(),
        ..Plan::default()
    }
}

static MOCK_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn multilane_failure_drains() {
    let _guard = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let p = lane_plan();
    let mut r = Runner::<LaneMock>::new(p.clone(), &Settings::default()).unwrap();
    // Late failure on lane 2 drains, then recovers.
    r.ctx.reset(3, false);
    assert!(r.queue(0..3).is_err() && r.ctx.active_lane() == 0);
    assert_eq!(r.ctx.0.finishes.load(Ordering::SeqCst), 1);
    let log = r.ctx.0.log.lock().unwrap().clone();
    assert!(log.last() == Some(&("finish", 0)) && log.contains(&("launch", 1)));
    assert!(r.check_ready().is_ok());

    r.ctx.reset(0, false);
    r.queue(0..3).unwrap();
    assert_eq!(r.ctx.0.launches.load(Ordering::SeqCst), 3);

    // Failed drain after late failure poisons runner and blocks uploads.
    r.ctx.reset(3, true);
    assert!(r.submit(0..3).is_err() && r.ctx.0.finishes.load(Ordering::SeqCst) == 1);
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));
    assert!(
        r.held_mut()
            .upload_at(p.steps[0].write, 0, &[1; 4])
            .is_err()
    );

    // Same-plan replan cannot clear poison while finish still fails.
    assert!(r.replan(&p).is_err());
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));

    // Once full-context finish succeeds, same-plan replan clears poison.
    r.ctx.reset(0, false);
    r.replan(&p).unwrap();
    assert_eq!(r.ctx.0.finishes.load(Ordering::SeqCst), 1);
    assert!(r.check_ready().is_ok());
    r.queue(0..3).unwrap();
    assert_eq!(r.ctx.0.launches.load(Ordering::SeqCst), 3);
}

#[test]
fn unified_queue_fence() {
    use tessera_gpukit::device::DeviceBuffer;
    use tessera_mem::Backing;
    let _guard = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = tessera_gpukit::device::cached_context::<LaneMock>().unwrap();
    ctx.0.unified.store(true, Ordering::SeqCst);
    let (ctl, tbl, wt, out) = (
        Slot::floats(0, 4),
        Slot::floats(1, 4),
        Slot::floats(2, 4),
        Slot::floats(3, 4),
    );
    let w = Loaded {
        weight: 0,
        slot: wt,
        share: None,
        part: None,
        bytes: None,
    };
    let plan = Plan {
        id: Plan::fresh(),
        buffers: vec![16; 4],
        zones: vec![0; 4],
        inputs: vec![ctl],
        table: Some(tbl),
        weights: vec![w],
        steps: vec![mk_step(0, vec![ctl, wt], out, Some(tbl))],
        ..Plan::default()
    };
    let mut t = Runner::<LaneMock>::new(plan.clone(), &Settings::default()).unwrap();
    let mut d = Runner::<LaneMock>::new(plan, &Settings::default()).unwrap();
    ctx.reset(0, false);
    assert!(!DeviceBuffer::pinned(ctx, 16).unwrap().queue_safe());
    for s in [ctl, tbl, wt] {
        let b = t.held().get(s).backing();
        assert!(b.mapped().is_some() && b.queue_safe());
    }
    let fin = || ctx.0.finishes.load(Ordering::SeqCst);
    let take = || std::mem::take(&mut *ctx.0.observed.lock().unwrap());

    // Host upload and mapped slice drain before mutating queued inputs.
    t.held_mut().upload_at(ctl, 0, &[1, 2, 3, 4]).unwrap();
    t.held_mut().upload_at(tbl, 0, &[10, 20, 30, 40]).unwrap();
    t.queue(0..1).unwrap();
    assert_eq!(fin(), 0);
    t.held_mut().upload_at(ctl, 0, &[9; 4]).unwrap();
    assert_eq!(
        (fin(), take()),
        (1, vec![vec![1, 2, 3, 4], vec![0; 4], vec![10, 20, 30, 40]])
    );
    t.queue(0..1).unwrap();
    t.held_mut().mapped_slot(tbl).unwrap()[..4].copy_from_slice(&[5, 6, 7, 8]);
    assert_eq!((fin(), take()[2].clone()), (2, vec![10, 20, 30, 40]));

    // Drafter writes do not stall target. Submit retires ticket.
    t.held_mut().upload_at(ctl, 0, &[7; 4]).unwrap();
    t.queue(0..1).unwrap();
    d.held_mut().upload_at(ctl, 0, &[42; 4]).unwrap();
    assert_eq!(fin(), 2);
    d.submit(0..1).unwrap();
    assert_eq!((fin(), take()[0].clone()), (3, vec![7; 4]));
    t.held_mut().upload_at(ctl, 0, &[8; 4]).unwrap();
    assert_eq!(fin(), 3);

    // copy_from arms fence so reads drain first.
    t.copy_from(ctl, 0, 12345, 4).unwrap();
    assert_eq!(fin(), 3);
    let _ = (t.held().bytes(ctl).unwrap(), take());
    assert_eq!(fin(), 4);

    // Failed drain rejects overwrite and preserves pre-mutation bytes.
    t.queue(0..1).unwrap();
    ctx.0.fail_finish.store(true, Ordering::SeqCst);
    assert!(t.held_mut().upload_at(ctl, 0, &[99; 4]).is_err());
    assert!(t.held_mut().mapped_slot(ctl).is_none());
    ctx.0.fail_finish.store(false, Ordering::SeqCst);
    t.held_mut().upload_at(ctl, 0, &[55; 4]).unwrap();
    assert_eq!(take()[0], vec![8; 4]);
    ctx.0.unified.store(false, Ordering::SeqCst);
}

#[test]
fn l2_persist_knobs() {
    let mib = 1024 * 1024;
    let empty = Knobs::default();
    assert_eq!(l2_persist_bytes_for(&empty, "sm_121", 1), 4 * mib);
    assert_eq!(l2_persist_bytes_for(&empty, "sm_121", 16), 4 * mib);
    assert_eq!(l2_persist_bytes_for(&empty, "sm_121", 17), 0);
    assert_eq!(l2_persist_bytes_for(&empty, "sm_121", 0), 0);
    assert_eq!(l2_persist_bytes_for(&empty, "sm_120", 1), 0);
    assert_eq!(l2_persist_bytes_for(&empty, "sm_89", 1), 0);

    let mut off = Knobs::default();
    off.parse("cuda_l2_persist:mib=0").unwrap();
    assert_eq!(l2_persist_bytes_for(&off, "sm_121", 1), 0);

    let mut custom = Knobs::default();
    custom.parse("cuda_l2_persist:mib=8").unwrap();
    custom.parse("cuda_l2_persist:max_rows=4").unwrap();
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 4), 8 * mib);
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 5), 0);

    let _guard = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut decode = lane_plan();
    decode.batch_rows = Some(1);
    let mut prefill = lane_plan();
    prefill.batch_rows = Some(32);

    let mut r = Runner::<LaneMock>::new(decode, &Settings::default()).unwrap();
    r.knobs(&empty, "sm_121");
    r.ctx.reset(0, false);
    r.submit(0..1).unwrap();
    assert_eq!(
        *r.ctx.0.l2_persist.lock().unwrap(),
        vec![(4096, 64, 4 * mib)]
    );

    r.replan(&prefill).unwrap();
    r.ctx.reset(0, false);
    r.submit(0..1).unwrap();
    assert_eq!(*r.ctx.0.l2_persist.lock().unwrap(), vec![(0, 0, 0)]);
}

#[test]
fn host_kv_reused() {
    let _guard = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = tessera_gpukit::device::cached_context::<LaneMock>().unwrap();
    ctx.0.unified.store(false, Ordering::SeqCst);
    ctx.0.pin_calls.store(0, Ordering::SeqCst);
    ctx.0.unpin_calls.store(0, Ordering::SeqCst);
    ctx.0.peak_pins.store(0, Ordering::SeqCst);
    let plan_with = |buf: u32| {
        let slot = Slot::floats(buf, 128);
        let mut buffers = vec![512; buf as usize + 1];
        buffers[buf as usize] = 512;
        let info = KeptInfo {
            slots: 1,
            context: 32,
            width: 4,
            page_rows: 16,
            interleaved: false,
            sparse: false,
        };
        Plan {
            id: Plan::fresh(),
            buffers,
            zones: vec![0; buf as usize + 1],
            kept: vec![(0, slot)],
            kept_info: vec![info],
            ..Plan::default()
        }
    };
    let p1 = plan_with(0);
    let s1 = p1.kept[0].1;
    let mut r1 = Runner::<LaneMock>::new(p1, &Settings::default()).unwrap();
    assert_eq!(r1.open_host_kv(2, 16, Backed::Own).unwrap(), HostPool::Own);
    let ptr1 = r1.kv.host_ptr(s1);
    assert_ne!(ptr1, 0);
    assert_eq!(ctx.0.pin_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.0.unpin_calls.load(Ordering::SeqCst), 0);

    // Reload with unchanged KV geometry reuses the pinned pool.
    let saved = r1.take_host_kv().expect("host kv pool");
    drop(r1);
    assert_eq!(ctx.0.unpin_calls.load(Ordering::SeqCst), 0);

    let p2 = plan_with(1);
    let s2 = p2.kept[0].1;
    let mut r2 = Runner::<LaneMock>::new(p2, &Settings::default()).unwrap();
    r2.stash_host_kv(Some(saved));
    assert_eq!(r2.open_host_kv(2, 16, Backed::Own).unwrap(), HostPool::Own);
    assert_eq!(r2.kv.host_ptr(s2), ptr1);
    assert_eq!(ctx.0.pin_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.0.unpin_calls.load(Ordering::SeqCst), 0);

    // Changing pages unpins the old pool before pinning.
    let saved = r2.take_host_kv().expect("host kv pool");
    drop(r2);
    let mut r3 = Runner::<LaneMock>::new(plan_with(0), &Settings::default()).unwrap();
    r3.stash_host_kv(Some(saved));
    assert_eq!(r3.open_host_kv(4, 16, Backed::Own).unwrap(), HostPool::Own);
    assert_eq!(ctx.0.pin_calls.load(Ordering::SeqCst), 2);
    assert_eq!(ctx.0.unpin_calls.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.0.peak_pins.load(Ordering::SeqCst), 1);
    drop(r3);
    assert_eq!(ctx.0.unpin_calls.load(Ordering::SeqCst), 2);
}
