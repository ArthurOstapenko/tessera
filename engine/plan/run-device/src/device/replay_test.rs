use super::{Runner, replay_chunks_for};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tessera_engine_settings::Settings;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::{Caches, Device};
use tessera_gpukit::launch::{KernelArgs, Launch as GpuLaunch};
use tessera_gpukit::{Error as GpuError, Platform};
use tessera_lower::form::F32_FORM;
use tessera_lower::{
    Arg, ByBackend, Kernel, KernelRef, Knobs, Launch, Plan, Shape, Slot, Source, Step, knobs,
};
use tessera_run::{Error as RunError, Run};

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
    log: Mutex<Vec<(&'static str, u8)>>,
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
    fn alloc(&self, _: usize) -> Result<u64, GpuError> {
        Ok(4096)
    }
    fn free(&self, _: u64) {}
    fn upload(&self, _: u64, _: &[u8]) -> Result<(), GpuError> {
        Ok(())
    }
    fn download(&self, _: u64, _: &mut [u8]) -> Result<(), GpuError> {
        Ok(())
    }
    fn zero(&self, _: u64, _: usize) -> Result<(), GpuError> {
        Ok(())
    }
    fn compile(&self, _: &str, _: &str) -> Result<(), GpuError> {
        Ok(())
    }
    fn finish(&self) -> Result<Option<f64>, GpuError> {
        self.0.finishes.fetch_add(1, Ordering::SeqCst);
        let lane = self.0.lane.load(Ordering::SeqCst);
        self.0.log.lock().unwrap().push(("finish", lane));
        if self.0.fail_finish.load(Ordering::SeqCst) {
            return Err(GpuError::Gpu("finish failed"));
        }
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
}

impl GpuLaunch for LaneMock {
    type Kernel = ();

    fn launch(
        &self,
        _: &(),
        _: (u32, u32, u32),
        _: (u32, u32, u32),
        _: u32,
        _: &mut KernelArgs,
    ) -> Result<(), GpuError> {
        let n = self.0.launches.fetch_add(1, Ordering::SeqCst) + 1;
        let lane = self.0.lane.load(Ordering::SeqCst);
        self.0.log.lock().unwrap().push(("launch", lane));
        if n == self.0.fail_on.load(Ordering::SeqCst) {
            return Err(GpuError::Gpu("injected launch failure"));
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
        vec![Launch {
            args: vec![Arg::at(step.write, 0)],
            shape: Shape::Line(1),
        }]
    }
}

fn lane_plan() -> Plan {
    let mut plan = Plan {
        id: Plan::fresh(),
        buffers: vec![64, 64, 64],
        zones: vec![0, 0, 0],
        ..Plan::default()
    };
    for lane in 0u8..3 {
        let slot = Slot {
            buffer: u32::from(lane),
            offset: 0,
            len: 4,
            form: F32_FORM,
            dims: 1,
            shape: [4, 0, 0, 0],
        };
        plan.steps.push(Step {
            kernel: KernelRef::new(OneLaunch("lane_step")),
            rule: "test",
            site: None,
            reads: Vec::new(),
            write: slot,
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane,
            table: None,
            index_table: None,
        });
    }
    plan
}

#[test]
fn multilane_failure_drains() {
    let same_plan = lane_plan();
    let mut runner = Runner::<LaneMock>::new(same_plan.clone(), &Settings::default()).unwrap();
    // Late failure on lane 2 drains, then recovers.
    runner.ctx.reset(3, false);
    assert!(runner.queue(0..3).is_err());
    assert_eq!(runner.ctx.active_lane(), 0);
    assert_eq!(runner.ctx.0.finishes.load(Ordering::SeqCst), 1);
    let log = runner.ctx.0.log.lock().unwrap().clone();
    assert_eq!(log.last(), Some(&("finish", 0)));
    assert!(log.contains(&("launch", 1)));
    assert!(runner.check_ready().is_ok());

    runner.ctx.reset(0, false);
    runner.queue(0..3).unwrap();
    assert_eq!(runner.ctx.0.launches.load(Ordering::SeqCst), 3);

    // Failed drain after late failure poisons the runner.
    runner.ctx.reset(3, true);
    assert!(runner.submit(0..3).is_err());
    assert_eq!(runner.ctx.0.finishes.load(Ordering::SeqCst), 1);
    assert!(matches!(runner.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(runner.queue(0..3), Err(RunError::Inconsistent)));

    // Same-plan replan cannot clear poison while finish still fails.
    assert!(runner.replan(&same_plan).is_err());
    assert!(matches!(runner.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(runner.queue(0..3), Err(RunError::Inconsistent)));

    // Once full-context finish succeeds, same-plan replan clears poison.
    runner.ctx.reset(0, false);
    runner.replan(&same_plan).unwrap();
    assert_eq!(runner.ctx.0.finishes.load(Ordering::SeqCst), 1);
    assert!(runner.check_ready().is_ok());
    runner.queue(0..3).unwrap();
    assert_eq!(runner.ctx.0.launches.load(Ordering::SeqCst), 3);
}
