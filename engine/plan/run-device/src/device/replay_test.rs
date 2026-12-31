use super::Runner;
use super::io_stage::{IoStage, MIN_STAGE_BYTES};
use super::l2::l2_persist_bytes_for;
use crate::tiny_test::{TinyDevice, kept_info, loaded, lock_ctx, make_plan, resident, step_of};
use std::sync::{Arc, MutexGuard};
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::device::Device;
use tessera_lower::{
    Arg, ByBackend, Kernel, KernelRef, Knobs, L2Policy, Launch, Plan, Shape, Slot, Source, Step,
};
use tessera_mem::DType;
use tessera_run::{
    AddNorm, Backed, CacheTrim, DirectStage, Error as RunError, GatherOp, HostPool, Run, SliceOp,
    SplitSum, Sum,
};
use tessera_steps::mx4_kn::{Mx4Kind, req_of};

/// The locked mock in queue mode.
pub(crate) fn lanes_ctx() -> (MutexGuard<'static, ()>, &'static TinyDevice) {
    let (guard, ctx) = lock_ctx();
    ctx.state().lanes = true;
    (guard, ctx)
}
/// Clears launches and logs, then arms launch and finish faults.
pub(super) fn arm(ctx: &TinyDevice, fail_launch: usize, fail_finish: usize) {
    let mut s = ctx.state();
    (s.lane, s.fail_launch, s.fail_finish) = (0, fail_launch, fail_finish);
    (s.finishes, s.work_finishes, s.next_l2) = (0, 0, (0, 0, 0, false));
    s.launched.clear();
    s.events.clear();
    s.in_flight.clear();
    s.observed.clear();
    s.l2.clear();
    s.launch_l2.clear();
}
fn finishes(ctx: &TinyDevice) -> usize {
    let ok = |e: &&String| e.starts_with("finish_") || e.starts_with("work_");
    ctx.state().events.iter().filter(ok).count()
}
fn launches(ctx: &TinyDevice) -> usize {
    ctx.state().launched.len()
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OneLaunch(pub(super) &'static str);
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
    fn sizes(&self) -> Vec<usize> {
        if self.0 == "cuda_dh_screen_ab" {
            vec![1, 256, 256]
        } else {
            Vec::new()
        }
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let mut slots = step.reads.clone();
        slots.extend(step.table);
        slots.push(step.write);
        let args = slots
            .into_iter()
            .map(|s| {
                if self.0 == "kn" && req_of(s).is_some() {
                    Arg::Mx4Kn(s)
                } else if self.0 == "fp4_shadow" && s.buffer == 0 {
                    use tessera_lower::{Fp4ShadowArg, ShadowFormat, SignSide};
                    Arg::Fp4Shadow(Box::new(Fp4ShadowArg {
                        format: ShadowFormat::Mxfp4p,
                        weight: s,
                        su: None,
                        sv: None,
                        signs: None,
                        su_first: 0,
                        sv_first: 0,
                        sign_side: SignSide::None,
                    }))
                } else {
                    Arg::at(s, 0)
                }
            })
            .collect();
        vec![Launch {
            args,
            shape: Shape::Line(1),
        }]
    }
}
pub(super) fn mk_step(lane: u8, reads: Vec<Slot>, write: Slot, table: Option<Slot>) -> Step {
    Step {
        table,
        ..step_of(lane, KernelRef::new(OneLaunch("step")), reads, write)
    }
}
fn lane_plan() -> Plan {
    let steps = (0u8..3).map(|l| mk_step(l, Vec::new(), Slot::floats(u32::from(l), 4), None));
    make_plan(vec![64; 3], steps.collect())
}

#[test]
fn multilane_failure_drains() {
    let (_guard, ctx) = lanes_ctx();
    let p = lane_plan();
    let mut r = Runner::<TinyDevice>::new(p.clone(), &Settings::default()).unwrap();
    // Late failure on lane 2 drains, then recovers.
    arm(ctx, 3, 0);
    assert!(r.queue(0..3).is_err() && ctx.active_lane() == 0);
    assert_eq!(finishes(ctx), 1);
    let ev = ctx.state().events.clone();
    assert!(ev.last() == Some(&"finish_ok".into()) && ev.contains(&"launch:1".into()));
    assert!(r.check_ready().is_ok());
    arm(ctx, 0, 0);
    r.queue(0..3).unwrap();
    assert_eq!(launches(ctx), 3);
    // Failed drain after late failure poisons runner and blocks uploads.
    arm(ctx, 3, usize::MAX);
    assert!(r.submit(0..3).is_err() && finishes(ctx) == 1);
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));
    let slot = p.steps[0].write;
    assert!(r.held_mut().upload_at(slot, 0, &[1; 4]).is_err());
    // Same-plan replan cannot clear poison while finish still fails.
    assert!(r.replan(&p).is_err());
    assert!(matches!(r.check_ready(), Err(RunError::Inconsistent)));
    assert!(matches!(r.queue(0..3), Err(RunError::Inconsistent)));
    // Once full-context finish succeeds, same-plan replan clears poison.
    arm(ctx, 0, 0);
    r.replan(&p).unwrap();
    assert!(finishes(ctx) == 1 && r.check_ready().is_ok());
    r.queue(0..3).unwrap();
    assert_eq!(launches(ctx), 3);
}

#[test]
fn unified_queue_fence() {
    use tessera_gpukit::device::DeviceBuffer;
    let (_guard, ctx) = lanes_ctx();
    ctx.state().unified = true;
    let [ctl, tbl, wt, out] = [0, 1, 2, 3].map(|b| Slot::floats(b, 4));
    let plan = Plan {
        inputs: vec![ctl],
        table: Some(tbl),
        weights: vec![loaded(0, wt)],
        ..make_plan(vec![16; 4], vec![mk_step(0, vec![ctl, wt], out, Some(tbl))])
    };
    let mut t = Runner::<TinyDevice>::new(plan.clone(), &Settings::default()).unwrap();
    let mut d = Runner::<TinyDevice>::new(plan.clone(), &Settings::default()).unwrap();
    let src = ctx.alloc(4).unwrap();
    ctx.upload(src, &[8; 4]).unwrap();
    arm(ctx, 0, 0);
    assert!(!DeviceBuffer::pinned(ctx, 16).unwrap().queue_safe());
    for s in [ctl, tbl, wt] {
        let b = t.held().get(s).backing();
        assert!(b.mapped().is_some() && b.queue_safe());
    }
    let fin = || finishes(ctx);
    let take = || std::mem::take(&mut ctx.state().observed);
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
    t.copy_from(ctl, 0, src, 4).unwrap();
    assert_eq!(fin(), 3);
    let _ = (t.held().bytes(ctl).unwrap(), take());
    assert_eq!(fin(), 4);
    // Failed drain rejects overwrite and preserves pre-mutation bytes.
    t.queue(0..1).unwrap();
    ctx.state().fail_finish = usize::MAX;
    assert!(t.held_mut().upload_at(ctl, 0, &[99; 4]).is_err());
    assert!(t.held_mut().mapped_slot(ctl).is_none());
    ctx.state().fail_finish = 0;
    t.held_mut().upload_at(ctl, 0, &[55; 4]).unwrap();
    assert_eq!(take()[0], vec![8; 4]);
    // Thread-local queue blocks foreign-thread runner and buffer access.
    ctx.state().local_queue = true;
    let ((rtx, rrx), (dtx, drx)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    let (f, c) = (Arc::clone(&t.fence), ctx.clone());
    let owner = std::thread::spawn(move || {
        f.mark(&c, c.note_queued());
        rtx.send(()).unwrap();
        drx.recv().unwrap();
        f.sync(&c).unwrap();
    });
    rrx.recv().unwrap();
    assert!(t.check_ready().is_err() && t.queue(0..1).is_err() && t.submit(0..1).is_err());
    assert!(t.replan(&plan).is_err() && t.finish_ctx().is_err() && t.held().bytes(out).is_err());
    dtx.send(()).unwrap();
    owner.join().unwrap();
    t.submit(0..1).unwrap();
}

#[test]
fn l2_persist_knobs() {
    let mib = 1024 * 1024;
    let empty = Knobs::default();
    assert_eq!(l2_persist_bytes_for(&empty, "sm_120", 1), 0);
    let mut on = Knobs::default();
    on.parse("cuda_l2_persist:mib=4").unwrap();
    for r in [16, 17, 32768] {
        assert_eq!(l2_persist_bytes_for(&on, "sm_121", r), 4 * mib);
    }
    let mut wide = Knobs::default();
    wide.parse("cuda_l2_persist:mib=80").unwrap();
    assert_eq!(l2_persist_bytes_for(&wide, "sm_120", 1024), 80 * mib);
    let mut custom = Knobs::default();
    custom.parse("cuda_l2_persist:mib=8").unwrap();
    custom.parse("cuda_l2_persist:max_rows=4").unwrap();
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 4), 8 * mib);
    assert_eq!(l2_persist_bytes_for(&custom, "sm_120", 5), 0);
    let (_guard, ctx) = lanes_ctx();
    let batch = |rows| Plan {
        batch_rows: Some(rows),
        ..lane_plan()
    };
    let windows = |r: &mut Runner<TinyDevice>| {
        arm(ctx, 0, 0);
        r.submit(0..1).unwrap();
        ctx.state().l2.clone()
    };
    let mut r = Runner::<TinyDevice>::new(batch(1), &Settings::default()).unwrap();
    r.knobs(&empty, "sm_121");
    assert_eq!(windows(&mut r), [(0, 0, 0)]);
    r.knobs(&on, "sm_121");
    let [(ptr, window, persist)] = windows(&mut r)[..] else {
        panic!("one L2 window");
    };
    assert!(ctx.state().mem.contains_key(&ptr) && (window, persist) == (64, 4 * mib));
    // Smaller scratch need keeps full buffer window.
    let mut small = batch(1);
    small.buffers = vec![32; 3];
    r.replan(&small).unwrap();
    assert_eq!(windows(&mut r), [(ptr, 64, 4 * mib)]);
    r.knobs(&custom, "sm_121");
    r.replan(&batch(32)).unwrap();
    assert_eq!(windows(&mut r), [(0, 0, 0)]);
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct SlabStep(usize);
    impl Kernel for SlabStep {
        fn name(&self) -> &'static str {
            "slab"
        }
        fn source(&self) -> Source {
            OneLaunch("slab").source()
        }
        fn launches(&self, step: &Step) -> Vec<Launch> {
            let l = OneLaunch("slab").launches(step).pop().unwrap();
            vec![l.clone(), l]
        }
        fn l2_bytes(&self, _: &Step) -> usize {
            self.0
        }
        fn l2_window(&self, step: &Step, launch: usize) -> Option<(Slot, usize, L2Policy)> {
            let pol = if launch == 1 {
                L2Policy::Streaming
            } else {
                L2Policy::Persist
            };
            Some((step.write, self.0, pol))
        }
    }
    let slab_slot = Slot::floats(0, 16);
    let st = step_of(0, KernelRef::new(SlabStep(64)), vec![], slab_slot);
    let mut sr =
        Runner::<TinyDevice>::new(make_plan(vec![64], vec![st]), &Settings::default()).unwrap();
    sr.knobs(&empty, "sm_121");
    arm(ctx, 0, 0);
    sr.submit(0..1).unwrap();
    let sp_ptr = sr.address(slab_slot).unwrap();
    assert_eq!(ctx.state().l2, [(0, 0, 64)]);
    assert_eq!(
        ctx.state().launch_l2,
        [(sp_ptr, 64, 64, false), (sp_ptr, 64, 0, true)]
    );
}

#[test]
fn host_kv_reused() {
    let (_guard, ctx) = lanes_ctx();
    let pins = || {
        let s = ctx.state();
        (s.pins, s.unpins)
    };
    let plan_with = |buf: u32| Plan {
        kept: vec![(0, Slot::floats(buf, 128))],
        kept_info: vec![kept_info(1, 32, 4, 16)],
        ..make_plan(vec![512; buf as usize + 1], Vec::new())
    };
    let open = |buf, saved, pages| {
        let p = plan_with(buf);
        let s = p.kept[0].1;
        let mut r = Runner::<TinyDevice>::new(p, &Settings::default()).unwrap();
        r.stash_host_kv(saved);
        assert_eq!(
            r.open_host_kv(pages, 16, Backed::Own).unwrap(),
            HostPool::Own
        );
        (r, s)
    };
    let (mut r1, s1) = open(0, None, 2);
    let ptr1 = r1.kv.host_ptr(s1);
    assert!(ptr1 != 0 && pins() == (1, 0));
    // Reload with unchanged KV geometry reuses the pinned pool.
    let saved = r1.take_host_kv().expect("host kv pool");
    drop(r1);
    assert_eq!(pins(), (1, 0));
    let (mut r2, s2) = open(1, Some(saved), 2);
    assert!(r2.kv.host_ptr(s2) == ptr1 && pins() == (1, 0));
    // Changing pages unpins the old pool before pinning.
    let saved = r2.take_host_kv().expect("host kv pool");
    drop(r2);
    let (r3, _) = open(0, Some(saved), 4);
    assert_eq!((pins(), ctx.state().peak_pins), ((2, 1), 1));
    drop(r3);
    assert_eq!(pins(), (2, 2));
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NormLaunch(pub &'static str, pub u32, pub u32, pub u32);
impl Kernel for NormLaunch {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        OneLaunch(self.0).source()
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        let mut l = OneLaunch(self.0).launches(step);
        for v in [self.1, self.2, self.3] {
            l[0].args.push(Arg::value(&v));
        }
        l
    }
}
pub(super) struct SplitMockSum {
    pub(super) ctx: &'static TinyDevice,
    pub(super) allow_split: bool,
    pub(super) allow_norm: bool,
    pub(super) allow_gr_split: bool,
    pub(super) direct: Option<DirectStage>,
    pub(super) events: Vec<(&'static str, u8, u64)>,
}
impl SplitMockSum {
    pub(super) fn new(ctx: &'static TinyDevice) -> Self {
        Self {
            ctx,
            allow_split: true,
            allow_norm: false,
            allow_gr_split: true,
            direct: None,
            events: vec![],
        }
    }
    pub(super) fn run(&mut self, r: &Runner<TinyDevice>, n: usize) {
        self.events.clear();
        arm(self.ctx, 0, 0);
        let out = r.launch_all(0..n, Some(self), false);
        out.map_err(|e| e.into_error()).unwrap();
    }
    pub(super) fn kinds(&self) -> Vec<(&'static str, u8)> {
        self.events.iter().map(|&(k, l, _)| (k, l)).collect()
    }
    fn ok(&mut self, k: &'static str, from: u64) -> Result<bool, RunError> {
        self.events.push((k, self.ctx.active_lane(), from));
        Ok(true)
    }
}
macro_rules! mock_sum {
    (ops { $($fn:ident($ty:ty) => $tag:literal;)* } sup { $($sfn:ident($($sty:ty),*) => $fld:ident;)* }) => {
        $(fn $fn(&mut self, op: $ty) -> Result<bool, RunError> { self.ok($tag, op.from) })*
        $(fn $sfn(&self, $(_: $sty),*) -> bool { self.$fld })*
    };
}
impl Sum for SplitMockSum {
    fn sum(&mut self, from: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        self.ok("sum", from).map(|_| ())
    }
    fn sum_bf16(&mut self, from: u64, _: u64, _: usize, _: DType) -> Result<bool, RunError> {
        self.ok("sum_bf16", from)
    }
    fn direct_stage(&self, bytes: usize, wire: DType, bf16: bool) -> Option<DirectStage> {
        let d = self.direct?;
        (bf16 && wire == DType::Bf16 && bytes <= d.max_bytes).then_some(d)
    }
    fn rs_scratch(&self, _: usize) -> Option<u64> {
        self.allow_norm.then_some(0x7000_0000)
    }
    mock_sum! {
        ops {
            sum_send(SplitSum) => "sum_send";
            sum_wait(SplitSum) => "sum_wait";
            gather_rows(SliceOp) => "gather_rows";
            gather_rows_send(SliceOp) => "gr_send";
            gather_rows_wait(SliceOp) => "gr_wait";
            gather_parts(GatherOp<'_>) => "gather_parts";
            gather_send(GatherOp<'_>) => "ag_send";
            gather_wait(GatherOp<'_>) => "ag_wait";
            reduce_scatter(SliceOp) => "reduce_scatter";
            reduce_scatter_send(SliceOp) => "rs_send";
            reduce_scatter_wait(SliceOp) => "rs_wait";
        }
        sup {
            supports_split_sum(usize, DType, bool) => allow_split;
            supports_split_gather_rows(SliceOp) => allow_gr_split;
            supports_split_gather(GatherOp<'_>) => allow_gr_split;
            supports_split_reduce_scatter(SliceOp) => allow_gr_split;
        }
    }
    fn sum_wait_add_norm(&mut self, a: AddNorm) -> Result<bool, RunError> {
        let k = ["sum_wait_norm", "sum_wait_norm1"][usize::from(a.plus_one)];
        self.allow_norm
            .then(|| self.ok(k, a.from))
            .transpose()
            .map(|v| v.unwrap_or(false))
    }
    fn reduce_scatter_add_norm(&mut self, a: AddNorm) -> Result<bool, RunError> {
        self.allow_norm
            .then(|| self.ok("rs_norm", a.out))
            .transpose()
            .map(|v| v.unwrap_or(false))
    }
}

#[test]
fn split_phase_overlap() {
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::kernels::AllReduce;
    use tessera_steps::hazard::COMM_LANE;
    let (_guard, ctx) = lanes_ctx();
    let bf = |buf, len| Slot {
        form: BF16_FORM,
        ..Slot::floats(buf, len)
    };
    let n = 4 * 3584;
    let q = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|i| bf(i, if i == 3 { 3584 } else { n }));
    let (len, wire, bf16) = (n, DType::Bf16, true);
    let ar_k = || KernelRef::new(AllReduce { len, wire, bf16 });
    let norm = |name| KernelRef::new(NormLaunch(name, 4, 3584, 1e-5f32.to_bits()));
    let ol = |s| KernelRef::new(OneLaunch(s));
    // MoE diamond: routed, AR, shared, norm, up+add, final AR.
    let steps = |name| {
        vec![
            step_of(0, ol("routed"), vec![q[0]], q[1]),
            step_of(COMM_LANE, ar_k(), vec![q[1]], q[2]),
            step_of(0, ol("sh_gate"), vec![q[0]], q[4]),
            step_of(0, ol("sh_down"), vec![q[4]], q[5]),
            step_of(0, norm(name), vec![q[2], q[3]], q[6]),
            step_of(0, ol("up_add"), vec![q[6], q[5]], q[7]),
            step_of(0, ar_k(), vec![q[7]], q[8]),
        ]
    };
    let ds = tessera_run::DirectStage {
        base: 0x9000_0000,
        stride: 256 << 10,
        slots: 3,
        max_bytes: 256 << 10,
    };
    let run_split = |name, allow_split, direct| {
        let p = make_plan(vec![n * 2; 9], steps(name));
        let r = Runner::<TinyDevice>::new(p, &Settings::default()).unwrap();
        let mut sum = SplitMockSum::new(ctx);
        (
            sum.allow_split,
            sum.allow_norm,
            sum.allow_gr_split,
            sum.direct,
        ) = (allow_split, true, false, direct);
        sum.run(&r, 7);
        sum
    };
    let sum = run_split("block_norm", true, Some(ds));
    let w3 = [
        ("sum_send", 0, ds.base),
        ("sum_wait_norm", 0, ds.base),
        ("sum_bf16", 0, ds.base + 2 * ds.stride),
    ];
    assert_eq!(sum.events, w3);
    let ev = ctx.state().events.clone();
    assert!(
        ev.iter()
            .filter(|e| e.starts_with("la"))
            .all(|e| e.ends_with(":0"))
    );
    assert_eq!(ev.iter().filter(|e| e.starts_with("launch:")).count(), 4);
    // Split disabled: falls back to monolithic COMM_LANE AR.
    let sum3 = run_split("block_norm", false, None);
    assert_eq!(sum3.kinds(), vec![("sum_bf16", COMM_LANE), ("sum_bf16", 0)]);
    // Norm kernel name picks unit-offset semantics.
    let sum1 = run_split("block_norm1", true, Some(ds));
    assert_eq!(
        (sum1.events.len(), sum1.events[1]),
        (3, ("sum_wait_norm1", 0, ds.base))
    );
}

#[test]
fn stage_drop_unpins() {
    let (_guard, ctx) = lanes_ctx();
    let big = Slot::floats(0, MIN_STAGE_BYTES / 4);
    let plan = make_plan(vec![MIN_STAGE_BYTES], vec![mk_step(0, vec![], big, None)]);
    let r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    let (mut stage, data) = (IoStage::new(ctx), vec![42u8; MIN_STAGE_BYTES]);
    assert!(
        stage
            .upload_spans(&r.base.held, &[(big, 0, &data[..])], None)
            .unwrap()
    );
    let unpins = ctx.state().unpins;
    assert!(stage.has_pending());
    // Drop drains before unpin.
    drop(stage);
    assert_eq!(ctx.state().unpins, unpins + 1);
}
pub(crate) fn kn_plan() -> (Plan, Slot) {
    let form = tessera_lower::form::named("mxfp4").unwrap();
    let (dims, shape) = tessera_steps::pack_shape(&[4, 768, 1024], 4 * 768 * 1024);
    let w = Slot {
        buffer: 1,
        offset: 512,
        len: 4 * 768 * 1024,
        form,
        dims,
        shape,
    };
    let k = KernelRef::new(OneLaunch("kn"));
    let s = step_of(0, k, vec![w, w], Slot::floats(2, 768));
    let plan = Plan {
        steps: vec![s],
        buffers: vec![64, w.start() + w.bytes(), 768 * 4],
        zones: vec![0; 3],
        ..Default::default()
    };
    (plan, w)
}

#[test]
fn mx4_kn_cache() {
    let (_guard, ctx) = lanes_ctx();
    let (plan, w) = kn_plan();
    let mut c = crate::mx4_kn::Mx4KnCache::<TinyDevice>::default();
    c.bind_plan(&plan);
    let ensure = |c: &mut crate::mx4_kn::Mx4KnCache<TinyDevice>, span: usize| {
        c.ensure_with(ctx, |_| 0x2000, |_| span, || Ok(()), |_| true)
    };
    assert!(ensure(&mut c, 64).is_err());
    assert!(ensure(&mut c, w.bytes()).unwrap());
    assert!(!ensure(&mut c, w.bytes()).unwrap());
    assert_eq!(launches(ctx), 1);
    assert_ne!(c.ptr_kind(Mx4Kind::Kn, 0x2000, w), 0);
    assert_eq!(c.bytes(), w.bytes() as u64);
    assert!(ensure(&mut c, 64).is_err());
    assert_eq!(c.take_overlapping(0x2040, 64).len(), 1);
    assert_eq!(c.ptr_kind(Mx4Kind::Kn, 0x2000, w), 0);
    assert_eq!(c.bytes(), 0);
    let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    arm(ctx, 0, 0);
    r.base.budget = Some(r.base.held.total());
    assert!(matches!(
        r.ensure_mx4_kn(None),
        Err(RunError::OverBudget { .. })
    ));
    assert_eq!(r.mx4_kn.bytes(), 0);
    r.base.budget = None;
    r.ensure_mx4_kn(None).unwrap();
    r.trim_mx4_kn(&mut None).unwrap();
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    r.mx4_kn.bind_plan(&Plan::default());
    r.trim_caches_with(None, CacheTrim::Partial).unwrap();
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    arm(ctx, 0, usize::MAX);
    assert!(r.trim_mx4_kn(&mut None).is_err());
    assert_eq!(r.mx4_kn.bytes(), w.bytes() as u64);
    arm(ctx, 0, 0);
    r.trim_caches_with(None, CacheTrim::Full).unwrap();
    assert_eq!(r.mx4_kn.bytes(), 0);
}
fn kn_runner() -> Runner<TinyDevice> {
    let mut r = Runner::<TinyDevice>::new(kn_plan().0, &Settings::default()).unwrap();
    arm(r.ctx, 0, 0);
    r.ensure_mx4_kn(None).unwrap();
    assert!(r.mx4_kn.bytes() > 0);
    r
}

#[test]
fn mx4_kn_bind_budget() {
    // Alloc retry, then a rounded weight, under a tight budget.
    for fail_alloc in [true, false] {
        let _guard = lanes_ctx();
        let mut r = kn_runner();
        tap_seed(&mut r);
        // A two-byte weight needs a four-byte minimum physical allocation.
        let mut slot = Slot::floats(0, 1);
        slot.form = tessera_lower::form::BF16_FORM;
        let mut next = Plan::default();
        (next.buffers, next.zones, next.weights) = (vec![2], vec![0], vec![loaded(0, slot)]);
        let estimated = r.base.held.plan_bytes(&next, |_, _| None);
        let (mx4, drop_saves) = (r.mx4_kn.bytes(), r.base.held.scratch_reclaimable(&next));
        r.base.budget = Some(estimated + r.base.stage + r.tap_stage.alloc_bytes() + mx4);
        r.ctx.state().fail_alloc = fail_alloc;
        r.replan(&next).unwrap();
        assert!(!r.ctx.state().fail_alloc);
        assert_eq!(
            r.base.held.total(),
            estimated - if fail_alloc { drop_saves } else { 0 }
        );
        // Retry reclaims MX4 and unused scratch after failed alloc.
        assert_eq!(r.mx4_kn.bytes(), if fail_alloc { 0 } else { mx4 });
        assert_eq!(r.tap_stage.alloc_bytes(), 4096);
    }
}
pub(super) fn tap_seed(r: &mut Runner<TinyDevice>) {
    use tessera_run::{TapStageOp, TapStageOut};
    let alloc_op = TapStageOp::Alloc { slot: 0, bytes: 8 };
    let alloc = r.tap_stage(alloc_op).unwrap();
    let TapStageOut::Addr { epoch, .. } = alloc else {
        panic!("tap not allocated");
    };
    r.tap_stage(TapStageOp::Write {
        slot: 0,
        epoch,
        dst_off: 0,
        src: &[7],
    })
    .unwrap();
}
#[test]
fn mx4_kn_cache_dirty() {
    let _guard = lanes_ctx();
    let mut r = kn_runner();
    let mut next = Plan::default();
    (next.buffers, next.zones) = (vec![8192], vec![0]);
    let bytes = r.mx4_kn.bytes();
    arm(r.ctx, 0, usize::MAX);
    assert!(r.replan(&next).is_err() && r.dirty && r.has_idle_kn());
    assert!(r.base.held.bound_indices().len() == 1 && r.trim_caches().is_err());
    assert_eq!(r.mx4_kn.bytes(), bytes);
    arm(r.ctx, 0, 0);
    r.trim_caches().unwrap();
    assert_eq!(r.mx4_kn.bytes(), 0);
}
#[test]
fn mx4_kn_reuse() {
    let (_guard, ctx) = lock_ctx();
    let len = 4 * 768 * 1024;
    let (dims, shape) = tessera_steps::pack_shape(&[4, 768, 1024], len);
    let mut w0 = Slot::floats(1, len / 4);
    (w0.offset, w0.len, w0.dims, w0.shape) = (512, len, dims, shape);
    w0.form = tessera_lower::form::named("mxfp4").unwrap();
    let wb = w0.bytes();
    let mk = |idx: usize| {
        let mut w = w0;
        w.offset = 512 + idx * wb;
        let k = KernelRef::new(OneLaunch("kn"));
        let step = step_of(0, k, vec![w, w], Slot::floats(2, 768));
        let mut p = Plan::default();
        (p.id, p.steps) = (Plan::fresh(), vec![step]);
        (p.buffers, p.zones) = (vec![64, 512 + 3 * wb, 768 * 4], vec![0; 3]);
        p
    };
    let (pa, pb, pc) = (mk(0), mk(1), mk(2));
    let mut r = Runner::<TinyDevice>::new(pa.clone(), &Settings::default()).unwrap();
    r.launching(crate::tiny_test::graphed(true));
    let snap = || {
        let s = ctx.state();
        (s.captures, s.replays)
    };
    let base = r.base.held.total() + r.base.stage;
    r.base.budget = Some(base + 2 * wb as u64);
    r.submit(0..1).unwrap();
    assert_eq!((r.mx4_kn.bytes(), snap()), (wb as u64, (1, 1)));
    r.replan(&pb).unwrap();
    r.submit(0..1).unwrap();
    assert_eq!((r.mx4_kn.bytes(), r.graphs.len()), (2 * wb as u64, 2));
    assert_eq!(snap(), (2, 2));
    r.replan(&pa).unwrap();
    r.submit(0..1).unwrap();
    assert_eq!((r.mx4_kn.bytes(), snap()), (2 * wb as u64, (2, 3)));
    r.base.budget = Some(base + wb as u64);
    r.replan(&pc).unwrap();
    r.submit(0..1).unwrap();
    assert_eq!((r.mx4_kn.bytes(), r.graphs.len()), (wb as u64, 1));
    assert_eq!(snap(), (3, 4));
}
#[test]
fn fp4_shadow_lifecycle() {
    let (_guard, ctx) = lanes_ctx();
    let mut w = Slot::floats(0, 128 * 128);
    w.form = tessera_lower::form::named("trellis_k4_pmul1x_f16").unwrap();
    (w.dims, w.shape) = tessera_steps::pack_shape(&[1, 128, 128], 128 * 128);
    let (act, mut tiny, mut ex) = (Slot::floats(1, 16), Slot::floats(1, 1), Slot::floats(0, 16));
    (tiny.form, ex.offset) = (tessera_lower::form::BF16_FORM, w.bytes() / 4);
    let sh_step = |d| {
        vec![step_of(
            0,
            KernelRef::new(OneLaunch("fp4_shadow")),
            vec![w],
            d,
        )]
    };
    let mk = |buffers: Vec<usize>, weights, steps| Plan {
        zones: vec![0; buffers.len()],
        buffers,
        weights,
        steps,
        ..Default::default()
    };
    let wb = w.bytes();
    // Non-weight copy_from keeps shadow, retire reclaims it.
    let plan = mk(vec![wb, act.bytes()], vec![loaded(0, w)], sh_step(act));
    let mut r = Runner::<TinyDevice>::new(plan, &Settings::default()).unwrap();
    arm(ctx, 0, 0);
    r.ensure_mx4_kn(None).unwrap();
    let sh = r.mx4_kn.bytes();
    assert!(sh > 0 && r.mx4_kn.entries.is_empty() && r.mx4_kn.has_kernels());
    let ap = r.slot_ptr(act);
    r.copy_from(act, 0, ap, 16).unwrap();
    assert_eq!(r.mx4_kn.bytes(), sh);
    let owned = mk(vec![wb + 64], vec![loaded(0, w), loaded(1, ex)], vec![]);
    r.base.held.release_subset_weights(&owned, &mut r.retired);
    r.base.held.drop_scratch(&mut r.retired);
    r.retire(None, false).unwrap();
    assert!(r.mx4_kn.is_empty() && r.mx4_kn.has_kernels() && r.base.held.total() == 0);
    arm(ctx, 0, 0);
    drop(r);
    assert_eq!(ctx.state().finishes, 1);
    // Weight copy_from, OOM retry, and budget pressure evict shadows.
    let w_only = mk(vec![wb], vec![loaded(0, w)], sh_step(w));
    let grow = mk(vec![wb, 2], vec![loaded(0, w), loaded(1, tiny)], vec![]);
    for fail_alloc in [true, false] {
        let mut r = Runner::<TinyDevice>::new(w_only.clone(), &Settings::default()).unwrap();
        arm(ctx, 0, 0);
        r.ensure_mx4_kn(None).unwrap();
        if fail_alloc {
            let wp = r.slot_ptr(w);
            r.copy_from(w, 0, wp, 16).unwrap();
            assert_eq!(r.mx4_kn.bytes(), 0);
            r.ensure_mx4_kn(None).unwrap();
            r.ctx.state().fail_alloc = true;
        } else {
            r.base.budget = Some((wb + 2) as u64 + r.base.stage + sh);
        }
        r.replan(&grow).unwrap();
        assert!(!r.ctx.state().fail_alloc && r.mx4_kn.bytes() == 0);
    }
}
/// Plan with `experts` pageable experts and extra scratch.
fn expert_plan(id: u64, experts: u32, stride: usize, extra: usize) -> Plan {
    let len = 2 * experts as usize * stride;
    let weight = Slot {
        buffer: 0,
        offset: 0,
        len,
        form: tessera_lower::form::named("trellis_k4").unwrap(),
        dims: 3,
        shape: [experts, 128, (stride / 64) as u32, 0],
    };
    let out = Slot::floats(if extra > 0 { 2 } else { 1 }, 16);
    let b = weight.bytes();
    let buffers = if extra > 0 {
        vec![b, extra, 64]
    } else {
        vec![b, 64]
    };
    let step = step_of(0, KernelRef::new(OneLaunch("step")), vec![weight], out);
    let mut plan = make_plan(buffers, vec![step]);
    plan.id = id;
    plan.weights.push(loaded(0, weight));
    plan
}
fn stream_settings(memory: u64, staging: bool) -> Settings {
    let mut s = Settings::default();
    (s.memory, s.weight_streaming, s.weight_staging) = (Memory::Bytes(memory), true, staging);
    s
}
#[test]
fn validate_plan_paged() {
    let (_guard, _ctx) = lock_ctx();
    let plan = expert_plan(Plan::fresh(), 8, 1024, 0);
    let r = Runner::<TinyDevice>::new(plan.clone(), &stream_settings(4096, false)).unwrap();
    assert!(r.pager.is_some());
    let (vram, held) = (r.pager.as_ref().unwrap().vram_bytes(), r.base.held.total());
    let (mut raw, scratch) = (plan.clone(), expert_plan(Plan::fresh(), 8, 1024, 2000));
    raw.id = Plan::fresh();
    assert!(r.validate_plan(&raw).is_ok() && r.validate_plan(&scratch).is_ok());
    let big = expert_plan(Plan::fresh(), 8, 8192, 8192);
    let raw_sum: u64 = big.buffers.iter().map(|&b| b as u64).sum();
    let err = r.validate_plan(&big).unwrap_err();
    let RunError::OverBudget { planned, budget } = err else {
        panic!("expected over budget, got {err:?}");
    };
    assert_eq!(budget, 4096);
    assert!(planned < raw_sum, "{planned} >= {raw_sum}");
    let p = r.pager.as_ref().unwrap();
    assert_eq!((p.vram_bytes(), r.base.held.total()), (vram, held));
    assert_eq!(
        (
            p.cached_size(raw.id),
            p.cached_size(scratch.id),
            p.cached_size(big.id)
        ),
        (None, None, None)
    );
    let mut s = stream_settings(4096, false);
    s.memory_reserve = 512;
    let rr = Runner::<TinyDevice>::new(plan, &s).unwrap();
    let (b, rp) = (&rr.base, rr.pager.as_ref().unwrap());
    assert!(b.avail_budget() == Some(3584) && b.reserve == 512 && b.reserve_charged == 512);
    assert!(rp.vram_bytes() < p.vram_bytes() && b.held.total() + rp.vram_bytes() <= 3584);
}
fn small_runner(memory: u64) -> Runner<TinyDevice> {
    let plan = make_plan(vec![64], Vec::new());
    Runner::<TinyDevice>::new(plan, &stream_settings(memory, false)).unwrap()
}
fn check_one(res: Result<(), RunError>, fits: bool) {
    match res {
        Ok(()) => assert!(fits),
        Err(RunError::OverBudget { .. }) => assert!(!fits),
        Err(e) => panic!("unexpected {e:?}"),
    }
}
fn check_parity(r: &mut Runner<TinyDevice>, plan: &Plan, fits: bool) {
    check_one(r.validate_plan(plan), fits);
    check_one(r.replan(plan), fits);
}
fn fixed_runner(budget: u64) -> Runner<TinyDevice> {
    let settings = stream_settings(16400, true);
    let mut r = Runner::new(expert_plan(Plan::fresh(), 16, 1024, 0), &settings).unwrap();
    let fixed = r.pager.as_ref().unwrap().fixed_vram_bytes();
    assert!(fixed > 64, "expected a non-empty staging ring");
    let p = r.pager.as_mut().unwrap();
    p.fit_need(r.ctx, 0, fixed + 512).unwrap();
    assert_eq!(p.vram_bytes(), fixed);
    r.base.budget = Some(budget);
    r
}
#[test]
fn validate_plan_parity() {
    let (_guard, _ctx) = lock_ctx();
    let mut r = small_runner(8192);
    assert!(r.stash_spans(&[(0, 0, 1)]).unwrap().is_some());
    let paged = expert_plan(Plan::fresh(), 8, 1024, 3584);
    check_parity(&mut r, &paged, false);
    r.clear_stash();
    check_parity(&mut r, &paged, true);
    drop(r);
    let mut slot = Slot::floats(1, 1);
    slot.buffer = 1;
    slot.form = tessera_lower::form::BF16_FORM;
    let mut tap = Plan::default();
    (tap.buffers, tap.zones, tap.weights) = (vec![64, 2], vec![0, 0], vec![loaded(0, slot)]);
    for (memory, fits) in [(4164, true), (4163, false)] {
        let mut r = small_runner(memory);
        tap_seed(&mut r);
        check_parity(&mut r, &tap, fits);
        if fits {
            assert_eq!(r.base.held.total() + r.tap_stage.alloc_bytes(), 4164);
        }
    }
    let next = expert_plan(Plan::fresh(), 16, 1024, 0);
    let probe = fixed_runner(0);
    let p = probe.pager.as_ref().unwrap();
    let rewritten = p.rewrite_layout(&next);
    let split = probe.base.held.split_var_weights(&rewritten, false);
    let sized = |w, part| p.slot_bytes(w, part);
    let reused = probe.base.held.reuse_weights(split.as_ref(), sized);
    let expanded = probe.base.held.plan_bytes(reused.as_ref(), sized);
    let pre = expanded - probe.base.held.scratch_reclaimable(reused.as_ref());
    let stage = (tessera_run::run::stage_bytes(reused.as_ref()) as u64).max(probe.base.stage);
    let fixed = pre + p.fixed_vram_bytes() + stage;
    drop(probe);
    for (budget, fits) in [(fixed, true), (fixed - 1, false)] {
        let mut r = fixed_runner(budget);
        let snap = |r: &Runner<TinyDevice>| {
            let p = r.pager.as_ref().unwrap();
            (r.base.held.total(), p.vram_bytes(), p.cached_size(next.id))
        };
        let before = snap(&r);
        check_one(r.validate_plan(&next), fits);
        assert_eq!(snap(&r), before);
        check_one(r.replan(&next), fits);
        if fits {
            assert_eq!(snap(&r).1, before.1);
            assert_eq!(r.base.held.total() + before.1, fixed);
        }
    }
}

#[test]
fn cached_swap_skips_ready() {
    use std::sync::atomic::Ordering;
    use tessera_lower::Resident;
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ResKernel;
    impl Kernel for ResKernel {
        fn name(&self) -> &'static str {
            "res"
        }
        fn source(&self) -> Source {
            OneLaunch("res").source()
        }
        fn launches(&self, _: &Step) -> Vec<Launch> {
            vec![Launch {
                args: Vec::new(),
                shape: Shape::Line(1),
            }]
        }
        fn resident(&self) -> Option<Resident> {
            Some(resident(32, 0))
        }
    }
    let (_guard, _ctx) = lanes_ctx();
    let mut e0 = lane_plan();
    e0.steps[0].kernel = KernelRef::new(ResKernel);
    let mut e2 = lane_plan();
    e2.steps[0].kernel = KernelRef::new(ResKernel);
    e2.steps[1].kernel = KernelRef::new(ResKernel);
    let e1 = lane_plan();
    let (e0, e1, e2) = (Arc::new(e0), Arc::new(e1), Arc::new(e2));
    let grid = crate::tiny_test::NoopGrid::default();
    let (opens, fail_at) = (Arc::clone(&grid.opens), Arc::clone(&grid.fail_at));
    let mut r = Runner::<TinyDevice>::new((*e0).clone(), &Settings::default()).unwrap();
    r.persist(Box::new(grid)).unwrap();
    assert_eq!(opens.load(Ordering::SeqCst), 1);
    let swap = |r: &mut Runner<TinyDevice>, e: &Arc<Plan>, want: usize| {
        r.replan_shared(Arc::clone(e)).unwrap();
        assert_eq!(opens.load(Ordering::SeqCst), want);
    };
    for _ in 0..4 {
        swap(&mut r, &e1, 1);
        swap(&mut r, &e0, 1);
    }
    // Populate cache with 2-step e2, then return to e0.
    swap(&mut r, &e2, 3);
    swap(&mut r, &e0, 4);
    // Inject failure on 2nd open during cached swap to e2.
    fail_at.store(6, Ordering::SeqCst);
    assert!(r.replan_shared(Arc::clone(&e2)).is_err() && opens.load(Ordering::SeqCst) == 6);
    // Immediate retry of e2 must reopen both steps.
    fail_at.store(0, Ordering::SeqCst);
    swap(&mut r, &e2, 8);
    // Mid-open failure on e2 invalidates grid_plan for e0 too.
    swap(&mut r, &e0, 9);
    fail_at.store(11, Ordering::SeqCst);
    assert!(r.replan_shared(Arc::clone(&e2)).is_err());
    fail_at.store(0, Ordering::SeqCst);
    swap(&mut r, &e0, 12);
}
