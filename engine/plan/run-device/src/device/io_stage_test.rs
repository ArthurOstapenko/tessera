use super::Runner;
use super::io_stage::{IoStage, MIN_STAGE_BYTES as M};
use super::replay_test::{OneLaunch, arm, lanes_ctx, mk_step, tap_seed};
use crate::tiny_test::{TinyDevice, graphed, make_plan, step_of};
use tessera_engine_settings::Settings;
use tessera_gpukit::device::{Device, OVERLAP_LANE};
use tessera_lower::{KernelRef, Slot};
use tessera_run::held::Held;
use tessera_run::{Drawn, Run, SampleRow, TapStageOp::Read, VerifyRow};

#[test]
fn overlap_finish_work() {
    let (_guard, ctx) = lanes_ctx();
    ctx.state().unified = true;
    let [ctl, out] = [0, 1].map(|b| Slot::floats(b, 4));
    let mut plan = make_plan(vec![16; 2], vec![mk_step(0, vec![ctl], out, None)]);
    plan.inputs = vec![ctl];
    let open = |p| Runner::<TinyDevice>::new(p, &Settings::default()).unwrap();
    let (mut t, mut d) = (open(plan.clone()), open(plan));
    tap_seed(&mut t);
    arm(ctx, 0, 0);
    let cnt = || {
        let s = ctx.state();
        (s.finishes, s.work_finishes)
    };
    let q_ov = |r: &mut Runner<TinyDevice>| {
        r.held_mut().upload_at(ctl, 0, &[11; 4]).unwrap();
        r.set_lane(OVERLAP_LANE);
        r.queue(0..1).unwrap();
        r.set_lane(0);
    };
    let tap = |r: &mut Runner<TinyDevice>| {
        let (slot, epoch, mut dst) = (0, 1, [0]);
        let op = Read {
            slot,
            epoch,
            dst: &mut dst,
        };
        r.tap_stage(op).unwrap();
        dst[0]
    };
    let row = SampleRow::new(1.0, 1.0, 0.0, 0.5, 0);
    let smp = |r: &mut Runner<TinyDevice>| r.sample_rows(out, 4, &[row]).unwrap().is_some();
    q_ov(&mut d);
    t.submit(0..1).unwrap();
    assert!(cnt() == (0, 1) && ctx.finished_ticket() == 0 && ctx.finished_work_ticket() > 0);
    assert!(tap(&mut t) == 7 && cnt() == (0, 2) && smp(&mut t) && cnt() == (0, 3));
    t.set_lane(OVERLAP_LANE);
    assert!(tap(&mut t) == 7 && smp(&mut t) && cnt() == (2, 3));
    t.set_lane(0);
    arm(ctx, 0, 0);
    q_ov(&mut d);
    assert!(d.submit(0..1).is_ok() && cnt() == (0, 1));
    d.held_mut().upload_at(ctl, 0, &[22; 4]).unwrap();
    assert!(cnt() == (1, 1) && ctx.state().observed[0] == [11; 4]);
    let (ab, w) = (Slot::floats(0, 770), Slot::floats(1, 256));
    let k = KernelRef::new(OneLaunch("cuda_dh_screen_ab"));
    let s = step_of(0, k, vec![w; 3], ab);
    let mut sr = open(make_plan(vec![3080, 1024], vec![s]));
    let vrow = [VerifyRow::new(row, u32::MAX, 0)];
    let want = Some(vec![Drawn::default()]);
    arm(ctx, 0, 0);
    for (l, c) in [(0, (0, 1)), (OVERLAP_LANE, (1, 1))] {
        sr.set_lane(l);
        assert!(sr.verify_rows(ab, 256, &vrow).unwrap() == want && cnt() == c);
    }
    sr.set_lane(0);
    ctx.state().unified = false;
    let big = Slot::floats(0, M / 4);
    let mut pr = open(make_plan(vec![M], vec![mk_step(0, vec![], big, None)]));
    pr.launching(graphed(true));
    let mut st = IoStage::new(ctx);
    let (data, mut back) = (vec![7u8; M], vec![0u8; M]);
    let spans = [(big, 0, &data[..])];
    for (l, c) in [(0, (0, 1)), (OVERLAP_LANE, (1, 0))] {
        arm(ctx, 0, 0);
        let mut sp = [(big, 0, &mut back[..])];
        let down = || st.download_spans(&pr.base.held, &mut sp, None).unwrap();
        assert!(ctx.on_lane(l, down) && cnt() == c);
    }
    assert!(st.upload_spans(&pr.base.held, &spans, None).unwrap());
    st.note_work_synced();
    assert!(!st.has_pending());
    let up_ov = |io: &mut IoStage<TinyDevice>, h: &Held| {
        arm(ctx, 0, 0);
        assert!(ctx.on_lane(OVERLAP_LANE, || io.upload_spans(h, &spans, None).unwrap()));
    };
    up_ov(&mut st, &pr.base.held);
    st.note_active_synced();
    assert!(st.has_pending() && st.drain().is_ok() && !st.has_pending() && cnt() == (1, 0));
    ctx.on_lane(OVERLAP_LANE, || {
        assert!(st.upload_spans(&pr.base.held, &spans, None).unwrap() && ctx.finish().is_ok());
        st.note_active_synced();
    });
    assert!(!st.has_pending() && cnt() == (2, 0));
    let pend = |r: &Runner<TinyDevice>| r.io_stage.borrow().has_pending();
    let drn = |r: &Runner<TinyDevice>| r.io_stage.borrow_mut().drain().is_ok();
    up_ov(&mut pr.io_stage.borrow_mut(), &pr.base.held);
    assert!(pr.run_eager((0, 0, 0), 0..1, false, false, None).is_ok() && cnt() == (0, 1));
    assert!(pend(&pr) && drn(&pr));
    for lanes in [true, false] {
        ctx.state().lanes = lanes;
        let _ = (!lanes).then(|| pr.submit(0..1).unwrap());
        let rep = ctx.state().replays;
        ctx.state().lanes = true;
        up_ov(&mut pr.io_stage.borrow_mut(), &pr.base.held);
        ctx.state().lanes = lanes;
        assert!(pr.can_record(&(0..1)) == !lanes && pr.submit(0..1).is_ok() && cnt() == (0, 1));
        assert!(pend(&pr) && ctx.state().replays == rep + usize::from(!lanes));
        assert!(drn(&pr) && cnt() == (1, 1) && !pend(&pr));
    }
}
