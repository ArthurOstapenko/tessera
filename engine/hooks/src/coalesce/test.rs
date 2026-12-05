//! Unit tests for live prefix coalescing and active-slot forking.

use super::{
    CoalesceCfg, CoalesceCuts, CoalesceLeader, CoalescePlan, add_cut, coalesce_len, pick_waiting,
    plan_coalesce, take_cut, trim_slot_rows,
};
use crate::{Kept, Read, Request, Row, SnapTrack};
use std::collections::VecDeque;

#[test]
fn fork_live_prefix() {
    let mut kept = Kept::paged(4, 256, 32, 16);
    let leader = kept.admit_exact_snap(&[7; 64], 0).unwrap();
    kept.grow(leader.slot, 32).unwrap();
    let mut snaps = SnapTrack::default();
    let id = snaps.pick_or_force(32, 64, true);
    assert!(id >= 6);
    snaps.record(32, id);
    assert_eq!(snaps.best_host_snap(40), Some((32, id)));

    let f1 = kept.fork_live_exact(leader.slot, 32, Some(id), 64).unwrap();
    let f2 = kept.fork_live_exact(leader.slot, 32, Some(id), 64).unwrap();
    assert!(f1.slot != leader.slot && f2.slot != leader.slot && f1.slot != f2.slot);
    assert_eq!(
        (f1.source_slot, f1.skip, f1.restored),
        (leader.slot, 32, Some(id))
    );
    assert_eq!(
        kept.pages(f1.slot).unwrap()[..2],
        kept.pages(leader.slot).unwrap()[..2]
    );
    assert_eq!(
        kept.pages(f2.slot).unwrap()[..2],
        kept.pages(leader.slot).unwrap()[..2]
    );
    for s in [f1.slot, f2.slot, leader.slot] {
        kept.finish(s, Vec::new());
    }

    // Sliding-window ring models reject live forks.
    let mut ring = Kept::paged(4, 256, 32, 16).with_slack(64);
    let l = ring.admit_exact_snap(&[7; 64], 0).unwrap();
    ring.grow(l.slot, 32).unwrap();
    assert!(ring.fork_live_exact(l.slot, 32, Some(id), 64).is_none());
}

#[test]
fn plan_coalesce_cases() {
    let mut lt: Vec<u32> = (0..2200).map(|i| (i % 97) as u32 + 1).collect();
    let mut ft = lt.clone();
    ft[2048] = 999;

    let mut snaps = SnapTrack::default();
    let empty = SnapTrack::default();
    let id = snaps.pick_or_force(1984, 2200, true);
    snaps.record(1984, id);
    let no_cuts = CoalesceCuts::new(4, |_, _| None);

    let run = |src: &[u32], req: &[u32], fed: usize, grow: bool, s: &SnapTrack, cfg| {
        let l = CoalesceLeader {
            slot: 0,
            tokens: src,
            prompt_len: src.len(),
            fed,
            mtp_valid: fed,
            can_grow: grow,
            snaps: Some(s),
        };
        plan_coalesce(&[l], &no_cuts, req, req.len() - 1, cfg)
    };

    // Stateful drop=0 holds at 2048. Shifted drop=1 uses 1984.
    assert_eq!(
        run(&lt, &ft, 512, true, &empty, (64, 0, 0, true)),
        CoalescePlan::Hold {
            leader_idx: 0,
            target: 2048
        }
    );
    assert_eq!(
        run(&lt, &ft, 512, true, &empty, (64, 1, 0, true)),
        CoalescePlan::Hold {
            leader_idx: 0,
            target: 1984
        }
    );
    // Ready landmark forks live. Non-stateful forks without snap.
    assert_eq!(
        run(&lt, &ft, 1984, true, &snaps, (64, 1, 0, true)),
        CoalescePlan::ForkLive {
            src_slot: 0,
            skip: 1984,
            snap: Some(id)
        }
    );
    assert_eq!(
        run(&lt, &ft, 2048, true, &empty, (64, 0, 0, false)),
        CoalescePlan::ForkLive {
            src_slot: 0,
            skip: 2048,
            snap: None
        }
    );
    // Stopped leader, warm free cache, and short prompt never block.
    assert_eq!(
        run(&lt, &ft, 1024, false, &empty, (64, 0, 0, true)),
        CoalescePlan::None
    );
    assert_eq!(
        run(&lt, &ft, 512, true, &empty, (64, 0, 2048, true)),
        CoalescePlan::None
    );
    assert_eq!(
        run(&lt, &ft[..64], 512, true, &empty, (64, 0, 0, true)),
        CoalescePlan::None
    );
    // Bounded cuts cap at 2 and reuse existing cuts.
    let mut cuts = CoalesceCuts::new(2, |_, _| None);
    cuts[0] = vec![1024, 1536];
    let l = CoalesceLeader::of(0, &lt, (lt.len(), 512, 512), Some(&empty));
    let hold = |cuts: &CoalesceCuts| plan_coalesce(&[l], cuts, &ft, ft.len() - 1, (64, 0, 0, true));
    assert_eq!(
        hold(&cuts),
        CoalescePlan::Hold {
            leader_idx: 0,
            target: 1536
        }
    );
    add_cut(&mut cuts[0], 2048, 2);
    assert_eq!(cuts[0], vec![1024, 1536]);
    // `coalesce:cuts` raises the cap. `coalesce:min_prefix` skips short prompts.
    cuts.tune(|_, name| (name == "cuts").then_some(3));
    assert_eq!(
        hold(&cuts),
        CoalescePlan::Hold {
            leader_idx: 0,
            target: 2048
        }
    );
    cuts.tune(|_, name| (name == "min_prefix").then_some(ft.len()));
    assert_eq!(hold(&cuts), CoalescePlan::None);

    // Warm adoption preserves extra forced landmark cap across extensions.
    let mut s2 = SnapTrack::default();
    for pos in [1024, 1152] {
        let lid = s2.pick_or_force(pos, 1600, true);
        s2.record(pos, lid);
    }
    let inherited = SnapTrack::adopted(s2.into_snaps(), Some(6));
    assert_eq!(inherited.extra_landmarks(), 2);

    // Passed exact-tail split never masks a later coalesce cut.
    let mut rows: Vec<Row> = (1136..1200)
        .map(|p| Row {
            slot: 0,
            token: 1,
            position: p,
        })
        .collect();
    trim_slot_rows(&mut rows, 0, 1136, Some(1136), &[1168]);
    assert_eq!(rows.len(), 32);

    // Identical prompts keep trailing rows for follower.
    lt.truncate(1200);
    let dup = lt.clone();
    assert_eq!(
        run(&lt, &dup, 0, true, &empty, (64, 1, 0, true)),
        CoalescePlan::Hold {
            leader_idx: 0,
            target: 1152
        }
    );

    let mut c = Vec::new();
    add_cut(&mut c, 1984, 2);
    add_cut(&mut c, 1024, 2);
    assert_eq!(coalesce_len(&c, 512, 1024), 512);
    assert!(take_cut(&mut c, 1024) && !take_cut(&mut c, 1024));
}

#[test]
fn pick_waiting_edge_cases() {
    let base: Vec<u32> = (0..1200).map(|i| (i % 53) as u32 + 1).collect();
    let mut foll = base.clone();
    foll[1100] = 999;
    let short = vec![5u32; 16];

    // Ready live fork fits without unnecessary pool growth.
    let mut fit_kept = Kept::paged(2, 2048, 90, 16);
    let leader = fit_kept.admit_exact_snap(&base, 0).unwrap();
    fit_kept.grow(leader.slot, 1088).unwrap();
    let mut snaps = SnapTrack::default();
    let sid = snaps.pick_or_force(1088, base.len(), true);
    snaps.record(1088, sid);
    let ls = [CoalesceLeader::of(
        leader.slot,
        &base,
        (base.len(), 1088, 1088),
        Some(&snaps),
    )];
    let mut waiting = VecDeque::from([
        (
            Request {
                tokens: foll.clone(),
                ..Request::default()
            },
            (),
        ),
        (
            Request {
                tokens: short.clone(),
                ..Request::default()
            },
            (),
        ),
    ]);
    let mut free = Vec::new();
    let mut cuts = CoalesceCuts::new(4, |_, _| None);
    let cfg = CoalesceCfg::batch(true, true, true);
    let (picked, need) = pick_waiting(
        (Some(&mut fit_kept), &mut free, &waiting, 0),
        &ls,
        &mut cuts,
        cfg,
        true,
        |_, _| true,
    );
    assert_eq!(need, 0);
    let (idx, ad, _) = picked.expect("live fork fits in 90 pages without growth");
    assert_eq!((idx, ad.skip), (0, 1088));
    fit_kept.finish(ad.slot, Vec::new());

    // Ready unaffordable follower holds FIFO priority to prevent starvation.
    let (blocked, _) = pick_waiting(
        (Some(&mut fit_kept), &mut free, &waiting, 0),
        &ls,
        &mut cuts,
        CoalesceCfg::mtp(true, true, true).with_pregrow(false),
        true,
        |_, extra| extra <= 32,
    );
    assert!(blocked.is_none());

    // Capped failed admission preserves warm exact tail for later retry.
    let mut cap_kept = Kept::paged(2, 2048, 96, 16);
    let warm = cap_kept.admit_exact_snap(&base[..704], 0).unwrap();
    cap_kept.grow(warm.slot, 704).unwrap();
    cap_kept.finish_exact_snaps(warm.slot, base[..704].to_vec(), vec![(704, 6)], 704);
    let busy = cap_kept.admit_exact_snap(&vec![9u32; 768], 0).unwrap();
    waiting.pop_back();
    let (r1, need) = pick_waiting(
        (Some(&mut cap_kept), &mut free, &waiting, 0),
        &[],
        &mut cuts,
        CoalesceCfg::batch(true, true, true),
        true,
        |_, _| true,
    );
    assert!(r1.is_none() && need > 96);
    let (r2, _) = pick_waiting(
        (Some(&mut cap_kept), &mut free, &waiting, 0),
        &[],
        &mut cuts,
        CoalesceCfg::batch(true, true, true).with_pregrow(false),
        true,
        |_, _| true,
    );
    assert!(r2.is_none());
    cap_kept.finish(busy.slot, Vec::new());
    let (r3, _) = pick_waiting(
        (Some(&mut cap_kept), &mut free, &waiting, 0),
        &[],
        &mut cuts,
        CoalesceCfg::batch(true, true, true).with_pregrow(false),
        true,
        |_, _| true,
    );
    assert_eq!(r3.expect("warm exact tail preserved").1.skip, 704);

    // Ranked MTP admission ignores req.reads to match follower replay.
    let mut mtp_kept = Kept::paged(2, 2048, 256, 16);
    let w = mtp_kept.admit_mtp(&base, true, true).unwrap();
    mtp_kept.grow(w.slot, 1024).unwrap();
    mtp_kept.finish_exact_snaps(w.slot, base[..1025].to_vec(), vec![(1024, 6)], 1025);
    let q_reads = VecDeque::from([(
        Request {
            tokens: foll,
            reads: vec![Read {
                row: 0,
                ids: vec![1],
            }],
            ..Request::default()
        },
        (),
    )]);
    let (r4, _) = pick_waiting(
        (Some(&mut mtp_kept), &mut free, &q_reads, 0),
        &[],
        &mut cuts,
        CoalesceCfg::mtp(false, true, true),
        true,
        |_, _| true,
    );
    assert_eq!(r4.expect("mtp admit with reads").1.skip, 1024);
}
