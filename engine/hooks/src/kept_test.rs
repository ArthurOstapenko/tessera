use crate::Row;
use crate::kept::{FIRST_BUCKET, Kept, PROMPT_END};
use crate::lanes::Lanes;
use crate::slot_snaps_test::keep_tail;
use tessera_kv::Move;
fn row(slot: u32, pos: u32) -> Row {
    Row {
        slot,
        token: pos,
        position: pos,
    }
}
fn rows(slot: u32, at: std::ops::Range<u32>) -> Vec<Row> {
    at.map(|p| row(slot, p)).collect()
}
#[test]
fn tier_demote_reuse() {
    let (slots, context, page) = (2, 128, 16);
    let (kv_pages, idx_pages) = (4, 16);
    let mut lanes = Lanes::new_split(page, slots * (context / page), slots, kv_pages, idx_pages);
    lanes.enable_tier(idx_pages, Box::new(tessera_kv::Aged::default()));
    assert_eq!((lanes.tiered(), lanes.pages()), (true, idx_pages));
    let mut kept = Kept::paged(slots, context, lanes.pages(), page);
    let moves = std::cell::RefCell::new(Vec::new());
    let mut note = |kind, pairs: &[(u32, u32)]| {
        moves.borrow_mut().push((kind, pairs.len()));
        Ok(true)
    };
    let (s0, _) = kept.admit(&[1; 80], 0).unwrap();
    let rows0 = rows(s0, 0..80);
    kept.grow_rows_tiered(&rows0[..64], &mut lanes, &mut note)
        .unwrap();
    assert!(moves.borrow().is_empty());
    // Five pages exceed four VRAM pages, demoting older pages.
    kept.grow_rows_tiered(&rows0[64..80], &mut lanes, &mut note)
        .unwrap();
    // The tail page's reserve starts one more copy.
    assert_eq!(*moves.borrow(), [(Move::Demote, 3), (Move::Depart, 1)]);
    let kv_tbl = lanes.pending()[0].1.to_vec();
    let host_bit = 1u32 << 30;
    assert!(kv_tbl[..5].iter().any(|&e| (e & host_bit) != 0));
    assert_eq!(kv_tbl[4] & host_bit, 0, "written tail page stays in VRAM");
    // Prefix reuse keeps host pages in host RAM.
    kept.finish(s0, (0..80).collect());
    let prompt: Vec<u32> = (0..80).chain([99]).collect();
    let (s1, skip) = kept.admit(&prompt, 80).unwrap();
    assert_eq!(skip, 80);
    kept.grow_rows_tiered(&[row(s1, 80)], &mut lanes, &mut note)
        .unwrap();
    assert_eq!(moves.borrow()[2..], [(Move::Settle, 0)]);
}
#[test]
fn tail_cow_adopt() {
    let (slots, context, page, kv_pages) = (2, 64, 16, 4);
    let prompt: Vec<u32> = (0..20).chain([99]).collect();
    let mut allow = |_: Move, _: &[(u32, u32)]| Ok(true);
    let dense = slots * (context / page);
    let s_want = vec![(4, Some(true)), (4, Some(false))];
    let split = Lanes::new_split(page, dense, slots, kv_pages, 16);
    let plain = Lanes::new(page, dense, slots, kv_pages);
    for (mut lanes, idx, want) in [(split, 16, s_want), (plain, dense, vec![(4, None)])] {
        lanes.enable_tier(idx, Box::new(tessera_kv::Aged::default()));
        assert!(lanes.tiered() && lanes.split() == (want.len() == 2));
        let mut kept = Kept::paged(slots, context, lanes.pages(), page);
        let (s0, _) = kept.admit(&[1; 20], 0).unwrap();
        let grown = kept.grow_rows_tiered(&rows(s0, 0..20), &mut lanes, &mut allow);
        assert!(grown.unwrap().is_empty());
        kept.finish(s0, (0..20).collect());
        let (s1, skip) = kept.admit(&prompt, 20).unwrap();
        assert_eq!(skip, 20);
        let ops = kept.grow_rows_tiered(&[row(s1, 20)], &mut lanes, &mut allow);
        let got: Vec<_> = ops.unwrap().iter().map(|o| (o.1.rows, o.2)).collect();
        assert_eq!(got, want);
    }
    // Tight 1-slot pool adopts partial tail in place.
    let mut tight = Kept::paged(1, 32, 2, 16);
    let mut tight_lanes = Lanes::new(16, 2, 1, 2);
    let (t0, _) = tight.admit(&[1; 10], 0).unwrap();
    tight.grow_rows(&rows(t0, 0..10), &mut tight_lanes).unwrap();
    tight.finish(t0, (0..10).collect());
    let p = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50];
    let (t1, tskip) = tight.admit(&p, 10).unwrap();
    let tail_ops = tight.grow_rows(&[row(t1, 10)], &mut tight_lanes).unwrap();
    assert!(tskip == 10 && tail_ops.is_empty());
}
#[test]
fn multi_snap_prefix_adopt() {
    use crate::SnapTrack;
    let mut kept = Kept::paged(2, 64, 16, 4);
    let mut lanes = Lanes::new(4, 16, 2, 16);
    let doc: Vec<u32> = (1..=16).collect();
    let a0 = kept.admit_exact_snap(&doc, 15).unwrap();
    let rows0 = rows(a0.slot, 0..20);
    kept.grow_rows(&rows0, &mut lanes).unwrap();
    let hist = [&doc[..], &[21, 22, 23, 24]].concat();
    kept.finish_exact_snaps(a0.slot, hist, vec![(4, 0), (8, 1), (12, 2), (16, 3)], 20);
    // Diverging at 10 hits snap 1 (pos 8).
    let q2 = [&doc[..10], &[99, 98, 97]].concat();
    let a1 = kept.admit_exact_snap(&q2, q2.len() - 1).unwrap();
    assert_eq!((a1.slot, a1.skip, a1.restored), (a0.slot, 8, Some(1)));
    assert_eq!(a1.snaps, vec![(4, 0), (8, 1)]);
    // SnapTrack never clobbers pinned snap 1 across subsequent writes.
    let mut tr = SnapTrack::adopted(a1.snaps, a1.restored);
    let cid = tr.chunk_id();
    assert_ne!(cid, 1);
    tr.record(10, cid);
    let tid = tr.tail_id();
    assert_eq!(tid, 2);
    tr.record(11, tid);
    let pid = tr.prompt_id();
    assert_eq!(pid, 3);
    tr.record(13, pid);
    let h2 = [&q2[..], &[77]].concat();
    kept.grow_rows(&rows(a1.slot, 8..h2.len() as u32), &mut lanes)
        .unwrap();
    kept.finish_exact_snaps(a1.slot, h2, tr.into_snaps(), 14);
    // Query 3 diverging at 9 still hits snap 1.
    let q3 = [&doc[..9], &[88, 87]].concat();
    let a2 = kept.admit_exact_snap(&q3, q3.len() - 1).unwrap();
    assert_eq!((a2.slot, a2.skip, a2.restored), (a0.slot, 8, Some(1)));
    // Long sampled prompts keep n-64 distinct from n-1.
    let mut long = SnapTrack::default();
    let tail = long.pick_id(448, 512);
    let pen = long.pick_id(511, 512);
    assert_eq!(tail, 2);
    assert_ne!(pen, tail);
    // Landmarks stay separate from rolling chunks and fork without truncating.
    let c4 = long.pick_id(4096, 16384);
    long.record(4096, c4);
    assert!(c4 >= 4 && long.pick_id(6144, 16384) < 2);
    let mut fk = Kept::paged(2, 64, 16, 4);
    let mut fl = Lanes::new(4, 16, 2, 16);
    let p0 = fk.admit_exact_snap(&doc, 15).unwrap();
    fk.grow_rows(&rows0, &mut fl).unwrap();
    fk.finish_exact_snaps(p0.slot, doc.clone(), vec![(8, 4)], 16);
    let q = [1, 2, 3, 4, 5, 6, 7, 8, 99];
    let f1 = fk.admit_exact_snap(&q, 8).unwrap();
    assert_ne!(f1.slot, p0.slot);
    let got = (f1.source_slot, f1.skip, f1.restored);
    assert_eq!(got, (p0.slot, 8, Some(4)));
    // Sliding rings adopt in place instead of cross-slot forking.
    let mut rk = Kept::paged(2, 64, 16, 4).with_slack(16);
    let r0 = rk.admit_exact_snap(&doc, 15).unwrap().slot;
    rk.grow(r0, 16).unwrap();
    rk.finish_exact_snaps(r0, doc, vec![(8, 4), (12, 6)], 16);
    let r1 = rk.admit_exact_snap(&[50; 9], 0).unwrap().slot;
    rk.grow(r1, 9).unwrap();
    rk.finish_exact_snaps(r1, vec![50; 9], vec![], 9);
    let q: Vec<u32> = (1..=12).chain([99]).collect();
    let ra = rk.admit_exact_snap(&q, 12).unwrap();
    assert_eq!((ra.slot, ra.source_slot, ra.skip), (r0, r0, 12));
    assert_eq!((ra.restored, ra.snaps.len()), (Some(6), 2));
    assert_eq!(rk.admit_exact_snap(&[50; 10], 9).unwrap().slot, r1);
}
#[test]
fn mtp_shifted_adopt() {
    let mut k = Kept::new(2, 32).with_slack(8);
    let a = k.admit_mtp(&[1, 2, 3, 4], true, true).unwrap();
    assert_eq!(a.skip, 0);
    // Tail holds five rows plus the next token.
    k.finish_exact_snaps(a.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    let t = k.admit_mtp(&[1, 2, 3, 4, 5, 6], true, true).unwrap();
    assert_eq!((t.slot, t.skip, t.restored), (a.slot, 5, None));
    k.finish_exact_snaps(t.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    let s = k.admit_mtp(&[1, 2, 3, 4, 5, 9], true, true).unwrap();
    assert_eq!((s.skip, s.restored), (4, Some(0)));
    k.finish_exact_snaps(s.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    // Snapshot four needs token five to match.
    let m = k.admit_mtp(&[1, 2, 3, 4, 9], true, true).unwrap();
    assert_eq!((m.skip, m.restored), (0, None));
}
/// After a truncate, a slot's table names only its pages.
#[test]
fn truncate_then_grow_rewrites() {
    let mut k = Kept::paged(2, 64, 8, 16);
    let (a, _) = k.admit(&[1], 64).unwrap();
    let (b, _) = k.admit(&[2], 64).unwrap();
    let mut table = k.grow(a, 32).unwrap().0.unwrap().to_vec();
    k.truncate(a, 16).unwrap();
    k.grow(b, 32).unwrap();
    if let Some(pages) = k.grow(a, 32).unwrap().0 {
        table = pages.to_vec();
    }
    let theirs = k.pages(b).unwrap();
    let ok = table.iter().all(|p| !theirs.contains(p));
    assert!(ok, "{table:?} vs {theirs:?}");
}
/// A one-token match under shifted MTP starts at row zero.
#[test]
fn mtp_shifted_one_token() {
    let mut k = Kept::new(2, 32);
    let (slot, _) = k.admit(&[1, 2, 3], 32).unwrap();
    k.finish(slot, vec![1, 2, 3]);
    assert_eq!(k.admit_any(&[1, 9, 9], 32, (false, 1)).unwrap().skip, 0);
}
/// Host landmarks one slot keeps after `turns` growing agent turns.
fn landmarks_after(turns: u32, resend: bool) -> (usize, usize, usize) {
    use crate::SnapTrack;
    let mut kept = Kept::new(1, 1 << 20);
    // Saved position per (slot, ID), like the snapshot store.
    let mut saved = std::collections::HashMap::new();
    let mut prompt: Vec<u32> = (0..6000).map(|i| i % 50 + 1).collect();
    let mut ends = Vec::new();
    for turn in 0..turns {
        let len = prompt.len();
        ends.push(len);
        let a = kept.admit_exact_snap(&prompt, len - 1).unwrap();
        // Resends resume at the live tail, edits at prompt ends.
        assert!(turn == 0 || a.skip + if resend { 1001 } else { 1100 } == len);
        saved.retain(|&(s, id), _| s != a.slot || id < PROMPT_END || a.keep().contains(&id));
        let at = a.restored.map(|id| saved[&(a.source_slot, id)]);
        assert_eq!(at, (turn > 0 && !resend).then_some(a.skip));
        let mut track = SnapTrack::adopted(a.snaps, a.restored);
        let mut fed = a.skip;
        // Chunks of 2048 rows, cut for the near-end checkpoint.
        while fed < len {
            let cut = if fed + 64 < len { len - 64 } else { len };
            fed = (fed + 2048).min(cut);
            let id = track.pick_id(fed, len);
            assert!(fed < len || (PROMPT_END..FIRST_BUCKET).contains(&id));
            saved.insert((a.slot, id), fed);
            track.record(fed, id);
        }
        let reply: Vec<u32> = (0..100).map(|i| (i * 3 + turn) % 50 + 1).collect();
        let history = [&prompt[..], &reply[..99]].concat();
        kept.finish_exact_snaps(a.slot, history, track.into_snaps(), len + 99);
        let ids = kept.snap_ids(a.slot);
        saved.retain(|&(s, id), _| s != a.slot || id < PROMPT_END || ids.contains(&id));
        let mut next = [&prompt[..], &reply[..]].concat();
        if !resend {
            next[len] = 99;
        }
        next.extend((0..1000).map(|i| (i * 7 + turn) % 50 + 1));
        prompt = next;
    }
    // An edit right after the second-last turn's prompt end.
    let back = ends[ends.len() - 2];
    let edit = [&prompt[..back], &[99, 98]].concat();
    let a = kept.admit_exact_snap(&edit, edit.len() - 1).unwrap();
    // The edit keeps only the snapshots it resumes from.
    saved.retain(|&(_, id), _| id < PROMPT_END || a.keep().contains(&id));
    assert_eq!(a.restored.map(|id| saved[&(a.slot, id)]), Some(a.skip));
    let held = saved.keys().filter(|&&(_, id)| id >= PROMPT_END).count();
    (held, prompt.len(), back - a.skip)
}
#[test]
fn landmarks_stay_bounded() {
    for resend in [true, false] {
        let (held, len, short) = landmarks_after(20, resend);
        assert!(
            len > 24_576 && held <= 2 && short == 0,
            "resend {resend}: {held} at {len}, {short} short"
        );
    }
}
/// Tails a failed adoption drops report once their slots idle.
#[test]
fn failed_adopt_reports_gone() {
    let mut kept = Kept::paged(3, 128, 8, 16);
    let tail: Vec<u32> = (1..=40).collect();
    let mut held = [(); 2].map(|()| keep_tail(&mut kept, tail.clone(), vec![(20, 6)], 0));
    // Retained tails keep their snapshots through cleanup.
    assert_eq!(kept.take_gone(), Vec::<u32>::new());
    assert!(held.iter().all(|&s| kept.snap_ids(s) == [6]));
    let c = kept.admit_exact_snap(&[9; 128], 0).unwrap();
    kept.grow(c.slot, 128).unwrap();
    let miss = [&tail[..], &[7]].concat();
    assert!(kept.admit_exact_snap(&miss, 40).is_none());
    kept.finish(c.slot, Vec::new());
    held.sort_unstable();
    assert_eq!(kept.take_gone(), held);
    // A miss that drops a tail, then fails, reports it.
    let mut kept = Kept::paged(3, 128, 8, 16);
    let tails = [1, 2].map(|t| keep_tail(&mut kept, vec![t; 40], vec![(20, 6)], 0));
    let c = kept.admit_exact_snap(&[9; 64], 0).unwrap();
    kept.grow(c.slot, 64).unwrap();
    assert!(kept.admit_exact_snap(&[8; 128], 0).is_none());
    kept.finish(c.slot, Vec::new());
    // One tail is gone. The other keeps its ID.
    let gone = kept.take_gone();
    let live = tails.iter().find(|s| !gone.contains(s));
    let got = (gone.len(), live.map(|&s| kept.snap_ids(s)));
    assert_eq!(got, (1, Some(vec![6])));
}
#[test]
fn atomic_batch_grow() {
    use tessera_kv::Error::NoRoom;
    let mut kept = Kept::paged(2, 16, 3, 4);
    let (a, _) = kept.admit(&[1; 4], 0).unwrap();
    let (b, _) = kept.admit(&[2; 4], 0).unwrap();
    let mut lanes = vec![Vec::<u32>::new(); 2];
    let grow = |k: &mut Kept, rs: &[Row], l: &mut [Vec<u32>]| {
        k.grow_rows_with(rs, |s, p| l[s as usize] = p.to_vec())
    };
    grow(&mut kept, &[row(a, 3), row(b, 3)], &mut lanes).unwrap();
    let err = grow(&mut kept, &[row(a, 4), row(b, 4)], &mut lanes).unwrap_err();
    assert!(matches!(err, crate::Error::Kept(NoRoom(_))));
    assert_eq!(kept.pages(a).unwrap(), lanes[a as usize].as_slice());
    kept.finish(b, vec![]);
    grow(&mut kept, &[row(a, 4)], &mut lanes).unwrap();
    let pa = kept.pages(a).unwrap();
    assert!(pa.len() == 2 && pa == lanes[a as usize].as_slice());
}
#[test]
fn dynamic_kv_backends() {
    use tessera_engine_settings::{Attic, Settings};
    let r = tessera_lower::Recipe {
        kept: &tessera_codegen::kept::PAGED16,
        ..Default::default()
    };
    let (s, db) = (Settings::default(), (Some(32_768), 2048, 16_384));
    let fb = (None, 16_384, 16_384);
    let check = |b: &str, cfg: &Settings, int: bool, want| {
        let mut d = tessera_lower::Device::default();
        d.platform.backend = b.into();
        let got = crate::lanes::bounds_on(&r, 4, 65_536, &d, cfg, int);
        assert_eq!(got, want, "{b}/{int}");
    };
    for b in ["metal", "cuda", "rocm", "host"] {
        check(b, &s, true, db);
    }
    check("cuda", &s, false, db);
    let (mut attic, mut st) = (s.clone(), s.clone());
    attic.attic = Some(Attic::dispram("/tmp/a.sock".into()));
    st.weight_streaming = true;
    check("cuda", &attic, true, fb);
    check("metal", &attic, true, db);
    check("cuda", &st, false, fb);
    check("cuda", &st, true, db);
    let _full = tessera_run::sizer::sizing();
    check("cuda", &s, true, fb);
    let _boot = tessera_run::sizer::sizing().starting_pool();
    check("cuda", &s, true, db);
}

#[test]
fn kv_bounds_align() {
    use crate::lanes::{INITIAL_DYNAMIC_KV_ROWS as INIT, dynamic_kv_bounds};
    use tessera_lower::kept::{Layout, PAGED16};
    use tessera_lower::{Device, Knob, Recipe, register_knob};
    register_knob(Knob {
        kernel: "kv",
        name: "initial_rows",
        least: 1_024,
        most: usize::MAX as u64,
        default: Some(INIT as u64),
        legacy_env: None,
        names: &[],
    });
    let (p, s) = (PAGED16.page().unwrap(), Default::default());
    let (ip, k) = (INIT / p, Some("kv:initial_rows=1025"));
    for (be, alloc, rows, flag, slots, want) in [
        ("metal", None, INIT, None, 2, (None, ip, ip)),
        ("metal", None, INIT * 2, None, 4, (Some(INIT), ip, ip * 2)),
        ("metal", None, 65 * p, k, 2, (None, 65, 65)),
        ("metal", None, 128 * p, k, 4, (Some(65 * p), 65, 128)),
        ("cuda", None, INIT * 2, None, 4, (Some(INIT), ip, ip * 2)),
        ("cuda", Some(p + 1), p * 2, None, 2, (Some(p * 2), 2, 2)),
    ] {
        let (mut d, mut r) = (Device::default(), Recipe::default());
        (d.platform.backend, d.kept_alloc_rows) = (be.into(), alloc);
        (r.kept, r.kept_rows) = (&PAGED16, Some(rows));
        if let Some(f) = flag {
            r.shape.parse(f).unwrap();
        }
        assert_eq!(dynamic_kv_bounds(&r, slots, p, &d, &s), want);
    }
}

#[test]
fn steering_cache() {
    let mk = |s: f32| {
        let mut ns = tessera_kv::SteerNamespace([1; 70]);
        ns.0[66..].copy_from_slice(&s.to_le_bytes());
        ns
    };
    let (off, a, b, tok) = (Default::default(), mk(1.0), mk(1.5), [7; 4]);
    for exact in [false, true] {
        for mut k in [Kept::new(3, 8), Kept::paged(3, 8, 12, 2)] {
            for (ns, skip) in [(off, 0), (a, 0), (b, 0), (a, 4), (off, 4)] {
                let ad = k.admit_scoped(&tok, 4, (exact, 0), ns).unwrap();
                assert_eq!((ad.skip, k.can_store(ad.slot)), (skip, ns == off));
                match exact {
                    true => k.finish_exact_snaps(ad.slot, tok.to_vec(), vec![(2, 6)], 4),
                    false => k.finish(ad.slot, tok.to_vec()),
                };
            }
        }
    }
    let mut m = crate::Marks::new(4, 0, 128, 4);
    assert!(m.keep(tok.to_vec(), vec![9], true, a) && m.best(&tok, 0, b).is_none());
    assert_eq!(m.best(&tok, 0, a), Some(0));
}
