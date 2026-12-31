//! Collective KV resize protocol edge-case tests.
use super::ranks;
use super::target_spec;
use super::tp_kv_grow::{
    CollectiveKvHooks, DflyTp, ResizeGate, dflash_pair, dflash_rank, dfly_graphs, done_sink,
    greedy, kv_ranks, mtp_rank, over_budget, paged_recipe, ramp, ranked_dflash, run_dfly_tp,
};
use crate::testing::{ids_of, run_all};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;
use tessera_engine::kv::{Aged, Error as KvError, PageCopy};
use tessera_engine::testing::{host_settings, image, req, two_place};
use tessera_engine::{Engine, Graph, Recipe};
use tessera_engine_hooks::{
    Allowed, CoalesceCfg, CoalesceCuts, CoalesceLeader, Edit, Error, Head, Hooks, Kept, Lanes,
    Pick, Row, TapsBuf, VerifyOut, pick_waiting, sample::Sampler,
};
use tessera_lower::Slot;
use tessera_models::{dflash, mla, mtp};
use tessera_run::{Error as RunError, Profile, Run};
use tessera_speculate::round::admit_kept_queue;
use tessera_speculate::{
    BatchCore, BatchMtp, CostModel, Drafter, DualSelector, KeptPeer, ModeTokens, MtpDrafter,
    SpecLen, check_ranked_pool, dual_grow_kv_pool, dual_shrink_pool, finish_admit_grow,
    grow_admit_pool,
};
use tessera_speculate_flash::BatchDFlash;
type ResizeFn = Box<dyn FnMut(usize) -> Result<usize, Error> + Send>;
struct Link(Sender<usize>, Receiver<usize>);
fn pair_links() -> [Link; 2] {
    let ((tx0, rx1), (tx1, rx0)) = (channel(), channel());
    [Link(tx0, rx0), Link(tx1, rx1)]
}
struct StubHooks {
    rank: Option<u32>,
    link: Link,
    lanes: Option<Lanes>,
    min: usize,
    max: usize,
    on_resize: Option<ResizeFn>,
}
macro_rules! stub_todo {
    ($($sig:tt)*) => { $($sig)* { unimplemented!() } };
}
macro_rules! stub_fns {
    ($(fn $name:ident(&$self:ident $(, $a:ident: $t:ty)*) -> $r:ty => $body:expr;)*) => {
        $(fn $name(&$self $(, $a: $t)*) -> $r { $body })*
    };
}
impl Hooks for StubHooks {
    stub_fns! {
        fn context(&self) -> usize => 64;
        fn slots(&self) -> usize => 2;
        fn words(&self) -> Option<usize> => None;
        fn edits_fit(&self, _n: usize) -> bool => false;
        fn stateful(&self) -> bool => false;
        fn tap_width(&self) -> Option<usize> => None;
        fn draft_taps(&self) -> Result<usize, Error> => Err(Error::Taps);
        fn rank(&self) -> Option<u32> => self.rank;
        fn lanes(&self) -> Option<&Lanes> => self.lanes.as_ref();
        fn min_pool_pages(&self) -> usize => self.min;
        fn max_pool_pages(&self) -> usize => self.max;
    }
    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }
    fn resize_kv_pool(&mut self, target: usize) -> Result<usize, Error> {
        let got = match &mut self.on_resize {
            Some(f) => f(target)?,
            None => target.clamp(self.min, self.max),
        };
        if let Some(l) = &mut self.lanes {
            l.set_pool(got);
        }
        Ok(got)
    }
    fn sync_min(&mut self, v: usize) -> Result<usize, Error> {
        self.link.0.send(v).map_err(|_| Error::Wire)?;
        let other = self
            .link
            .1
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| Error::Wire)?;
        Ok(v.min(other))
    }
    stub_todo!(fn runner(&self) -> &dyn Run);
    stub_todo!(fn copy_from(&mut self, _: Slot, _: usize, _: u64, _: usize) -> Result<(), Error>);
    stub_todo!(fn edited(&self, _: &[&Allowed], _: &[&[Edit]]) -> Result<Head, Error>);
    stub_todo!(fn settle(&mut self) -> Result<(), Error>);
    stub_todo!(fn told(&mut self, _: &[u8]) -> Result<Option<Vec<u8>>, Error>);
    stub_todo!(fn take_held(&mut self) -> Option<Profile>);
    stub_todo!(fn sync(&mut self, _: bool, _: u32) -> Result<bool, Error>);
    stub_todo!(fn commit(&mut self, _: usize) -> Result<(), Error>);
    stub_todo!(fn grow_kept_local(&mut self, _: &mut Kept, _: &[Row]) -> Result<(), Error>);
    stub_todo!(fn copy_kept_pages(&mut self, _: usize, _: &[PageCopy], _: Option<bool>) -> Result<(), Error>);
    stub_todo!(fn restore_kv(&mut self, _: Option<&mut Kept>, _: u32, _: &[u32], _: usize, _: bool) -> Result<usize, Error>);
    stub_todo!(fn spill_kv(&mut self, _: Option<&Kept>, _: u32, _: &[u32], _: bool));
    stub_todo!(fn fill_local(&mut self, _: &[Row]) -> Result<(), Error>);
    stub_todo!(fn step_taps_only(&mut self, _: &[Row]) -> Result<TapsBuf, Error>);
    stub_todo!(fn step_verify_rows(&mut self, _: &[Row], _: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>);
    stub_todo!(fn prefill_pick(&mut self, _: &[Row], _: &mut Sampler) -> Result<(u32, TapsBuf), Error>);
    stub_todo!(fn logits_local(&mut self, _: &[Row], _: &[u32], _: bool, _: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>);
    stub_todo!(fn launch_local(&mut self, _: &[Row], _: &[u32], _: Head, _: bool, _: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>);
}
struct StubPeer {
    lanes: Lanes,
    min: usize,
    max: usize,
    on_resize: Option<ResizeFn>,
}
impl KeptPeer for StubPeer {
    stub_fns! {
        fn peer_lanes(&self) -> Option<&Lanes> => Some(&self.lanes);
        fn peer_min_pages(&self) -> usize => self.min;
        fn peer_max_pages(&self) -> usize => self.max;
    }
    fn peer_lanes_mut(&mut self) -> Option<&mut Lanes> {
        Some(&mut self.lanes)
    }
    fn peer_resize(&mut self, target: usize) -> Result<usize, Error> {
        let got = match &mut self.on_resize {
            Some(f) => f(target)?,
            None => target.clamp(self.min, self.max),
        };
        self.lanes.set_pool(got);
        Ok(got)
    }
    fn peer_copy_pages(&mut self, _: usize, _: &[PageCopy]) -> Result<(), Error> {
        Ok(())
    }
}
fn two_ranks<T: Send + 'static>(run: impl Fn(u32, Link) -> T + Send + Sync + 'static) -> (T, T) {
    let [l0, l1] = pair_links();
    let run = std::sync::Arc::new(run);
    let r1 = std::sync::Arc::clone(&run);
    let f = std::thread::spawn(move || r1(1, l1));
    (run(0, l0), f.join().unwrap())
}
fn hooks(rank: u32, link: Link, lanes: Lanes, on_resize: Option<ResizeFn>) -> StubHooks {
    StubHooks {
        rank: Some(rank),
        link,
        lanes: Some(lanes),
        min: 1,
        max: 8,
        on_resize,
    }
}
/// Mixed paged/split layouts agree before branching without deadlock.
pub fn tp_mixed_layout() {
    let (a, b) = two_ranks(|rank, link| {
        let l = match rank {
            0 => Lanes::new(16, 8, 2, 4),
            _ => Lanes::new_split(16, 8, 2, 4, 2),
        };
        let mut h = hooks(rank, link, l, None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let g = dual_grow_kv_pool(&mut c, &mut (), 6, true).unwrap();
        let req = finish_admit_grow(&mut c, &mut (), 6, true);
        dual_shrink_pool(&mut c, &mut ()).unwrap();
        (g, matches!(req, Err(Error::Kept(KvError::NoRoom(_)))))
    });
    assert_eq!((a, b), ((false, true), (false, true)));
}
/// Peer capacity failure rolls back target and fatal errors propagate.
pub fn tp_peer_rollback() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 1), None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 1),
            min: 1,
            max: 8,
            on_resize: (rank == 1).then(|| Box::new(|_| Err(over_budget(1))) as ResizeFn),
        };
        let cap = dual_grow_kv_pool(&mut c, &mut p, 3, true).unwrap();
        let after_cap = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        p.on_resize = (rank == 1).then(|| Box::new(|_| Err(Error::Wire)) as ResizeFn);
        let fatal = dual_grow_kv_pool(&mut c, &mut p, 3, true);
        let after_fatal = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        (cap, after_cap, fatal.is_err(), after_fatal)
    });
    assert_eq!(a, (false, (1, 1), true, (1, 1)));
    assert_eq!(b, (false, (1, 1), true, (1, 1)));
}
/// Failed rollback fails closed with `Inconsistent` on all ranks.
pub fn tp_rollback_inconsistent() {
    let (a, b) = two_ranks(|rank, link| {
        let on_t = (rank == 1).then(|| {
            Box::new(|t: usize| if t == 4 { Err(over_budget(1)) } else { Ok(t) }) as ResizeFn
        });
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 4), on_t);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 4),
            min: 1,
            max: 8,
            on_resize: (rank == 1).then(|| Box::new(|_| Err(over_budget(1))) as ResizeFn),
        };
        matches!(
            dual_shrink_pool(&mut c, &mut p),
            Err(Error::Run(tessera_run::Error::Inconsistent))
        )
    });
    assert_eq!((a, b), (true, true));
}
/// Heterogeneous peer minima share one floor so later growth succeeds.
pub fn tp_peer_min_shrink() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(rank, link, Lanes::new(16, 8, 2, 4), None);
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let mut p = StubPeer {
            lanes: Lanes::new(16, 8, 2, 4),
            min: if rank == 0 { 1 } else { 2 },
            max: 8,
            on_resize: None,
        };
        dual_shrink_pool(&mut c, &mut p).unwrap();
        let shrunk = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        assert!(finish_admit_grow(&mut c, &mut p, 2, true).unwrap());
        let g2 = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        assert!(finish_admit_grow(&mut c, &mut p, 3, true).unwrap());
        let g3 = (c.target.lanes().unwrap().pages(), p.lanes.pages());
        (shrunk, g2, g3)
    });
    assert_eq!((a, b), (((1, 2), (2, 2), (4, 4)), ((1, 2), (2, 2), (4, 4))));
}
/// Open check rejects mismatched layouts and starting pool sizes.
pub fn tp_open_pool_mismatch() {
    let (a, b) = two_ranks(|rank, link| {
        let mut h = hooks(
            rank,
            link,
            match rank {
                0 => Lanes::new(16, 8, 2, 1),
                _ => Lanes::new_split(16, 8, 2, 1, 2),
            },
            None,
        );
        let base = [2, 64, 2, 0, 0, 0, 0, 2, 64, 4, 3, 0, 32, 0, 0, 0, 0, 0];
        let split_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(Lanes::new(16, 8, 2, 1));
        let p_diff = StubPeer {
            lanes: Lanes::new(16, 8, 2, if rank == 0 { 1 } else { 2 }),
            min: 1,
            max: 8,
            on_resize: None,
        };
        let pages_err = matches!(
            check_ranked_pool(&mut h, &p_diff, base, Ok(())),
            Err(Error::Rows)
        );
        let p_same = StubPeer {
            lanes: Lanes::new(16, 8, 2, 1),
            min: 1,
            max: 8,
            on_resize: None,
        };
        let mut ok = split_err && pages_err;
        for (idx, v0, v1) in [
            (0, 2, (1usize << 32) + 2),
            (1, 64, 32),
            (2, 4, 1),
            (7, 1, 2),
            (10, 3, 2),
            (11, 0, 17),
            (12, 0, 32),
        ] {
            let mut alt = base;
            alt[idx] = if rank == 0 { v0 } else { v1 };
            ok &= matches!(
                check_ranked_pool(&mut h, &p_same, alt, Ok(())),
                Err(Error::Rows)
            );
        }
        ok && check_ranked_pool(&mut h, &p_same, base, Ok(())).is_ok()
    });
    assert_eq!((a, b), (true, true));
}
/// Unranked idle OOM returns `NoRoom` while busy returns `Ok(false)`.
pub fn tp_unranked_required_cap() {
    let [link, _] = pair_links();
    let mut h = StubHooks {
        rank: None,
        link,
        lanes: Some(Lanes::new(16, 8, 2, 1)),
        min: 1,
        max: 8,
        on_resize: Some(Box::new(|_| Err(over_budget(1)))),
    };
    let mut c = BatchCore::new(&mut h, 2, 64, true);
    assert!(!grow_admit_pool(&mut c, &mut (), 3, false).unwrap());
    assert!(matches!(
        grow_admit_pool(&mut c, &mut (), 3, true),
        Err(Error::Kept(KvError::NoRoom(_)))
    ));
}
/// Admission pre-grows before evicting retained runs and falls back cleanly.
pub fn tp_admit_pregrow() {
    let (ns, f0, f1) = (Default::default(), vec![1u32; 144], vec![2u32; 144]);
    let mut hit0 = f0.clone();
    hit0.push(3);
    for exact in [false, true] {
        let mut k = Kept::paged(4, 1024, 16, 16);
        let a0 = k.admit_scoped(&f0, 0, (exact, 0), ns).unwrap();
        k.grow(a0.slot, 144).unwrap();
        match exact {
            true => k.finish_exact_snaps(a0.slot, f0.clone(), vec![(144, 4)], 144),
            false => k.finish(a0.slot, f0.clone()),
        }
        assert_eq!(k.grow_needed_for_admit(144), Some(18));
        assert_eq!(k.admit_grow(&hit0, 144, (exact, 0), ns), None);
        assert_eq!(k.admit_grow(&f1, 143, (exact, 0), ns), Some((18, 0)));
        assert_eq!(
            k.admit_grow(&vec![2u32; 288], 0, (exact, 0), ns),
            Some((27, 18))
        );
        assert_eq!(k.grow_target(18, 16, 200), None);
        let (_, target) = k.grow_target(18, 64, 200).unwrap();
        k.expand(target);
        let a1 = k.admit_scoped(&f1, 143, (exact, 0), ns).unwrap();
        k.grow(a1.slot, 144).unwrap();
        assert_eq!(k.totals().pool.kept_runs, 1);
        assert_eq!(
            k.admit_scoped(&hit0, 144, (exact, 0), ns).unwrap().skip,
            144
        );
    }
    let mut solo = Kept::paged(1, 1024, 16, 16);
    let s0 = solo.admit_scoped(&f0, 0, (true, 0), ns).unwrap();
    solo.grow(s0.slot, 144).unwrap();
    solo.finish_exact_snaps(s0.slot, f0, vec![(144, 4)], 144);
    assert_eq!(solo.admit_grow(&f1, 143, (true, 0), ns), None);
    let (p0, p1) = (vec![1u32; 24], vec![2u32; 24]);
    let run = |max: usize, on_resize: Option<ResizeFn>, prompt: Vec<u32>| {
        let [link, _] = pair_links();
        let mut h = StubHooks {
            rank: None,
            link,
            lanes: Some(Lanes::new(8, 8, 2, 4)),
            min: 4,
            max,
            on_resize,
        };
        let mut c = BatchCore::new(&mut h, 2, 64, true);
        c.pool = [200, 100];
        let k = c.kept.as_mut().unwrap();
        let (s0, _) = k.admit(&p0, 0).unwrap();
        k.grow(s0, p0.len()).unwrap();
        k.finish(s0, p0.clone());
        c.waiting.push_back((req(&prompt, 1), Box::new(|_| true)));
        admit_kept_queue(&mut c, &mut (), false, true).map(|adm| {
            let k = c.kept.as_mut().unwrap();
            k.grow(adm[0].slot, prompt.len()).unwrap();
            (k.pool_pages(), k.totals().pool.kept_runs)
        })
    };
    assert_eq!(run(8, None, p1.clone()).unwrap(), (8, 1));
    assert_eq!(run(4, None, p1.clone()).unwrap(), (4, 0));
    let oom = Some(Box::new(|_| Err(over_budget(1))) as ResizeFn);
    assert_eq!(run(8, oom, p1).unwrap(), (4, 0));
    let mid = Some(Box::new(|t| if t > 8 { Err(over_budget(t)) } else { Ok(t) }) as ResizeFn);
    assert_eq!(run(16, mid, vec![2u32; 56]).unwrap(), (8, 0));
    assert!(matches!(
        run(4, None, vec![2u32; 40]),
        Err(Error::Kept(KvError::NoRoom(_)))
    ));
    let (g, w) = tessera_engine::testing::toy_decoder(4, 4096, 41);
    let mut shape = tessera_engine::Knobs::default();
    shape.parse("kv:initial_rows=1024").unwrap();
    shape.parse("kv:grow_percent=101").unwrap();
    let rec = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(4096),
        shape,
        ..Recipe::default()
    };
    let (b0, b1) = (vec![1u32; 1024], vec![2u32; 1088]);
    let bytes_at = |pages: usize, prompt: &[u32]| {
        let mut e = tessera_engine::testing::open_engine(&g, &w, 4096, &rec, &Default::default());
        tessera_engine::testing::set_pool_pages(&mut e, pages, 64);
        let mut b = tessera_engine::Batch::new(&mut e, Box::new(tessera_engine::Fair));
        b.budget(16);
        let evs = tessera_engine::testing::answer(&mut b, req(prompt, 2));
        assert_eq!(tessera_engine::testing::collect_ids(&evs).len(), 2);
        e.bytes()
    };
    let (hard_b, soft_b) = (bytes_at(18, &b1), bytes_at(33, &[1]));
    assert!(soft_b > hard_b, "{soft_b} <= {hard_b}");
    let cfg = tessera_engine::Settings {
        memory: tessera_engine::Memory::Bytes(hard_b),
        ..Default::default()
    };
    let mut eng = tessera_engine::testing::open_engine(&g, &w, 4096, &rec, &cfg);
    let mut batch = tessera_engine::Batch::new(&mut eng, Box::new(tessera_engine::Fair));
    batch.budget(16);
    batch.reuse();
    let e0 = tessera_engine::testing::answer(&mut batch, req(&b0, 1));
    assert_eq!(tessera_engine::testing::collect_ids(&e0).len(), 1);
    let e1 = tessera_engine::testing::answer(&mut batch, req(&b1, 2));
    assert_eq!(tessera_engine::testing::collect_ids(&e1).len(), 2, "{e1:?}");
    assert_eq!(batch.totals().unwrap().pool.size, 1152);
}
/// Verifies shared-retained miss, live-fork, and multi-queue pre-grow paths.
pub fn tp_admit_pregrow_edges() {
    let ns = Default::default();
    // Shared retained pages get zero eviction credit.
    let shared_exact = || {
        let mut k = Kept::paged(4, 1024, 16, 16);
        let old = vec![1u32; 144];
        let a = k.admit_exact_snap(&old, 0).unwrap();
        k.grow(a.slot, 144).unwrap();
        let mut slots = vec![a.slot];
        for _ in 0..3 {
            let b = k.fork_live_exact(a.slot, 144, Some(4), 144).unwrap();
            slots.push(b.slot);
        }
        for slot in slots {
            k.finish_exact_snaps(slot, old.clone(), vec![(144, 4)], 144);
        }
        k
    };
    let mut k = shared_exact();
    let miss = vec![2u32; 144];
    assert_eq!(k.admit_grow(&miss, 143, (true, 0), ns), Some((18, 0)));
    let (_, target) = k.grow_target(18, 64, 100).unwrap();
    k.expand(target);
    let a = k.admit_exact_snap(&miss, 143).unwrap();
    k.grow(a.slot, 144).unwrap();
    assert_eq!(k.totals().pool.kept_runs, 3);
    // Exclusive solo replacement still skips growth.
    let mut solo = Kept::paged(1, 1024, 16, 16);
    let old = vec![1u32; 144];
    let s0 = solo.admit_exact_snap(&old, 0).unwrap();
    solo.grow(s0.slot, 144).unwrap();
    solo.finish_exact_snaps(s0.slot, old, vec![(144, 4)], 144);
    assert_eq!(solo.admit_grow(&miss, 143, (true, 0), ns), None);

    // Live forks pre-grow before committing, with ceiling fallbacks.
    let live_fork = |expand_first: bool, grow_ok: bool| {
        let mut k = Kept::paged(4, 256, 8, 16);
        let cold = vec![9u32; 64];
        let (c, _) = k.admit(&cold, 0).unwrap();
        k.grow(c, 64).unwrap();
        k.finish(c, cold);
        let lead = vec![1u32; 48];
        let a = k.admit_exact_snap(&lead, 0).unwrap();
        k.grow(a.slot, 48).unwrap();
        let mut foll = lead.clone();
        foll.extend([2u32; 32]);
        if expand_first {
            k.expand(10);
        }
        let q = std::collections::VecDeque::from([(req(&foll, 1), ())]);
        let mut free = Vec::new();
        let mut cuts = CoalesceCuts::new(4, |_, n| (n == "min_prefix").then_some(16));
        let l = CoalesceLeader::of(a.slot, &lead, (48, 48, 48), None, ns).fixed();
        let cfg = CoalesceCfg::batch(true, false, false);
        let (p0, plan0) = pick_waiting(
            (Some(&mut k), &mut free, &q, 0),
            &[l],
            &mut cuts,
            cfg,
            true,
            |_, _| true,
        );
        let (_, ad, _) = match p0 {
            Some(picked) => {
                assert!(expand_first && plan0 == (0, 0));
                picked
            }
            None => {
                assert_eq!(plan0, (10, 0));
                if grow_ok {
                    k.expand(plan0.0);
                }
                let (p1, _) = pick_waiting(
                    (Some(&mut k), &mut free, &q, 0),
                    &[l],
                    &mut cuts,
                    cfg.with_pregrow(false),
                    true,
                    |_, _| true,
                );
                p1.expect("live fork adopts on retry")
            }
        };
        assert_eq!(ad.skip, 32);
        k.grow(ad.slot, 80).unwrap();
        (k.pool_pages(), k.totals().pool.kept_runs)
    };
    assert_eq!(live_fork(false, true), (10, 1));
    assert_eq!(live_fork(true, true), (10, 1));
    assert_eq!(live_fork(false, false), (8, 0));

    // Multi-request queue pre-grows before committing, with split/cap controls.
    let (g, w) = tessera_engine::testing::toy_decoder(4, 8192, 41);
    let rec = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(16384),
        ..Default::default()
    };
    let queued = |split: bool, max_pages: usize| {
        let mut e = tessera_engine::testing::open_engine(&g, &w, 8192, &rec, &Default::default());
        tessera_engine::testing::set_pool_pages(&mut e, 128, max_pages);
        let mut c = BatchCore::new(&mut e, 4, 8192, true);
        c.pool = [100, 100];
        let k = c.kept.as_mut().unwrap();
        let cold = vec![9u32; 4096];
        let (s, _) = k.admit(&cold, 0).unwrap();
        k.grow(s, cold.len()).unwrap();
        k.finish(s, cold);
        c.waiting
            .push_back((req(&vec![1u32; 1024], 1), Box::new(|_| true)));
        if !split {
            c.waiting
                .push_back((req(&vec![2u32; 4096], 1), Box::new(|_| true)));
        }
        let mut ads = admit_kept_queue(&mut c, &mut (), false, true).unwrap();
        if split {
            c.waiting
                .push_back((req(&vec![2u32; 4096], 1), Box::new(|_| true)));
            ads.extend(admit_kept_queue(&mut c, &mut (), true, true).unwrap());
        }
        assert_eq!(ads.len(), 2);
        let k = c.kept.as_mut().unwrap();
        for a in &ads {
            k.grow(a.slot, a.request.tokens.len()).unwrap();
        }
        (k.pool_pages(), k.totals().pool.kept_runs)
    };
    assert_eq!(queued(false, 256), (144, 1));
    assert_eq!(queued(true, 256), (144, 1));
    assert_eq!(queued(false, 128), (128, 0));

    // OOM fallback on multi-request queue with default headroom.
    let [link, _] = pair_links();
    let mut h = StubHooks {
        rank: None,
        link,
        lanes: Some(Lanes::new(64, 64, 4, 128)),
        min: 128,
        max: 256,
        on_resize: Some(Box::new(|_| Err(over_budget(1)))),
    };
    let mut c = BatchCore::new(&mut h, 4, 8192, true);
    c.pool = [100, 100];
    let k = c.kept.as_mut().unwrap();
    let (s, _) = k.admit(&vec![9u32; 4096], 0).unwrap();
    k.grow(s, 4096).unwrap();
    k.finish(s, vec![9u32; 4096]);
    c.waiting
        .push_back((req(&vec![1u32; 1024], 1), Box::new(|_| true)));
    c.waiting
        .push_back((req(&vec![2u32; 4096], 1), Box::new(|_| true)));
    let ads = admit_kept_queue(&mut c, &mut (), false, true).unwrap();
    assert_eq!(ads.len(), 2);
    let k = c.kept.as_mut().unwrap();
    for a in &ads {
        k.grow(a.slot, a.request.tokens.len()).unwrap();
    }
    assert_eq!((k.pool_pages(), k.totals().pool.kept_runs), (128, 0));

    // Ranked multi-request queue with grow, ceiling, and OOM fallback.
    let (tg, dg) = dflash_pair();
    let mut recipe = paged_recipe();
    recipe.shape.parse("spec:headroom_rows=0").unwrap();
    recipe.shape.parse("kv:grow_percent=101").unwrap();
    let settings = host_settings();
    let opts = (&recipe, &Recipe::default(), &settings);
    let (cold, p0, p1) = (ramp(12, 3), ramp(6, 1), ramp(12, 2));
    let want = greedy(&tg, 197, &settings, [req(&p0, 2), req(&p1, 2)]);
    for mode in [0u8, 1, 2] {
        let ((got, l_rs), (f_res, f_rs)) = kv_ranks(
            |_, s, c| dflash_rank((&tg, &dg), (197, Some(199)), opts, (s, c)),
            (2, true),
            |h, dr| {
                if mode == 1 {
                    h.max_pages = 2;
                } else if mode == 2 {
                    h.fail_over = Some(2);
                }
                let knob = h.knobs();
                let mut b = BatchDFlash::new(h, dr).unwrap().with_knobs(knob);
                assert!(b.reuse());
                let _ = run_all(&mut b, vec![req(&cold, 1)]);
                let out = ids_of(&run_all(&mut b, vec![req(&p0, 2), req(&p1, 2)]));
                let mut cold_hit = cold.clone();
                cold_hit.push(1);
                let hit = run_all(&mut b, vec![req(&cold_hit, 1)])[0]
                    .iter()
                    .any(|ev| matches!(ev, tessera_engine::Event::Kept(n) if *n >= cold.len()));
                (out, hit)
            },
            |h, dr| {
                if mode == 1 {
                    h.max_pages = 2;
                } else if mode == 2 {
                    h.fail_over = Some(2);
                }
                let mut b = BatchDFlash::new(h, dr).unwrap();
                assert!(b.reuse());
                b.follow()
            },
        );
        assert!(f_res.is_ok(), "mode={mode}: {f_res:?}");
        assert_eq!(got.0, want, "mode={mode}");
        assert_eq!(l_rs, f_rs, "mode={mode}");
        if mode == 0 {
            assert!(l_rs.iter().any(|&p| p >= 3), "mode=0 resizes={l_rs:?}");
            assert!(got.1, "mode=0 must preserve retained cold prefix");
        } else {
            assert!(l_rs.is_empty(), "mode={mode} should stay capped/fallback");
            assert!(!got.1, "mode={mode} should have evicted cold prefix");
        }
    }
}
fn split_tiered(kv: usize, host: usize) -> Lanes {
    let mut l = Lanes::new_split(16, 8, 2, kv, 8);
    if host > 0 {
        l.enable_tier(host, Box::new(Aged::default()));
    }
    l
}
/// Open check distinguishes split-only, split+tiered, and physical capacities.
pub fn tp_open_tier_mismatch() {
    let (a, b) = two_ranks(|rank, link| {
        let kv = if rank == 0 { 4 } else { 1 };
        let mut h = hooks(rank, link, split_tiered(kv, 8), None);
        assert_eq!(h.lanes.as_ref().unwrap().pages(), 8);
        let base = [2, 64, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let vram_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(4, if rank == 0 { 0 } else { 4 }));
        let mode_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(2, if rank == 0 { 8 } else { 10 }));
        assert_eq!(h.lanes.as_ref().unwrap().pages(), 8);
        let host_err = matches!(
            check_ranked_pool(&mut h, &(), base, Ok(())),
            Err(Error::Rows)
        );
        h.lanes = Some(split_tiered(2, 8));
        let same_ok = check_ranked_pool(&mut h, &(), base, Ok(())).is_ok();
        (vram_err, mode_err, host_err, same_ok)
    });
    assert_eq!((a, b), ((true, true, true, true), (true, true, true, true)));
}
enum Midrun {
    None,
    Tokens(ModeTokens),
    MaxK(usize),
}
fn run_dflash_spec_case(
    (tg, dg): (&Graph, &Graph),
    (prompt, want): (&[u32], &[u32]),
    (lead_sl, fol_sl): (SpecLen, SpecLen),
    (lead_toks, fol_toks): (ModeTokens, ModeTokens),
    midrun: Midrun,
) -> SpecLen {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let opts = (&recipe, &Recipe::default(), &settings);
    let snap = |b: &BatchDFlash<'_>| {
        let a = &b.cfg.adaptive;
        let l = &b.cfg.spec_len;
        let cost = a.step_cost(4).to_bits();
        (
            a.tokens().clone(),
            *l.timing(),
            l.clone(),
            a.cost_observations(),
            cost,
        )
    };
    let (((got, l_snap), l_rs), ((f_res, f_snap), f_rs)) = kv_ranks(
        |_, s, c| dflash_rank((tg, dg), (197, Some(199)), opts, (s, c)),
        (1, true),
        |h, dr| {
            let mut b = BatchDFlash::new(h, dr)
                .unwrap()
                .with_spec_len(lead_sl)
                .with_mode_tokens(lead_toks);
            if !matches!(midrun, Midrun::None) {
                b.submit(req(prompt, 4), Box::new(|_| true));
                while b.step().unwrap() {}
                b = match midrun {
                    Midrun::None => b,
                    Midrun::Tokens(t) => b.with_mode_tokens(t),
                    Midrun::MaxK(k) => {
                        b.with_knobs(move |c, n| (c == "spec" && n == "max_k").then_some(k))
                    }
                };
            }
            let got = ids_of(&run_all(&mut b, vec![req(prompt, 6)])).remove(0);
            (got, snap(&b))
        },
        |h, dr| {
            let mut b = BatchDFlash::new(h, dr)
                .unwrap()
                .with_spec_len(fol_sl)
                .with_mode_tokens(fol_toks);
            (b.follow(), snap(&b))
        },
    );
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
    assert_eq!(l_snap.0, f_snap.0);
    assert_eq!(l_snap.2, f_snap.2);
    assert_eq!((l_snap.3, l_snap.4), (f_snap.3, f_snap.4));
    let (mut l_timing, mut f_timing) = (l_snap.1, f_snap.1);
    assert_eq!(l_timing, f_timing);
    // Count-1 wire parity: next identical sample must transition identically.
    assert_eq!(
        l_timing.observe_verify(2, 10.0),
        f_timing.observe_verify(2, 10.0)
    );
    assert_eq!(l_timing, f_timing);
    l_snap.2
}
/// First Step syncs SpecLen, timing, and ModeTokens across ranks.
pub fn tp_dflash_spec_boundary() {
    let (tg, dg) = dflash_pair();
    let settings = host_settings();
    let prompt: Vec<u32> = (0..14).map(|i| ((i * 5) % 11) + 1).collect();
    let want = greedy(&tg, 197, &settings, [req(&prompt, 6)]).remove(0);
    let at = ((&tg, &dg), (&prompt[..], &want[..]));
    let plain = || (ModeTokens::default(), ModeTokens::default());
    run_dflash_spec_case(
        at.0,
        at.1,
        (SpecLen::fixed(1), SpecLen::fixed(3)),
        plain(),
        Midrun::None,
    );
    let mut warm = SpecLen::adaptive(3, CostModel::dflash());
    for (rows, ms) in [(2, 10.0), (3, 100.0), (4, 100.0)] {
        warm.observe_verify(rows, ms);
        warm.observe_verify(rows, ms);
    }
    let cold = SpecLen::adaptive(3, CostModel::dflash());
    let mut toks = ModeTokens {
        tool_open: vec![3],
        tool_close: vec![4],
        ..Default::default()
    };
    toks.backticks.insert(5, "```".to_owned());
    let lead_toks = (toks.clone(), ModeTokens::default());
    run_dflash_spec_case(at.0, at.1, (warm, cold.clone()), lead_toks, Midrun::None);
    // Single count-1 observation stays synced after wire round-trip.
    let mut single = SpecLen::adaptive(3, CostModel::dflash());
    single.observe_verify(2, 10.0);
    run_dflash_spec_case(at.0, at.1, (single, cold.clone()), plain(), Midrun::None);
    // Mid-run mode tokens reset adaptive state on both ranks.
    run_dflash_spec_case(
        at.0,
        at.1,
        (cold.clone(), cold),
        plain(),
        Midrun::Tokens(toks),
    );
    // Mid-run with_knobs resyncs fixed max_k from 3 to 1.
    let fixed = (SpecLen::fixed(3), SpecLen::fixed(3));
    let tuned = run_dflash_spec_case(at.0, at.1, fixed, plain(), Midrun::MaxK(1));
    assert_eq!(tuned.max_k(), 1);
    // Open rejects mismatched stage_cap, causal, and d2t on both ranks.
    let (recipe, gate) = (paged_recipe(), ResizeGate::new());
    let opts = (&recipe, &Recipe::default(), &settings);
    let (d2t_a, d2t_b): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (0..32).rev().collect());
    let rows = |res: Result<BatchDFlash<'_>, Error>| matches!(res, Err(Error::Rows));
    let (lead, fol) = ranks(
        |_, s, c| dflash_rank((&tg, &dg), (197, None), opts, (s, c)),
        |(te, dr)| {
            assert!(matches!(dr.set_d2t(vec![0, 1, 2, 3]), Err(Error::Rows)));
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            dr.set_stage_cap(0);
            let e1 = rows(BatchDFlash::new(&mut h, dr));
            dr.set_stage_cap(32);
            dr.set_causal(true);
            let e2 = rows(BatchDFlash::new(&mut h, dr));
            dr.set_causal(false);
            dr.set_d2t(d2t_a.clone()).unwrap();
            let e3 = rows(BatchDFlash::new(&mut h, dr));
            let mut b = BatchDFlash::new(&mut h, dr).unwrap();
            let (got, cb) = done_sink();
            let mut r = req(&[1, 2], 4);
            r.min_tokens = 1;
            b.submit(r, cb);
            assert_eq!((got.lock().unwrap().1, b.busy()), (false, true));
            [e1, e2, e3, true]
        },
        |(te, dr)| {
            let mut h = CollectiveKvHooks::new(te, 1, Some(Arc::clone(&gate)));
            dr.set_stage_cap(32);
            let e1 = rows(BatchDFlash::new(&mut h, dr));
            dr.set_causal(false);
            let e2 = rows(BatchDFlash::new(&mut h, dr));
            dr.set_d2t(d2t_b.clone()).unwrap();
            let e3 = rows(BatchDFlash::new(&mut h, dr));
            dr.set_d2t(d2t_a.clone()).unwrap();
            [e1, e2, e3, BatchDFlash::new(&mut h, dr).is_ok()]
        },
    );
    assert_eq!((lead, fol), ([true; 4], [true; 4]));
}
/// MTP paused re-admission uses rank 0's broadcast headroom policy.
pub fn tp_mtp_paused_headroom() {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (3, 64);
    mc.stack.taps = vec![mtp::tap_layer(&mc)];
    let tg = mla::stepper::<mla::Moe>(&mc);
    let dg = mtp::stepper::<mla::Moe>(&mtp::config(&mc, false));
    let (p_a, p_b, p_c) = (ramp(14, 1), ramp(14, 2), ramp(28, 3));
    let asks = || [req(&p_a, 24), req(&p_b, 4), req(&p_c, 6)];
    let (recipe, settings) = (paged_recipe(), host_settings());
    let want = greedy(&tg, 211, &settings, asks());
    let open = |_, s, c| {
        let (te, mut dr) = mtp_rank((&tg, &dg), (211, 223), (&recipe, &settings), (s, c));
        dr.lanes_mut().unwrap().set_pool(4);
        (te, dr)
    };
    let (((got, l_dig, paused_and_resumed), _), ((f_res, f_dig), _)) = kv_ranks(
        open,
        (4, true),
        |h, dr| {
            h.max_pages = 4;
            let mut b = BatchMtp::new(h, dr, 2).unwrap().with_admit_headroom(0);
            let outs = asks().map(|ask| {
                let (out, cb) = done_sink();
                b.submit(ask, cb);
                out
            });
            let (mut saw_pause, mut resumed_busy) = (false, false);
            while b.step().unwrap() {
                let live = outs.iter().filter(|o| !o.lock().unwrap().1).count();
                let kept = b.core.kept.as_ref().unwrap();
                let seated = (0..3).filter(|&s| kept.pages(s).is_some()).count();
                if b.core.waiting.is_empty() && seated < live {
                    saw_pause = true;
                }
                if saw_pause && !outs[0].lock().unwrap().1 && seated == live && live >= 2 {
                    resumed_busy = true;
                }
            }
            (
                outs.map(|o| o.lock().unwrap().0.clone()),
                b.digest(),
                saw_pause && resumed_busy,
            )
        },
        |h, dr| {
            h.max_pages = 4;
            let mut b = BatchMtp::new(h, dr, 2).unwrap();
            (b.follow(), b.digest())
        },
    );
    assert!(f_res.is_ok(), "{f_res:?}");
    assert!(paused_and_resumed, "expected busy paused re-admission");
    assert_eq!(want, got);
    assert_eq!(l_dig, f_dig);
}
pub(super) fn dual_graphs(seqs: u64, df_slots: u64, ctx: u64) -> (Graph, Graph, Graph) {
    let mut tc = mla::Config::deepseek_small();
    (tc.stack.max_seqs, tc.stack.max_context) = (seqs, ctx);
    let spec = target_spec(tc.stack.vocab, tc.stack.hidden, tc.stack.layers, false);
    let dc = dflash::Config::toy(&spec, 4, 0, df_slots, ctx);
    tc.stack.taps = dc
        .tap_layers()
        .into_iter()
        .chain([mtp::tap_layer(&tc)])
        .collect();
    (
        mla::stepper::<mla::Moe>(&tc),
        dflash::stepper::<()>(&dc),
        mtp::stepper::<mla::Moe>(&mtp::config(&tc, false)),
    )
}
type Dual = (Engine, Drafter, MtpDrafter);
fn check_dual_open_tp(
    (seqs, df_slots): (u64, u64),
    sel0: DualSelector,
    sel1: DualSelector,
    want_ok: bool,
) {
    let (recipe, settings) = (paged_recipe(), host_settings());
    let (tg, dg, mg) = dual_graphs(seqs, df_slots, 64);
    let rs = (&recipe, &settings);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let [ts, ms] = Drafter::share_transport(ts);
        let t = Engine::open_ranked(tg.clone(), 64, rs, two_place(false), ts, Box::new(c)).unwrap();
        let d = ranked_dflash(&dg, None, (&Recipe::default(), &settings), ds);
        let m = MtpDrafter::open_ranked(mg.clone(), 64, rs, two_place(false), ms).unwrap();
        (t, d, m)
    };
    let check = |(t, d, m): &mut Dual, sel| {
        let res = BatchMtp::new_dual(t, d, m, 2, sel);
        if want_ok {
            res.is_ok()
        } else {
            matches!(res, Err(Error::Rows))
        }
    };
    let res = ranks(open, |x| check(x, sel0), |x| check(x, sel1));
    assert_eq!(res, (true, true));
}
/// Dual open checks DualSelector parity and partial DFlash slots.
pub fn tp_dual_selector_slots() {
    let s1 = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2));
    let s3 = DualSelector::new(SpecLen::fixed(3), SpecLen::fixed(2));
    check_dual_open_tp((2, 2), s1.clone(), s3, false);
    check_dual_open_tp((2, 2), s1.clone(), s1, true);
    let s2 = DualSelector::new(SpecLen::fixed(2), SpecLen::fixed(2));
    check_dual_open_tp((4, 2), s2.clone(), s2.clone(), false);
    check_dual_open_tp((4, 1), s2.clone(), s2, true);
    let d_lo = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2)).with_dwell(2);
    let d_hi = d_lo.clone().with_dwell((1usize << 32) + 2);
    check_dual_open_tp((2, 2), d_lo, d_hi, false);
}
fn check_dfly_step_err(lead_reuse: bool, fol_reuse: bool, drift: bool) {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let tp = DflyTp {
        reuse: [lead_reuse, fol_reuse],
        drift,
        ..DflyTp::default()
    };
    let (r0, _, _, r1, _, _) = run_dfly_tp((&tg, &dg, dcfg.mask_token), tp, |b| {
        b.submit(req(&[1, 2, 3, 4], 2), Box::new(|_| true));
        b.step().map(drop)
    });
    for e in [r0, r1] {
        let want = if drift {
            matches!(e, Err(Error::Run(RunError::OutputsDisagree)))
        } else {
            matches!(e, Err(Error::Rows))
        };
        assert!(want, "{e:?}");
    }
}
/// Ranked DFly rejects asymmetric reuse and hash drift lockstep.
pub fn tp_dfly_reuse_mismatch() {
    check_dfly_step_err(true, false, false);
    check_dfly_step_err(false, true, false);
    check_dfly_step_err(true, true, true);
}
/// Ranked DFly replays visual prompts without stale text-prefix reuse.
pub fn tp_dfly_visual_replay() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let prompt = ramp(12, 1);
    let vis = image(2, [2, 2], vec![0.25; 4 * dcfg.hidden as usize]);
    let mut vreq = req(&prompt, 4);
    vreq.visual = Some(vis.clone());
    let want = greedy(&tg, 7, &host_settings(), [vreq]);
    let tp = DflyTp {
        reuse: [true; 2],
        ..DflyTp::default()
    };
    let (got, l_rs, _, f_res, f_rs, _) = run_dfly_tp((&tg, &dg, dcfg.mask_token), tp, |b| {
        run_all(b, vec![req(&prompt, 4)]);
        let mut vr = req(&prompt, 4);
        vr.visual = Some(vis.clone());
        ids_of(&run_all(b, vec![vr]))
    });
    assert!(f_res.is_ok(), "{f_res:?}");
    assert_eq!(got, want);
    assert_eq!(l_rs, f_rs);
}
