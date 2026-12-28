//! Injected TP KV-restore failure tests on non-page-aligned reused prefixes.

mod common;

use common::{
    asks, collect_ids, greedy_answers, host_settings, kept_count, loopback_links, open_mtp_pair,
    open_target, req, run_each, sink, ssd_stores, tight_paged,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tessera_engine::Engine;
use tessera_engine::comm::Sockets;
use tessera_engine::kv::KvConfig;
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::{Error, Head, Hooks, Kept, Pick, Row, TapsBuf, VerifyOut};
use tessera_speculate::{BatchMtp, MtpDrafter};
use tessera_testkit::{Noise, weights};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    CopyErr,
    LoadErr,
    LoadMiss,
}

struct FaultHooks<'a> {
    inner: &'a mut Engine,
    fault: Fault,
    armed: Arc<AtomicBool>,
    hits: Arc<AtomicUsize>,
}

impl FaultHooks<'_> {
    /// Counts a hit if `on` is true while armed.
    fn trip(&self, on: bool) -> bool {
        let hit = on && self.armed.load(Ordering::SeqCst);
        if hit {
            self.hits.fetch_add(1, Ordering::SeqCst);
        }
        hit
    }
}

impl Hooks for FaultHooks<'_> {
    tessera_speculate_cases::fwd_hooks_common!(@no_copy);
    tessera_speculate_cases::fwd_hooks_common! { @m
        fn grow_kept_local(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error>;
        fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error>;
        fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error>;
        fn step_verify_rows(&mut self, rows: &[Row], picks: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn lanes(&self) -> Option<&Lanes>;
        fn min_pool_pages(&self) -> usize;
        fn max_pool_pages(&self) -> usize;
        fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error>;
        fn logits_local(&mut self, rows: &[Row], picks: &[u32], taps: bool, peek: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
        fn launch_local(&mut self, rows: &[Row], picks: &[u32], head: Head, taps: bool, peek: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
    }
    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        if self.trip(self.fault == Fault::CopyErr && !copies.is_empty()) {
            return Err(Error::RowPlace);
        }
        Hooks::copy_kept_pages(self.inner, page, copies, sparse)
    }
    fn load_kv_pages(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
    ) -> Result<usize, Error> {
        if self.trip(self.fault == Fault::LoadErr && count > 0) {
            return Err(Error::RowPlace);
        }
        if self.trip(self.fault == Fault::LoadMiss && count > 0) {
            return Ok(0);
        }
        Hooks::load_kv_pages(self.inner, pages, tokens, vram, count)
    }
}

/// One rank of the TP pair over SSD stores `kv`.
fn open_rank(
    (tk, mk): (&KvConfig, &KvConfig),
    (sums, ctl): (Sockets, Sockets),
) -> (Engine, MtpDrafter) {
    let ((paged, _, ctx), s) = (tight_paged(4, 3), host_settings());
    let graphs = common::ssd_pair(ctx);
    let links = (Box::new(sums) as _, Box::new(ctl) as _);
    open_mtp_pair(
        (graphs.0, graphs.1, ctx),
        (&paged, &s),
        (271, 277),
        Some((tk, mk)),
        links,
    )
}

fn run_fault_case(fault: Fault, tag: &str) {
    let ((_, page, ctx), settings) = (tight_paged(4, 3), host_settings());
    let (t_graph, _) = common::ssd_pair(ctx);
    let (_tmp, tk, mk) = ssd_stores(tag);
    // Seed SSD with `a`, evict RAM, retain partial `a_short`.
    let (a, b) = common::spill_prompts(page);
    let a_short = a[..page / 2].to_vec();
    let mut a_long = a.clone();
    a_long.extend_from_slice(&[9, 13, 17]);
    let t_w = weights(&t_graph, &mut Noise(271));
    let expected = greedy_answers(
        &mut open_target(&t_graph, &t_w, ctx, &settings),
        &[(a_long.clone(), 6)],
    );
    let (armed, hits) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicUsize::new(0)),
    );
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tk_f, mk_f) = (tk.clone(), mk.clone());
    let (armed_f, hits_f) = (Arc::clone(&armed), Arc::clone(&hits));
    let clean = |l: Option<&Lanes>| l.is_some_and(|l| l.pending().is_empty());
    let follower = std::thread::spawn(move || -> (Result<(), Error>, bool, bool) {
        let (mut te, mut dr) = open_rank((&tk_f, &mk_f), (s1, c1));
        let res = {
            let mut w = FaultHooks {
                inner: &mut te,
                fault,
                armed: armed_f,
                hits: hits_f,
            };
            let mut fb = BatchMtp::new(&mut w, &mut dr, 2)
                .unwrap()
                .with_prefill_chunk(page + 3);
            fb.reuse();
            fb.follow()
        };
        (res, clean(te.lanes()), clean(dr.lanes()))
    });
    let (mut target, mut drafter) = open_rank((&tk, &mk), (s0, c0));
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 3);
    batch.reuse();
    run_each(&mut batch, asks(&[(&a, 4), (&b, 4), (&a_short, 4)]));
    armed.store(true, Ordering::SeqCst);
    let (s, rx) = sink();
    batch.submit(req(&a_long, 6), s);
    let lead_res = (|| {
        while batch.step()? {}
        Ok::<_, Error>(())
    })();
    drop(batch);
    if lead_res.is_ok() {
        target.dismiss().unwrap();
    }
    let (t_clean, d_clean) = (clean(target.lanes()), clean(drafter.lanes()));
    let (follow_res, ft_clean, fd_clean) = follower.join().unwrap();
    assert!(hits.load(Ordering::SeqCst) >= 1, "{tag}: fault not hit");
    match fault {
        Fault::CopyErr | Fault::LoadErr => {
            assert!(
                lead_res.is_err() && follow_res.is_err(),
                "{tag}: must abort"
            );
            assert!(
                t_clean && d_clean && ft_clean && fd_clean,
                "{tag}: lanes dirty"
            );
        }
        Fault::LoadMiss => {
            lead_res.unwrap();
            follow_res.unwrap();
            let evs: Vec<_> = rx.try_iter().collect();
            assert_eq!(
                (kept_count(&evs), collect_ids(&evs)),
                (page / 2 - 1, expected[0].clone())
            );
        }
    }
}

#[test]
fn restore_faults() {
    run_fault_case(Fault::CopyErr, "mtp-copy-err");
    run_fault_case(Fault::LoadErr, "mtp-load-err");
    run_fault_case(Fault::LoadMiss, "mtp-load-miss");
}
