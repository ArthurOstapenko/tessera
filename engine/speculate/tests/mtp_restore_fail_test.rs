//! Injected TP KV-restore failure tests on non-page-aligned reused prefixes.

mod common;

use common::{
    collect_ids, float_weights, greedy_answers, host_settings, kept_count, loopback_links, mla_cfg,
    open_target, req, two_place,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tessera_engine::{Engine, Recipe};
use tessera_engine_hooks::lanes::Lanes;
use tessera_engine_hooks::sample::Sampler;
use tessera_engine_hooks::{
    Allowed, Edit, Error, Head, Hooks, Kept, Pick, Row, Rules, TapsBuf, VerifyOut, VisualPrompt,
};
use tessera_graph::Graph;
use tessera_lower::Slot;
use tessera_models::{mla, mtp};
use tessera_run::{Profile, Run};
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter};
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

macro_rules! fwd_hooks {
    () => {};
    (fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty; $($rest:tt)*) => {
        fn $name(&self $(, $arg: $ty)*) -> $ret { Hooks::$name(self.inner $(, $arg)*) }
        fwd_hooks!($($rest)*);
    };
    (fn $name:ident(&mut self $(, $arg:ident: $ty:ty)*) -> $ret:ty; $($rest:tt)*) => {
        fn $name(&mut self $(, $arg: $ty)*) -> $ret { Hooks::$name(self.inner $(, $arg)*) }
        fwd_hooks!($($rest)*);
    };
}

impl Hooks for FaultHooks<'_> {
    fwd_hooks! {
        fn context(&self) -> usize;
        fn slots(&self) -> usize;
        fn words(&self) -> Option<usize>;
        fn edits_fit(&self, n: usize) -> bool;
        fn stateful(&self) -> bool;
        fn tap_width(&self) -> Option<usize>;
        fn draft_taps(&self) -> Result<usize, Error>;
        fn draft_vocab_cap(&self) -> Option<usize>;
        fn rank(&self) -> Option<u32>;
        fn lanes(&self) -> Option<&Lanes>;
        fn lanes_mut(&mut self) -> Option<&mut Lanes>;
        fn min_pool_pages(&self) -> usize;
        fn max_pool_pages(&self) -> usize;
        fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error>;
        fn runner(&self) -> &dyn Run;
        fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error>;
        fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error>;
        fn settle(&mut self) -> Result<(), Error>;
        fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error>;
        fn set_slot_visual(&mut self, slot: u32, visual: Option<VisualPrompt>) -> ();
        fn set_slot_visual_local(&mut self, slot: u32, visual: Option<VisualPrompt>) -> ();
        fn take_slot_visual_local(&mut self, slot: u32) -> Option<VisualPrompt>;
        fn clear_slot_visual_local(&mut self, slot: u32) -> ();
        fn has_slot_visual(&self, slot: u32) -> bool;
        fn slot_visual_cut(&self, slot: u32, len: usize) -> usize;
        fn take_held(&mut self) -> Option<Profile>;
        fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error>;
        fn commit(&mut self, rows: usize) -> Result<(), Error>;
        fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error>;
        fn restore_kv(&mut self, kept: Option<&mut Kept>, slot: u32, tokens: &[u32], skip: usize, lead: bool) -> Result<usize, Error>;
        fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) -> ();
        fn sync_min(&mut self, value: usize) -> Result<usize, Error>;
        fn kv_prefix_local(&self, tokens: &[u32], skip: usize) -> Option<(usize, usize)>;
        fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error>;
        fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error>;
        fn step_verify_rows(&mut self, rows: &[Row], picks: &[Pick]) -> Result<(VerifyOut, TapsBuf), Error>;
        fn prefill_pick(&mut self, rows: &[Row], sampler: &mut Sampler) -> Result<(u32, TapsBuf), Error>;
        fn logits_local(&mut self, rows: &[Row], picks: &[u32], taps: bool, peek: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
        fn launch_local(&mut self, rows: &[Row], picks: &[u32], head: Head, taps: bool, peek: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>;
        fn pick_last(&mut self, rows: &[Row], rules: &Rules, taps: bool) -> Result<(u32, Option<TapsBuf>), Error>;
    }
    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        if self.fault == Fault::CopyErr && self.armed.load(Ordering::SeqCst) && !copies.is_empty() {
            self.hits.fetch_add(1, Ordering::SeqCst);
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
        if self.armed.load(Ordering::SeqCst) && count > 0 {
            if self.fault == Fault::LoadErr {
                self.hits.fetch_add(1, Ordering::SeqCst);
                return Err(Error::RowPlace);
            }
            if self.fault == Fault::LoadMiss {
                self.hits.fetch_add(1, Ordering::SeqCst);
                return Ok(0);
            }
        }
        Hooks::load_kv_pages(self.inner, pages, tokens, vram, count)
    }
}

fn open_pair(
    (tg, mg, ctx): (Graph, Graph, usize),
    (r, s): (&Recipe, &tessera_lower::Settings),
    (tk, mk): (&tessera_kv::KvConfig, &tessera_kv::KvConfig),
    sum: Box<dyn tessera_engine::comm::Transport>,
    ctl: Box<dyn tessera_engine::comm::Transport>,
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sum);
    let (tw, mw) = (float_weights(&tg, 271), float_weights(&mg, 277));
    let mut te = Engine::open_ranked(tg, ctx, (r, s), two_place(true), ts, ctl).unwrap();
    te.load(&tw).unwrap();
    te.set_kv_store(tk).unwrap();
    let mut dr = MtpDrafter::open_ranked(mg, ctx, (r, s), two_place(true), ms).unwrap();
    dr.load(&mw).unwrap();
    dr.set_kv_store(mk).unwrap();
    (te, dr)
}

fn run_fault_case(fault: Fault, tag: &str) {
    let (mut paged, settings) = (Recipe::default(), host_settings());
    paged.share_kept(1);
    let page = paged.kept.page().expect("paged layout");
    paged.share_kept(page * 4);
    let ctx = page * 3;
    let mut t_cfg = mla_cfg(true, 512);
    (
        t_cfg.stack.vocab,
        t_cfg.stack.max_seqs,
        t_cfg.stack.max_context,
    ) = (128, 2, ctx as u64);
    let (t_graph, m_graph) = (
        mla::stepper::<mla::Moe>(&t_cfg),
        mtp::stepper::<mla::Moe>(&mtp::config(&t_cfg, true)),
    );
    let tmp = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mk_cfg = |sub: &str| {
        let spec = format!(
            "ssd:{},size=64M,persist=off,keep=all",
            tmp.join(sub).display()
        );
        tessera_kv::KvConfig::parse_all(&[spec], None).unwrap()
    };
    let (tk, mk) = (mk_cfg("target"), mk_cfg("mtp"));
    // Seed SSD with `a`, evict RAM, retain partial `a_short`.
    let a: Vec<u32> = (0..(page * 2 + 3) as u32)
        .map(|i| (i * 5 + 1) % 64)
        .collect();
    let b: Vec<u32> = (0..(page * 2 + 5) as u32)
        .map(|i| (i * 11 + 65) % 128)
        .collect();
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
    let (tg_f, mg_f, r_f, s_f, tk_f, mk_f) = (
        t_graph.clone(),
        m_graph.clone(),
        paged.clone(),
        settings.clone(),
        tk.clone(),
        mk.clone(),
    );
    let (armed_f, hits_f) = (Arc::clone(&armed), Arc::clone(&hits));
    let clean = |l: Option<&Lanes>| l.is_some_and(|l| l.pending().is_empty());
    let follower = std::thread::spawn(move || -> (Result<(), Error>, bool, bool) {
        let (mut te, mut dr) = open_pair(
            (tg_f, mg_f, ctx),
            (&r_f, &s_f),
            (&tk_f, &mk_f),
            Box::new(s1),
            Box::new(c1),
        );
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
    let (mut target, mut drafter) = open_pair(
        (t_graph, m_graph, ctx),
        (&paged, &settings),
        (&tk, &mk),
        Box::new(s0),
        Box::new(c0),
    );
    let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
        .unwrap()
        .with_prefill_chunk(page + 3);
    batch.reuse();
    for (toks, max_tok) in [(&a, 4usize), (&b, 4), (&a_short, 4)] {
        let (tx, _rx) = std::sync::mpsc::channel();
        batch.submit(req(toks, max_tok), Box::new(move |e| tx.send(e).is_ok()));
        while batch.step().unwrap() {}
    }
    armed.store(true, Ordering::SeqCst);
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(req(&a_long, 6), Box::new(move |e| tx.send(e).is_ok()));
    let lead_res = loop {
        match batch.step() {
            Ok(true) => continue,
            Ok(false) => break Ok(()),
            Err(e) => break Err(e),
        }
    };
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
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn restore_copy_error() {
    run_fault_case(Fault::CopyErr, "mtp-copy-err");
}

#[test]
fn restore_load_error() {
    run_fault_case(Fault::LoadErr, "mtp-load-err");
}

#[test]
fn restore_cache_miss() {
    run_fault_case(Fault::LoadMiss, "mtp-load-miss");
}
