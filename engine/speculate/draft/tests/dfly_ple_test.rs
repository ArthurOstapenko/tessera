//! DFly Engram PLE prefill hinting and decode warming parity.
use tessera_engine::{Engine, PleStore, Recipe, testing as t};
use tessera_engine_hooks::{Error, Head, Hooks, Lanes, Row, TapsBuf};
use tessera_models::hy4::Config;
use tessera_speculate::DflySpeculate;
use tessera_speculate_cases::testing::{run_all, tp_dfly_edge as de, tp_kv_grow as kv};
use tessera_speculate_draft::DflyDrafter;
use tessera_speculate_flash::BatchDfly;
struct PleSpy<'a> {
    inner: &'a mut Engine,
    seen: (Vec<usize>, usize),
}
impl Hooks for PleSpy<'_> {
    tessera_speculate_cases::fwd_hooks_common!();
    tessera_speculate_cases::fwd_hooks_common! { @m
        fn lanes(&self) -> Option<&Lanes>; fn vocab(&self) -> Option<usize>;
        fn knob(&self, k: &str, n: &str) -> Option<usize>; fn state_period(&self) -> usize;
        fn copy_state_local(&mut self, s: u32, n: u32, w: bool) -> Result<bool, Error>; fn restore_state_local(&mut self, a: u32, b: u32, c: u32) -> Result<bool, Error>;
        fn clear_state_snaps_local(&mut self, s: u32, k: &[u32]); fn seed_ple_local(&mut self, s: u32, p: &[u32]);
        fn launch_local(&mut self, r: &[Row], p: &[u32], h: Head, t: bool, k: bool) -> Result<(Vec<u32>, Option<TapsBuf>), Error>; fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error>;
    }
    fn warm_ple(&mut self, r: Vec<Row>) {
        assert!(r.iter().all(|x| x.position < 32));
        (self.seen.0.push(r.len()), self.inner.warm_ple(r)).1
    }
    fn hint_ple_linear(&mut self, r: Vec<Row>) {
        (self.seen.1 += 1, Hooks::hint_ple_linear(self.inner, r)).1
    }
    fn hint_ple_discard(&mut self, r: Vec<Row>) {
        (self.seen.1 += 1, Hooks::hint_ple_discard(self.inner, r)).1
    }
}
/// Solo and batched DFly overlap Engram PLE hints and warms.
#[test]
fn dfly_ple_overlap() {
    let dir = tessera_testkit::Scratch::new("dfly-ple");
    let (mut cfg, mut e) = (
        Config::hy4_small(),
        Config::hy4_flash(2, 16).engram.unwrap(),
    );
    (e.layers, e.heads, e.head_dim) = (vec![0, 1], 4, 4);
    cfg.engram = Some(e);
    let ple = t::engram_tables(&dir, 2);
    let (pg, tg, dg, dc) = kv::dfly_pair(cfg, (32, 32), (2048, 2));
    let (set, rec) = (t::host_settings(), Recipe::default());
    let (pair, p0, p1) = ((32, dc.mask_token, 7, 19), kv::ramp(12, 1), kv::ramp(10, 2));
    let mut base = t::open_on(pg, None, (32, &rec, &set), (7, false));
    base.set_ple(PleStore::open(ple.clone()).unwrap());
    let [w0, w1] = [&p0, &p1].map(|p| t::gen_ids(&mut base, t::req(p, 10)));
    let spy = |inner| PleSpy {
        inner,
        seen: (vec![], 0),
    };
    let open = |g, r: &Recipe| -> (Engine, DflyDrafter) {
        let (mut e, d) = de::dfly_open_pair(g, pair, (r, &set));
        e.set_ple(PleStore::open(ple.clone()).unwrap());
        (e, d)
    };
    let (mut te, mut dr) = open((tg.clone(), dg.clone()), &rec);
    let mut s = spy(&mut te);
    let mut sp = DflySpeculate::new(&mut s, &mut dr)
        .unwrap()
        .with_prefill_chunk(4);
    assert_eq!(de::dfly_solo_ids(&mut sp, &p0, 10), w0);
    assert!(s.seen.1 >= 2 && s.seen.0.contains(&1) && s.seen.0.iter().any(|&n| n > 1));
    let (mut bte, mut bdr) = open((tg, dg), &kv::paged_recipe());
    let mut bs = spy(&mut bte);
    let mut b = BatchDfly::new(&mut bs, &mut bdr)
        .unwrap()
        .with_prefill_chunk(4);
    let g = run_all(&mut b, vec![t::req(&p0, 10), t::req(&p1, 10)]);
    let g2 = run_all(&mut b, vec![t::req(&p0, 10)]);
    assert!(b.reuse() && t::collect_ids(&g[0]) == w0 && t::collect_ids(&g[1]) == w1);
    assert!(t::collect_ids(&g2[0]) == w0 && bs.seen.1 > 0);
    assert!(bs.seen.0.iter().any(|&n| n <= 2) && bs.seen.0.iter().any(|&n| n > 2));
}
