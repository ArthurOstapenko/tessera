use super::*;
struct Spy<'a> {
    inner: &'a mut tessera_engine::Engine,
    n: [usize; 2],
}
impl Hooks for Spy<'_> {
    tessera_speculate_cases::fwd_hooks_common!();
    tessera_speculate_cases::fwd_hooks_common! { @m fn lanes(&self) -> Option<&tessera_engine_hooks::Lanes>; fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> Res<(Vec<f32>, usize, Option<TapsBuf>)>; fn launch_local(&mut self, r: &[Row], p: &[u32], h: tessera_engine_hooks::Head, t: bool, k: bool) -> Res<(Vec<u32>, Option<TapsBuf>)>; }
    fn hint_ple_discard(&mut self, r: Vec<Row>) {
        (self.n[0] += r.len(), Hooks::hint_ple_discard(self.inner, r)).1
    }
    fn warm_ple(&mut self, r: Vec<Row>) {
        (self.n[1] += r.len(), self.inner.warm_ple(r)).1
    }
}
#[test]
fn interleaved_ple_hint() {
    let (tg, dg) = tessera_speculate_cases::testing::tp_kv_grow::mtp_pair();
    let (r, s) = (Default::default(), tessera_engine::testing::host_settings());
    let mut te = tessera_engine::Engine::open(tg, 64, &r, &s).unwrap();
    let mut dr = tessera_speculate_draft::MtpDrafter::open(dg, 64, &r, &s).unwrap();
    te.set_ple(tessera_engine::PleStore::open(tessera_engine::testing::ple_table().1).unwrap());
    let (inner, n) = (&mut te, [0; 2]);
    let mut spy = Spy { inner, n };
    let mut b = crate::batch_spec::BatchMtp::new(&mut spy, &mut dr, 2).unwrap();
    b.core.prefill_chunk = 4;
    b.submit(tessera_engine::testing::req(&[1], 8), Box::new(|_| true));
    b.submit(tessera_engine::testing::req(&[1; 9], 4), Box::new(|_| true));
    assert!(b.step().unwrap() && !b.active.is_empty());
    b.hint_next_prefill(&[], 4, &|_, _, _, _| 0, &|_, _, _| false);
    b.warm_ple(None);
    b.prefilling[0].request.prompt_logprobs = Some(1);
    b.hint_next_prefill(&[], 4, &|_, _, _, _| 0, &|_, _, _| false);
    assert_eq!((drop(b), spy.n).1, [4, 3]);
}
