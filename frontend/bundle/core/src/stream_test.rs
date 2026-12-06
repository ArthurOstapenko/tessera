use crate::{Failure, Pager, Stream, Weights, stream::Loaded, stream::each_parallel};
use std::sync::{Arc, atomic::AtomicU8, atomic::Ordering::Relaxed};
use tessera_engine::progress::{Event, Progress, Report, State};
use tessera_engine::{Weight, WeightShare, form::BF16_FORM};
struct Dummy;
impl Stream for Dummy {
    fn stream(
        &self,
        _: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        (0..6u8).try_for_each(|i| take(i.into(), Weight::Packed(BF16_FORM, vec![i; 8])))
    }
}
struct Log(AtomicU8);
impl Report for Log {
    fn report(&self, e: &Event) {
        let w = u8::from(e.state == State::Done && e.name.as_ref() == "weights" && e.done == 6);
        let r = u8::from(e.state == State::Done && e.name.as_ref() == "read");
        self.0.fetch_or(w | (r << 1), Relaxed);
    }
}
#[test]
fn parallel_order_and_pager() {
    let mk = |v| Ok(Loaded::from_weight(Weight::Packed(BF16_FORM, vec![v; 4])));
    let mut got = Vec::new();
    let take = |i, w: Loaded| {
        got.push((i, w.into_weight()));
        Ok(())
    };
    each_parallel(8, 4, |i| mk(i as u8), take).unwrap();
    assert!(got.len() == 8 && got.into_iter().enumerate().all(|(i, (a, w))| a == i && matches!(w, Weight::Packed(_, b) if b == [i as u8; 4])));
    let fail = |i| if i == 3 { Err("boom".into()) } else { mk(0) };
    assert!(each_parallel(8, 4, fail, |_, _| Ok(())).is_err());
    let log = Arc::new(Log(AtomicU8::new(0)));
    let progress = Progress::new(log.clone());
    let weights = Weights::Streamed(Box::new(Dummy));
    let (mut paged, ms) = (Vec::new(), std::time::Duration::from_millis(50));
    std::thread::scope(|s| {
        let mut p = Pager::spawn(s, &weights, vec![None; 6], &progress, 6).unwrap();
        let mut push = |i, _: &Weight| -> Result<(), Failure> {
            paged.push(i);
            Ok(())
        };
        let _ = p.step_idle(ms, &mut push);
        p.drain_all(&mut push).unwrap();
        assert!(p.is_done());
    });
    assert_eq!((paged, log.0.load(Relaxed)), (vec![0, 1, 2, 3, 4, 5], 3));
}
