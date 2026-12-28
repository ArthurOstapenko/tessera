use crate::stream::{Loaded, claim_host_bytes, each_parallel_budget};
use crate::{Failure, Pager, Stream, Weights};
use std::sync::{Arc, Barrier, atomic::AtomicU8, atomic::Ordering::Relaxed};
use tessera_checkpoint::{File, Offer};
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
fn parallel_budget() {
    for (size, limit) in [(32, 2), (48, 1), (128, 1)] {
        let (full, finished, mut got) = (Barrier::new(limit + 1), AtomicU8::new(0), Vec::new());
        let estimate = |i| {
            (i == limit).then(|| full.wait());
            size
        };
        let load = |i: usize| {
            (i < limit || i > 7 - limit).then(|| full.wait());
            assert!(i < limit || finished.load(Relaxed) & (1 << (i - limit)) != 0);
            let w = Loaded(Weight::Packed(BF16_FORM, vec![i as u8; size]));
            finished.fetch_or(1 << i, Relaxed);
            Ok(w)
        };
        let take = |i, w: Loaded| {
            (i == 7 - limit).then(|| full.wait());
            assert!(matches!(w.0, Weight::Packed(_, b) if b == vec![i as u8; size]));
            got.push(i);
            Ok(())
        };
        each_parallel_budget(8, 4, 64, estimate, load, take).unwrap();
        assert_eq!(got, (0..8).collect::<Vec<_>>());
    }
    let ok = || Ok(Loaded(Weight::Packed(BF16_FORM, vec![0; 4])));
    let fail = |i| if i == 3 { Err("boom".into()) } else { ok() };
    assert!(each_parallel_budget(64, 4, 64, |_| 48, fail, |_, _| Ok(())).is_err());
}
#[test]
fn claim_sizes() {
    use tessera_engine::{Norm, decoder, shared::Swiglu};
    let g = decoder::stepper::<Norm, Swiglu>(&decoder::Config::toy(1, 8));
    let shape = &crate::testing::shape_of(&g, &g.weights[0].ty.shape);
    let dir = tessera_testkit::Scratch::new("claim_sizes");
    let path = dir.join("test.safetensors");
    let mut st = crate::testing::St::default();
    st.zeros("p", "BF16", shape).zeros("f", "F32", shape);
    st.raw("e.1", "BF16", &[2, 4], &[7; 16]);
    st.write(&path);
    let file = File::from_memory(std::fs::read(&path).unwrap()).unwrap();
    let (slices, share) = (file.slices(), Some(WeightShare::axis(0, 1, 2)));
    let map = slices.iter().map(|s| (s.name.as_str(), s)).collect();
    for name in ["p", "f"] {
        let mut c = crate::testing::claims(name, &[&[]]).pop().unwrap();
        for (rows, cut) in [(None, None), (Some((0, 3)), None), (None, share)] {
            c.rows = rows;
            let w = crate::load_claim(&g, &file, &map, &c, 0, cut).unwrap();
            assert_eq!(claim_host_bytes(&g, &map, &c, 0, cut), w.host_bytes());
        }
    }
    // Grid shares cut each expert on its inner axis.
    let mut s = WeightShare::axis(2, 2, 2);
    s.outer = Some((1, 1));
    let (e, k) = (["e.0".into(), "e.1".into()], map["e.1"].stored);
    let w = crate::parts::stacked_raw(&file, &map, k, BF16_FORM, &e, Some(vec![2, 2, 4]), Some(s));
    assert!(matches!(w.unwrap(), Weight::Packed(_, b) if b == [7; 8]));
    let span = File::open(&path).unwrap().filed("p").unwrap();
    let load = |i| match i {
        0 => Ok(Loaded(Weight::Filed(BF16_FORM, span.clone()))),
        _ => Ok(Loaded(Weight::Packed(BF16_FORM, vec![0; 64]))),
    };
    let take = |i, w: Loaded| {
        assert_eq!(w.host_bytes(), if i == 0 { 0 } else { 64 });
        Ok(())
    };
    each_parallel_budget(8, 4, 64, |_| 16, load, take).unwrap();
}
#[test]
fn pager() {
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
