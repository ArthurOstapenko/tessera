use super::draft::{SpecRun, serve_tuned};
use super::intake::{Arrival, Feed};
use std::sync::mpsc;
use tessera_engine::metrics::WAITING;
use tessera_engine::{Error, Request, Settings, Sink, SpecStats};
use tessera_tasks::Job;

#[test]
fn draft_waiting_metrics() {
    struct Spy(Vec<u64>, Option<mpsc::Sender<Job>>, usize);
    impl SpecRun for Spy {
        fn generate(&mut self, _: Request, _: &mut Sink) -> Result<SpecStats, Error> {
            self.0.push(WAITING.get());
            if let Some(tx) = self.1.take() {
                tx.send(Job::new(Request::default(), Box::new(|_| true)))
                    .unwrap();
                self.0.push(WAITING.get());
            }
            if self.2 > 0 && self.0.len() >= self.2 {
                return Err(Error::Guided);
            }
            Ok(SpecStats::default())
        }
        fn settle(&mut self) -> Result<(), Error> {
            Ok(())
        }
        fn follow(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }
    let job = || Job::new(Request::default(), Box::new(|_| true));
    let feed = |rx| Feed::new(rx, Box::new(Arrival::default()));
    let peer = job();
    let ((tx, rx), mut spy) = (mpsc::channel(), Spy(Vec::new(), None, 0));
    tx.send(job()).unwrap();
    spy.1 = Some(tx);
    serve_tuned(&Settings::default(), &mut feed(rx), None, "test", &mut spy).unwrap();
    assert_eq!((spy.0, WAITING.get()), (vec![1, 2, 1], 1));
    let ((tx, rx), mut spy) = (mpsc::channel(), Spy(Vec::new(), None, 2));
    (0..3).for_each(|_| tx.send(job()).unwrap());
    drop(tx);
    assert!(serve_tuned(&Settings::default(), &mut feed(rx), None, "test", &mut spy).is_err());
    assert_eq!((spy.0, WAITING.get()), (vec![3, 2], 1));
    drop(peer);
    assert_eq!(WAITING.get(), 0);
}

#[test]
fn mtp_recipe_paged() {
    let (s, mut o) = (
        tessera_engine::testing::host_settings(),
        crate::start::Options::default(),
    );
    let d = |o: &_| super::mtp::draft_recipe((o, &s), Default::default(), &None, true);
    assert!(d(&o).kept.page().is_none());
    o.kv_stores.push("ram:,size=1M".into());
    assert!(d(&o).kept.page().is_some());
}
