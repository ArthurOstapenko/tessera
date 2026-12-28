use super::draft::drive_tuned;
use super::generate::step_serve;
use super::intake::{Arrival, Feed};
use super::priority::{Gates, Prioritized, Priority};
use std::sync::{Arc, atomic::Ordering::Acquire, mpsc};
use std::thread;
use std::time::Duration;
use tessera_engine::testing::{float_weights, host_settings, open_engine, open_target};
use tessera_engine::{Batch, BatchMtp, Fair, LiveBatch, MtpDrafter, Norm, Recipe, qwen35 as q};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_tasks::api::{AsrStream, StreamAsr, StreamAsrConfig, StreamAsrInfo};
use tessera_tasks::{Error, Job};
use tessera_testkit::{Noise, weights};

fn send_cmd(
    tx: &mpsc::Sender<Job>,
    compute: bool,
    f: impl FnOnce(&mut dyn LiveBatch) + Send + 'static,
) {
    tx.send(Job::command(Box::new(f), compute)).unwrap();
}

/// Offline speech that reports the gate holds during its call.
struct Probe(Arc<Priority>);
impl StreamAsr for Probe {
    fn info(&self) -> StreamAsrInfo {
        unreachable!()
    }
    fn open_stream(&self, _: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        unreachable!()
    }
    fn transcribe(&self, _: &[f32], _: &StreamAsrConfig) -> Result<String, Error> {
        Ok(self.0.held.load(Acquire).to_string())
    }
}

fn step_rx(rx: mpsc::Receiver<Job>, gates: &Gates, spec: bool) -> bool {
    let mut feed = Feed::new(rx, Box::new(Arrival::default()));
    if !spec {
        let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
        let mut e = open_target(&g, &weights(&g, &mut Noise(3)), 128, &host_settings());
        let mut b = Batch::new(&mut e, Box::new(Fair));
        return step_serve(&mut b, &mut feed, &mut None, false, Some(gates)).unwrap();
    }
    let (s, r, mut c) = (host_settings(), Recipe::default(), q::small());
    (c.stack.max_seqs, c.stack.max_context) = (1, 32);
    c.stack.taps = vec![q::mtp_tap_layer(&c)];
    let (tg, mg) = (q::stepper(&c), q::mtp_stepper(&q::mtp_config(&c)));
    let (tw, mw) = (weights(&tg, &mut Noise(11)), float_weights(&mg, 13));
    let mut e = open_engine(&tg, &tw, 32, &r, &s);
    let mut d = MtpDrafter::open(mg, 32, &r, &s).unwrap();
    d.load(&mw).unwrap();
    let mut b = BatchMtp::new(&mut e, &mut d, 2).unwrap();
    drive_tuned(&mut b, &mut feed, None, Some(gates))
        .unwrap()
        .is_some()
}

#[test]
fn yield_waits_for_calls() {
    let gate = Arc::new(Priority::default());
    gate.yield_to();
    let (a, b, (done, wait)) = (gate.hold(), gate.hold(), mpsc::channel());
    let (w, h) = (gate.clone(), gate.clone());
    thread::spawn(move || (w.yield_to(), done.send(())));
    drop(b);
    assert!(wait.recv_timeout(Duration::from_millis(100)).is_err());
    drop(a);
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    // A call that panics frees the gate.
    let call = thread::spawn(move || {
        let _h = h.hold();
        panic!("call failed");
    });
    assert!(call.join().is_err() && gate.held.load(Acquire) == 0);
    // Offline transcription runs outside the gate.
    let asr = Prioritized::wrap(Arc::new(Probe(gate.clone())), gate);
    let cfg = StreamAsrConfig::default();
    assert_eq!(asr.transcribe(&[], &cfg).unwrap(), "0");
    assert_eq!(asr.transcribe_words(&[], &cfg).unwrap().0, "0");
}

#[test]
fn control_skips_gates() {
    let (ms, sec) = (Duration::from_millis(100), Duration::from_secs(10));
    for spec in [false, true] {
        let ((tx, rx), gates) = (mpsc::channel(), Arc::new(Gates::default()));
        let (out_hold, in_hold) = (gates.output.hold(), gates.input.hold());
        let ((c1, r1), (c2, r2), (c3, r3)) = (mpsc::channel(), mpsc::channel(), mpsc::channel());
        send_cmd(&tx, false, move |b| {
            let id = b.live_open().unwrap();
            b.live_close(id);
            c1.send(()).unwrap();
        });
        drop(tx);
        assert!(!step_rx(rx, &gates, spec) && r1.try_recv().is_ok());
        // Mixed batch runs control before compute yields to gates.
        let ((tx2, rx2), g2) = (mpsc::channel(), gates.clone());
        send_cmd(&tx2, true, move |b| {
            let id = b.live_open().unwrap();
            b.live_set_visual(id, &[1, 3, 5, 2], None).unwrap();
            b.live_close(id);
            c3.send(()).unwrap();
        });
        send_cmd(&tx2, false, move |_| c2.send(()).unwrap());
        drop(tx2);
        let w = thread::spawn(move || step_rx(rx2, &g2, spec));
        assert!(r2.recv_timeout(sec).is_ok() && r3.recv_timeout(ms).is_err());
        drop(out_hold);
        assert!(r3.recv_timeout(ms).is_err());
        drop(in_hold);
        assert!(r3.recv_timeout(sec).is_ok() && !w.join().unwrap());
    }
}
