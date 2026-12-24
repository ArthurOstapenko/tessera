use super::draft::drive_tuned;
use super::generate::step_serve;
use super::intake::{Arrival, Feed};
use super::priority::{Gates, Priority};
use std::sync::atomic::Ordering::Acquire;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;
use tessera_engine::testing::{float_weights, host_settings, open_engine, open_target};
use tessera_engine::{
    Batch, BatchMtp, Engine, Fair, LiveBatch, MtpDrafter, Norm, Recipe, qwen35 as q,
};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_tasks::Job;
use tessera_testkit::{Noise, weights};

fn toy_engine() -> Engine {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    open_target(&g, &weights(&g, &mut Noise(3)), 128, &host_settings())
}

fn send_cmd(
    tx: &mpsc::Sender<Job>,
    compute: bool,
    f: impl FnOnce(&mut dyn LiveBatch) + Send + 'static,
) {
    tx.send(Job::command(Box::new(f), compute)).unwrap();
}

#[test]
fn yield_waits_for_calls() {
    let gate = Arc::new(Priority::default());
    gate.yield_to();
    let (a, b, (done, wait)) = (gate.hold(), gate.hold(), mpsc::channel());
    let waiter = gate.clone();
    thread::spawn(move || {
        waiter.yield_to();
        done.send(())
    });
    drop(b);
    assert!(wait.recv_timeout(Duration::from_millis(100)).is_err());
    drop(a);
    wait.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(gate.held.load(Acquire), 0);

    // A call that panics frees the gate.
    let held = gate.clone();
    let call = thread::spawn(move || {
        let _held = held.hold();
        panic!("call failed");
    });
    assert!(call.join().is_err() && gate.held.load(Acquire) == 0);
}

fn step_rx(rx: mpsc::Receiver<Job>, gates: &Gates, spec: bool) -> bool {
    let mut feed = Feed::new(rx, Box::new(Arrival::default()));
    if !spec {
        let mut e = toy_engine();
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
    let out = drive_tuned(&mut b, &mut feed, None, Some(gates)).unwrap();
    out.is_some()
}

#[test]
fn control_skips_gates() {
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
        let (ms, sec) = (Duration::from_millis(100), Duration::from_secs(10));
        assert!(r2.recv_timeout(sec).is_ok() && r3.recv_timeout(ms).is_err());
        drop(out_hold);
        assert!(r3.recv_timeout(ms).is_err());
        drop(in_hold);
        assert!(r3.recv_timeout(sec).is_ok() && !w.join().unwrap());
    }
}
