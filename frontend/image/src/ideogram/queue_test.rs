use super::queue::{Memory, Queue, Work};
use super::vae::{Half, Held, Lru};
use crate::http::Refused;
use std::time::Duration;

/// Past the wait, at warm-up then measured rates: 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10), 0);
    queue.warmed(Duration::from_secs(6), 5.0);
    let work = Work {
        dit: 5.0,
        prompts: 1,
        bytes: Memory::default(),
    };
    let first = queue.admit(work).unwrap();
    let second = queue.admit(work).unwrap();
    // Late jobs retry when the work before them fits.
    let late = crate::http::failure(&second.waited(Duration::from_secs(11)).err().unwrap());
    assert_eq!(late.headers, [("Retry-After", "1".to_string())]);
    let busy = crate::http::failure(&queue.admit(work).err().unwrap());
    assert_eq!(busy.headers, [("Retry-After", "2".to_string())]);
    first.ran(Duration::from_secs(10), Duration::from_secs(8));
    let busy = queue.admit(work).err().unwrap();
    assert!(busy.to_string().contains("about 24 s"), "{busy}");
    assert!(queue.admit(Work::default()).is_ok());
    drop((first, second));
    assert!(queue.admit(work).is_ok());
}

/// A cache entry of a fixed size.
struct Bytes(u64);

impl Held for Bytes {
    fn held_bytes(&self) -> u64 {
        self.0
    }
}

/// Caches fill free memory but give way to admitted work.
#[test]
fn caches_yield() {
    let queue = Queue::new(Duration::ZERO, 10);
    let free = |lru: &Lru<Bytes, Bytes>| 60 - lru.bytes() - lru.packed_bytes();
    let mut lru = Lru::new(true);
    let mut job = Work::default();
    job.bytes.worker = 5;
    let first = queue.admit_with(job, || free(&lru)).unwrap();
    first.started();
    let open = |lru: &mut Lru<Bytes, Bytes>, w| {
        let budget = lru.budget((Some(free(lru)), 10), (free(lru), 10 + queue.queued()));
        let pack = |p: &mut Option<Bytes>| {
            p.get_or_insert(Bytes(2));
            Ok(Bytes(12))
        };
        lru.get((Half::Decoder, 1, w), budget, pack).unwrap();
        queue.cache(lru.bytes() + lru.packed_bytes());
    };
    (1..5).for_each(|w| open(&mut lru, w));
    let _second = queue.admit_with(job, || free(&lru)).unwrap();
    // Device growth waits: `Device::admit` refuses it past capacity.
    for (worker, device, code) in [(55, 0, 429), (61, 0, 400), (5, 70, 429)] {
        (job.bytes.worker, job.bytes.device) = (worker, device);
        let refused = queue.admit_with(job, || 10).err().unwrap();
        assert_eq!(refused.downcast_ref::<Refused>().unwrap().status, code);
    }
    // An idle server cannot wait for room: 507.
    let idle = Queue::new(Duration::ZERO, 10);
    let refused = idle.admit_with(job, || 60).err().unwrap();
    assert_eq!(refused.downcast_ref::<Refused>().unwrap().status, 507);
    // A job's own decoder sheds last.
    lru.touch(&[(Half::Decoder, 1, 1)]);
    assert_eq!(lru.shed(queue.need() - free(&lru), true), 12);
    assert!(lru.cached((Half::Decoder, 1, 1)) && !lru.cached((Half::Decoder, 1, 2)));
    open(&mut lru, 5);
    assert_eq!((free(&lru), lru.bytes()), (22, 36));
}

#[test]
fn overlapping_buffers() {
    let a = Memory {
        inputs: 2,
        worker: 20,
        decode: 15,
        ..Default::default()
    };
    let mut b = a;
    b.worker = 10;
    b.decode = 6;
    assert_eq!(Memory::peak([a].into_iter()), 22);
    assert_eq!(Memory::peak([a, b].into_iter()), 30);
    let mut c = b;
    c.worker = 0;
    c.wire = 8;
    c.magic = 7;
    assert_eq!(Memory::peak([c, b, a].into_iter()), 40);
}

#[test]
fn expired_job_drops() {
    use std::sync::mpsc;
    use tessera_tasks::Worker;
    let worker = Worker::spawn(|| Ok(0usize)).unwrap();
    let (release, wait) = mpsc::channel();
    let (start, ready) = mpsc::channel();
    std::thread::scope(|s| {
        let hold = move |_: &mut usize| {
            start.send(()).unwrap();
            wait.recv().unwrap()
        };
        s.spawn(|| worker.run(hold).unwrap());
        ready.recv().unwrap();
        let checked = std::cell::Cell::new(false);
        let check = || {
            (!checked.replace(true))
                .then_some(())
                .ok_or_else(|| "expired".into())
        };
        assert!(worker.run_while(check, |n| *n += 1).is_err());
        release.send(()).unwrap();
    });
    assert_eq!(worker.run(|n| *n).unwrap(), 0);
}
