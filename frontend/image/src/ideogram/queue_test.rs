use super::queue::{Memory, Queue, Work};
use std::time::Duration;

/// Past the wait, at the measured rate, jobs get 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10), 0);
    let work = Work {
        dit: 5.0,
        prompts: 1,
        bytes: Memory::default(),
    };
    let first = queue.admit(work, || Ok(())).unwrap();
    assert!(first.waited(Duration::from_secs(11)).is_err());
    first.ran(Duration::from_secs(10), Duration::from_secs(8));
    let second = queue.admit(work, || Ok(())).unwrap();
    let busy = queue.admit(work, || Ok(())).err().unwrap();
    assert!(busy.to_string().contains("about 20 s"), "{busy}");
    assert!(queue.admit(Work::default(), || Ok(())).is_ok());
    drop((first, second));
    assert!(queue.admit(work, || Ok(())).is_ok());
}

#[test]
fn idle_reclaim() {
    let queue = Queue::new(Duration::ZERO, 10);
    let mut work = Work::default();
    work.bytes.inputs = 4;
    let free = std::cell::Cell::new(11);
    let read = || free.get();
    let reclaim = || {
        free.set(14);
        Ok(())
    };
    let first = queue.admit_with(work, read, reclaim).unwrap();
    assert!(queue.admit_with(work, read, || panic!("busy")).is_err());
    drop(first);
    free.set(11);
    assert!(queue.admit_with(work, read, || Ok(())).is_err());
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
        let got = worker.run_while(check, |n| *n += 1);
        assert!(got.is_err());
        release.send(()).unwrap();
    });
    assert_eq!(worker.run(|n| *n).unwrap(), 0);
}
