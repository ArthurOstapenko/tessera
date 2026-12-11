use super::queue::{Memory, Queue, Work};
use std::time::Duration;

/// Past the wait, at the measured rate, jobs get 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10), 0);
    let work = Work {
        dit: 5.0,
        prompts: 1,
        bytes: Default::default(),
    };
    let first = queue.admit(work).unwrap();
    assert!(first.waited(Duration::from_secs(11)).is_err());
    first.ran(Duration::from_secs(10), Duration::from_secs(8));
    let second = queue.admit(work).unwrap();
    let busy = queue.admit(work).err().unwrap();
    assert!(busy.to_string().contains("about 20 s"), "{busy}");
    assert!(queue.admit(Work::default()).is_ok());
    drop((first, second));
    assert!(queue.admit(work).is_ok());
}

#[test]
fn overlapping_buffers() {
    let a = Memory {
        inputs: 2,
        worker: 20,
        decode: 15,
        ..Default::default()
    };
    let b = Memory {
        worker: 10,
        decode: 6,
        ..a
    };
    assert_eq!(Memory::peak([a].into_iter()), 22);
    assert_eq!(Memory::peak([a, b].into_iter()), 30);
    let c = Memory {
        worker: 0,
        wire: 8,
        magic: 7,
        ..b
    };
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
        s.spawn(|| {
            worker
                .run(move |_| {
                    start.send(()).unwrap();
                    wait.recv().unwrap()
                })
                .unwrap()
        });
        ready.recv().unwrap();
        let calls = std::cell::Cell::new(0);
        let got = worker.run_while(
            || {
                if calls.replace(1) == 0 {
                    Ok(())
                } else {
                    Err("expired".into())
                }
            },
            |n| *n += 1,
        );
        assert!(got.is_err());
        release.send(()).unwrap();
    });
    assert_eq!(worker.run(|n| *n).unwrap(), 0);
}
