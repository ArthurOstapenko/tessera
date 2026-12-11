use super::queue::{Queue, Work};
use std::time::Duration;

/// Past the wait, at the measured rate, jobs get 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10), 0);
    let work = Work {
        dit: 5.0,
        prompts: 1,
        bytes: 0,
    };
    let first = queue.admit(work).unwrap();
    assert!(first.waited(Duration::from_secs(11)).is_err());
    first.ran(Duration::from_secs(10), Duration::from_secs(8));
    let second = queue.admit(work).unwrap();
    let busy = queue.admit(work).err().unwrap();
    assert!(busy.to_string().contains("about 20 s"), "{busy}");
    drop((first, second));
    assert!(queue.admit(work).is_ok());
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
