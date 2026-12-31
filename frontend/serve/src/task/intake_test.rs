use super::intake::{Arrival, Feed, Wake};
use std::sync::mpsc;
#[test]
fn feed_keeps_order() {
    let (queue, jobs) = mpsc::channel();
    let mut feed = Feed::new(jobs, Box::new(Arrival::default()));
    assert!(feed.ready(false).is_empty() && feed.pull(true) == Some(vec![]));
    (0..3).for_each(|job| queue.send(job).unwrap());
    assert_eq!(feed.pull(false), Some(vec![0, 1, 2]));
    drop(queue);
    assert_eq!(feed.pull(false), None);
}
#[test]
fn wake_unblocks_feed() {
    let (queue, jobs) = mpsc::channel::<u32>();
    let wake = Wake::default();
    let mut feed = Feed::with_wake(jobs, Box::new(Arrival::default()), wake.clone());
    let w = wake.clone();
    let t = std::thread::spawn(move || w.notify());
    assert_eq!(feed.pull(false), Some(vec![]));
    t.join().unwrap();
    queue.send(7).unwrap();
    wake.notify();
    assert_eq!(feed.pull(false), Some(vec![7]));
    drop(queue);
    wake.notify();
    assert_eq!(feed.pull(false), None);
}

#[test]
fn feed_coalesces_wave() {
    use std::time::Duration;
    let (ms5, ms80) = (Duration::from_millis(5), Duration::from_millis(80));
    let (q, jobs) = mpsc::channel::<u32>();
    let mut feed = Feed::new(jobs, Box::new(Arrival::default())).with_coalesce(ms80, 4);
    let tx = q.clone();
    q.send(0).unwrap();
    let t = std::thread::spawn(move || {
        std::thread::sleep(ms5);
        (1..4).for_each(|j| tx.send(j).unwrap());
    });
    assert_eq!(feed.pull(false), Some(vec![0, 1, 2, 3]));
    t.join().unwrap();
    q.send(4).unwrap();
    assert_eq!(feed.ready(true), vec![4]);
    let (q2, j2) = mpsc::channel::<u32>();
    let wake = Wake::default();
    let mut wfeed =
        Feed::with_wake(j2, Box::new(Arrival::default()), wake.clone()).with_coalesce(ms80, 3);
    let (tx2, w) = (q2.clone(), wake.clone());
    let t2 = std::thread::spawn(move || {
        for j in [10, 11, 12] {
            tx2.send(j).unwrap();
            w.notify();
            if j == 10 {
                std::thread::sleep(ms5);
            }
        }
    });
    let mut got = Vec::new();
    while got.is_empty() {
        got = wfeed.pull(false).unwrap();
    }
    assert_eq!(got, vec![10, 11, 12]);
    t2.join().unwrap();
}
