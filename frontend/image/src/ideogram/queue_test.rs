use super::queue::{Queue, Work};
use std::time::Duration;

/// Past the wait, at the measured rate, jobs get 429.
#[test]
fn queue_bounds_wait() {
    let queue = Queue::new(Duration::from_secs(10));
    let work = Work {
        dit: 5.0,
        prompts: 1,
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
