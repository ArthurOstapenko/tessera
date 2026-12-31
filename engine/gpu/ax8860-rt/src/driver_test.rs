use crate::driver::*;
use std::collections::HashMap;
use std::sync::Arc;

#[test]
fn driver_abi_and_cmm() {
    const { assert!(size_of::<AxNpuIoMeta>() == 0x30 && size_of::<AxNpuIoInfo>() == 0x60) };
    const { assert!(size_of::<AxNpuStreamAttr>() == 2 && size_of::<AxNpuStreamId>() == 4) };
    const { assert!(size_of::<AxNpuIoBuf>() == 0x18 && size_of::<AxNpuTask>() == 0x20) };
    const { assert!(size_of::<AxNpuTaskAttr>() == 0x10) };
    let mut t = HashMap::from([(0x1000, CmmBlock(0x8000, 256, true))]);
    assert_eq!(
        resolve_cmm(&t, 0x1040, 128).unwrap(),
        CmmBlock(0x8040, 192, true)
    );
    assert_eq!(resolve_cmm(&t, 0x1080, 0).unwrap().0, 0x8080);
    for (p, s) in [(0x1000, 257), (0x1080, 129), (0x1100, 0), (0, 0)] {
        assert!(resolve_cmm(&t, p, s).is_err());
    }
    assert!(resolve_cmm(&t, 0x1010, usize::MAX).is_err());
    t.remove(&0x1000);
    assert!(resolve_cmm(&t, 0x1000, 0).is_err());
    let tok = Arc::new(CompletionToken::new());
    let raw = Arc::into_raw(Arc::clone(&tok)).cast_mut().cast();
    unsafe { on_task_finish(1, 2, 0, 0, raw) };
    assert!(tok.wait(u64::MAX, 10).is_ok());
    tok.complete(-1);
    assert!(tok.wait(0, 10).is_err());
}

#[test]
fn concurrent_drain_waits() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::Duration;

    let q = Arc::new(PendingQueue::<()>::new(None, 0, 5_000));
    let tok = Arc::new(CompletionToken::new());
    q.push((), 1, Arc::clone(&tok));

    let done = Arc::new(AtomicBool::new(false));
    let b_done = Arc::new(AtomicBool::new(false));

    let qa = Arc::clone(&q);
    let ta = thread::spawn(move || qa.drain(false, |_| {}, |_| {}));
    thread::sleep(Duration::from_millis(20));

    let (qb, db, bf) = (Arc::clone(&q), Arc::clone(&done), Arc::clone(&b_done));
    let tb = thread::spawn(move || {
        qb.drain(false, |_| {}, |_| {}).unwrap();
        assert!(db.load(Ordering::Acquire));
        bf.store(true, Ordering::Release);
    });
    thread::sleep(Duration::from_millis(20));
    assert!(!b_done.load(Ordering::Acquire));

    done.store(true, Ordering::Release);
    tok.complete(0);
    ta.join().unwrap().unwrap();
    tb.join().unwrap();
    assert!(b_done.load(Ordering::Acquire));

    let bad = Arc::new(CompletionToken::new());
    bad.complete(-5);
    let cancelled = AtomicBool::new(false);
    q.push((), 7, bad);
    assert!(
        q.drain(
            false,
            |tid| cancelled.store(tid == 7, Ordering::Relaxed),
            |_| {}
        )
        .is_err()
    );
    assert!(cancelled.load(Ordering::Relaxed));
    assert_eq!(q.drain_failures(), 1);
    assert!(q.drain(false, |_| {}, |_| {}).is_ok());
}
