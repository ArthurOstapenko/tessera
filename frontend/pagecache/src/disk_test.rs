use crate::disk::*;
use tessera_engine::{Filed, Reads};
/// Whether the page at `off` is in the file cache.
#[cfg(target_os = "macos")]
fn probe_cached(file: &std::fs::File, off: i64) -> Result<bool, std::io::ErrorKind> {
    use std::ffi::{c_int, c_void};
    unsafe extern "C" {
        fn mincore(addr: *const c_void, len: usize, vec: *mut u8) -> c_int;
    }
    let (map, mut flag) = (crate::Map::new(file).unwrap(), 0u8);
    // SAFETY: `off` starts a page inside `map`.
    let rc = unsafe { mincore(map.base.add(off as usize).cast(), 1, &mut flag) };
    assert_eq!(rc, 0);
    Ok(flag & 1 != 0)
}

/// Whether the page at `off` is in the file cache.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn probe_cached(file: &std::fs::File, off: i64) -> Result<bool, std::io::ErrorKind> {
    use std::{ffi::c_int, io::ErrorKind, os::fd::AsRawFd};
    const RWF_NOWAIT: c_int = 0x8;
    #[repr(C)]
    struct IoVec(*mut u8, usize);
    unsafe extern "C" {
        fn preadv2(fd: c_int, iov: *const IoVec, cnt: c_int, off: i64, flags: c_int) -> isize;
    }
    let mut buf = [0u8; 4096];
    let iov = IoVec(buf.as_mut_ptr(), buf.len());
    // SAFETY: `file` and `buf` stay live.
    let rc = unsafe { preadv2(file.as_raw_fd(), &iov, 1, off, RWF_NOWAIT) };
    if rc > 0 {
        return Ok(true);
    }
    match std::io::Error::last_os_error().kind() {
        ErrorKind::WouldBlock => Ok(false),
        kind => Err(kind),
    }
}

#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
#[test]
fn evicts_cache() {
    use std::io::ErrorKind;
    let payload = vec![0x3cu8; 256 << 10];
    for reads in [Reads::Cached, Reads::Direct, Reads::Mmap] {
        let path = tessera_testkit::stage(&format!("evict_{reads:?}.bin"), &payload);
        let raw = std::fs::File::open(&path).unwrap();
        raw.sync_all().unwrap();
        match probe_cached(&raw, 0) {
            Ok(true) => {}
            Err(ErrorKind::Unsupported) => return std::fs::remove_file(path).unwrap(),
            other => panic!("unexpected pre-eviction probe: {other:?}"),
        }
        // A direct read does not evict pages.
        crate::evict_cache(&raw);
        let disk = Disk::new(&path, raw);
        let mut got = vec![0u8; payload.len()];
        disk.read(0, &mut got, reads).unwrap();
        assert_eq!(got, payload);
        let probe = std::fs::File::open(&path).unwrap();
        assert_eq!(probe_cached(&probe, 0), Ok(false), "{reads:?}");
        assert_eq!(probe_cached(&probe, 128 << 10), Ok(false), "{reads:?}");
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn alignment_and_progress() {
    use std::sync::Arc;
    use tessera_engine::progress::{Open, Progress, Unit, track_reads};
    assert_eq!((reader_cap(false, None), reader_cap(true, None)), (1, 8));
    assert_eq!([false, true].map(|l| reader_cap(l, Some(3))), [3, 3]);
    let payload: Vec<u8> = (0..(9 << 20) + 37).map(|i| (i % 251) as u8).collect();
    let path = tessera_testkit::stage("disk_progress.bin", &payload);
    let disk = Arc::new(Disk::new(&path, std::fs::File::open(&path).unwrap()));
    assert_eq!(dir_max_readers(path.parent().unwrap()), disk.max_readers());
    let read = |reads| {
        let sink = Arc::new(Open::default());
        let progress = Progress::new(sink.clone());
        let step = Arc::new(progress.step("read", Unit::Bytes, None));
        let mut got = vec![0u8; payload.len() - 13];
        let _guard = track_reads(step.clone());
        disk.read(13, &mut got, reads).unwrap();
        step.advance(0);
        assert_eq!(got, payload[13..]);
        assert_eq!(sink.steps()[0].done, got.len() as u64);
    };
    std::thread::scope(|s| {
        for mode in [Reads::Cached, Reads::Direct, Reads::Mmap] {
            s.spawn(move || read(mode));
        }
    });
    let (bytes, mut past) = (payload.len(), payload);
    assert!(disk.read(1, &mut past, Reads::Cached).is_err());
    let _full = [1, 8].map(|n| ReaderGate::shared(true).acquire(n, n));
    let span = Span { disk, at: 0, bytes };
    span.read_at(2, &mut past[..3], Reads::Cached).unwrap();
    assert_eq!(past[..3], [2, 3, 4]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn stage_pool_cap() {
    let pool = StagePool::shared();
    for _ in 0..32 {
        pool.put(vec![0u8; 64]);
    }
    assert_eq!(pool.0.lock().unwrap().len(), MAX_POOLED_STAGES);
    trim_read_buffers();
    assert!(pool.0.lock().unwrap().is_empty());
}

#[test]
fn reader_gate() {
    assert_eq!([1, 8].map(|n| read_plan(16 << 20, n, 8)), [(1, 8), (4, 8)]);
    assert_eq!(read_plan(1024, 8, 0), (1, 1));
    let shared = ReaderGate::shared;
    assert!(!std::ptr::eq(shared(true), shared(false)));
    let gate = ReaderGate::new();
    assert_eq!((gate.acquire(1, 4), gate.acquire(4, 4).1.len()).1, 2);
    for (want, n) in [(4, 12), (1, 64)] {
        let start = std::sync::Barrier::new(n);
        let held = std::sync::Barrier::new(4 / want);
        std::thread::scope(|s| {
            for _ in 0..n {
                s.spawn(|| {
                    start.wait();
                    let _held = gate.acquire(want, 4);
                    held.wait();
                    assert!(*gate.active() <= 4);
                });
            }
        });
    }
    let panic = std::panic::catch_unwind(|| {
        let _held = gate.acquire(4, 4);
        panic!()
    });
    assert!(panic.is_err() && *gate.active() == 0);
}
