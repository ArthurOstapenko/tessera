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
    use crate::disk::Disk;
    use std::io::ErrorKind;
    use tessera_engine::Reads;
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
    use crate::disk::{Disk, dir_max_readers, reader_cap};
    use std::sync::{Arc, Mutex};
    use tessera_engine::Reads;
    use tessera_engine::progress::{Event, Progress, Report, Unit, track_reads};
    assert_eq!(reader_cap(false, None), 1);
    assert_eq!(reader_cap(false, Some(8)), 8);
    assert_eq!(reader_cap(true, None), 8);
    assert_eq!(reader_cap(true, Some(3)), 3);
    struct Sink(Mutex<u64>);
    impl Report for Sink {
        fn report(&self, event: &Event) {
            if event.unit == Unit::Bytes {
                *self.0.lock().unwrap() = event.done;
            }
        }
    }
    let payload: Vec<u8> = (0..(5 << 20) + 37).map(|i| (i % 251) as u8).collect();
    let path = tessera_testkit::stage("disk_progress.bin", &payload);
    let probe = Disk::new(&path, std::fs::File::open(&path).unwrap());
    assert_eq!(dir_max_readers(path.parent().unwrap()), probe.max_readers());
    drop(probe);
    for reads in [Reads::Cached, Reads::Direct, Reads::Mmap] {
        let sink = Arc::new(Sink(Mutex::new(0)));
        let progress = Progress::new(sink.clone());
        let step = Arc::new(progress.step("read", Unit::Bytes, None));
        let disk = Disk::new(&path, std::fs::File::open(&path).unwrap());
        let mut got = vec![0u8; payload.len() - 13];
        {
            let _guard = track_reads(step.clone());
            disk.read(13, &mut got, reads).unwrap();
        }
        step.done();
        assert_eq!(got, payload[13..]);
        assert_eq!(*sink.0.lock().unwrap(), got.len() as u64);
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn stage_pool_cap() {
    use crate::disk::{MAX_POOLED_STAGES, StagePool, trim_read_buffers};
    let pool = StagePool::shared();
    for _ in 0..32 {
        pool.put(vec![0u8; 64]);
    }
    assert_eq!(pool.0.lock().unwrap().len(), MAX_POOLED_STAGES);
    trim_read_buffers();
    assert!(pool.0.lock().unwrap().is_empty());
}

#[test]
fn keeps_dir_cache() {
    use crate::disk::{Disk, keep_page_cache};
    let dir = tessera_testkit::scratch("kept_dir");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("w.bin"), [7u8; 64]).unwrap();
    let outer = tessera_testkit::stage("outside.bin", &[7u8; 64]);
    let open = |path: &std::path::Path| Disk::new(path, std::fs::File::open(path).unwrap());
    let guard = keep_page_cache(&dir);
    let (kept, other) = (open(&dir.join("w.bin")), open(&outer));
    assert!(kept.keeping() && !other.keeping());
    drop(guard);
    assert!(!kept.keeping());
}
