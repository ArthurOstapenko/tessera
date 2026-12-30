use crate::{file_at::open_direct, read_pool::read_multi, uring_pool::SpanIo};
use std::fs::File;

const ROW_BYTES: usize = 24;
const FILE_ROWS: usize = 3072;
const TOTAL: usize = FILE_ROWS * ROW_BYTES;

fn raw(m: usize, a: usize) -> Vec<u8> {
    (0..TOTAL).map(|i| ((i * m + a) % 251) as u8).collect()
}

fn spans(f: &File, d: Option<&File>, buf: &mut [u8], n: usize, shift: usize) -> Vec<SpanIo> {
    let direct = d.map(|f| f as *const File);
    let span = |at, bytes, dst| SpanIo {
        file: f,
        direct,
        at,
        bytes,
        dst,
    };
    let mut out = vec![span(0, 0, buf.as_mut_ptr())];
    for i in 0..n {
        let row = (i * 7 + shift) % FILE_ROWS;
        // SAFETY: Each span writes a disjoint `ROW_BYTES` slice of `buf`.
        let dst = unsafe { buf.as_mut_ptr().add(i * ROW_BYTES) };
        out.push(span((row * ROW_BYTES) as u64, ROW_BYTES, dst));
    }
    out
}

fn check_rows(data: &[u8], buf: &[u8], n: usize, shift: usize) {
    for i in 0..n {
        let (a, b) = (i * ROW_BYTES, (i * 7 + shift) % FILE_ROWS * ROW_BYTES);
        assert_eq!(&buf[a..a + ROW_BYTES], &data[b..b + ROW_BYTES]);
    }
}

#[test]
#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn multi_round_fidelity() {
    let path = std::env::temp_dir().join(format!("tessera-up-batch-{}", std::process::id()));
    let data = raw(29, 11);
    std::fs::write(&path, &data).unwrap();
    let file = File::open(&path).unwrap();
    let (d_file, mut pool, mut cold) = (open_direct(&path, TOTAL as u64, 0), None, Vec::new());
    let d = d_file.as_deref();
    for (r, n) in [(0, 4usize), (1, 192), (2, 600), (3, 2560), (4, 2560)] {
        let mut b = vec![0u8; n * ROW_BYTES];
        let sp = spans(&file, d, &mut b, n, r * 13);
        read_multi(&mut pool, &sp, &mut cold).unwrap();
        check_rows(&data, &b, n, r * 13);
    }
    for n in [1usize, 16, 256, 300] {
        let mut b = vec![0u8; n * ROW_BYTES];
        let sp = spans(&file, None, &mut b, n, 3);
        read_multi(&mut pool, &sp[1..], &mut cold).unwrap();
        check_rows(&data, &b, n, 3);
    }
    #[cfg(all(
        target_os = "linux",
        target_pointer_width = "64",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    linux_check(&file, d, &data);
    let _ = std::fs::remove_file(&path);
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[expect(clippy::disallowed_methods, reason = "scratch file in OS temp dir")]
fn linux_check(file: &File, direct: Option<&File>, data: &[u8]) {
    use crate::uring_pool::linux::{DirectRing, POOL, UringPool, spawn_helper, spawn_helper_with};
    use crate::uring_pool::try_read_batch;
    let tids_now = || -> Vec<_> {
        POOL.get().map_or(Vec::new(), |m| {
            let p = m.lock().unwrap_or_else(|e| e.into_inner());
            p.helpers.iter().map(|h| h.tid).collect()
        })
    };
    let mut buf = vec![0u8; 2560 * ROW_BYTES];
    if !try_read_batch(&spans(file, direct, &mut buf, 2560, 5)).unwrap() {
        return;
    }
    check_rows(data, &buf, 2560, 5);
    let tids = tids_now();
    if std::thread::available_parallelism().is_ok_and(|n| n.get() > 1) {
        assert!(!tids.is_empty());
    }
    std::thread::scope(|s| {
        for shift in [17usize, 31] {
            s.spawn(move || {
                let mut b = vec![0u8; 2560 * ROW_BYTES];
                assert!(try_read_batch(&spans(file, None, &mut b, 2560, shift)).unwrap());
                check_rows(data, &b, 2560, shift);
            });
        }
    });
    assert_eq!(tids_now(), tids);
    let Some(mut ring) = DirectRing::try_new() else {
        return;
    };
    if direct.is_some() {
        for (n, s) in [(4usize, 1), (320, 7)] {
            let mut b = vec![0u8; n * ROW_BYTES];
            ring.read_all(&spans(file, direct, &mut b, n, s)).unwrap();
            check_rows(data, &b, n, s);
        }
        assert!(ring.is_files_registered());
        assert!(ring.slab_cap() <= 256 * 1024 + 4096);
    }
    // Refresh fixed files when a closed fd number is reused.
    let (tmp, pid) = (std::env::temp_dir(), std::process::id());
    let cases = [("a", 17, 3), ("b", 31, 19)].map(|(t, m, a)| {
        let (p, d) = (tmp.join(format!("tessera-up-fd-{t}-{pid}")), raw(m, a));
        std::fs::write(&p, &d).unwrap();
        (p, d)
    });
    for (p, d) in &cases {
        let (mut b, f) = (vec![0u8; 16 * ROW_BYTES], File::open(p).unwrap());
        ring.read_all(&spans(&f, None, &mut b, 16, 2)).unwrap();
        check_rows(d, &b, 16, 2);
        assert!(ring.is_files_registered());
    }
    cases.iter().for_each(|(p, _)| _ = std::fs::remove_file(p));
    let mut pbuf = vec![0u8; 32 * ROW_BYTES];
    let pspans = spans(file, None, &mut pbuf, 32, 3);
    let h0 = spawn_helper_with(|| (), |_, _| panic!("injected uring worker panic")).unwrap();
    let helpers = vec![h0, spawn_helper().unwrap()];
    let mut pool = UringPool { helpers };
    assert!(pool.dispatch(&mut ring, &pspans, 3).is_err());
    assert_eq!(pool.helpers.len(), 1);
    pool.dispatch(&mut ring, &pspans, 2).unwrap();
    check_rows(data, &pbuf, 32, 3);
}
