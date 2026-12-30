use tessera_kv::uring::BatchSlot;

#[test]
fn unavailable_slot_none() {
    let mut disabled = BatchSlot::unavailable();
    assert!(disabled.get_mut().is_none());
}

#[cfg(all(
    target_os = "linux",
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_uring {
    use std::fs::File;
    use std::io::{ErrorKind, Seek, SeekFrom};
    use std::path::PathBuf;
    use tessera_kv::uring::{BatchReader, ReadSpan};

    fn span(file: &File, at: u64, dst: *mut u8) -> ReadSpan {
        ReadSpan {
            file,
            at,
            bytes: 16,
            dst,
        }
    }

    #[test]
    fn uring_if_ready() {
        let Some(mut ring) = BatchReader::open() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("tessera-uring-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (p0, p1) = (dir.join("a.bin"), dir.join("b.bin"));
        let raw0: Vec<u8> = (0..260 * 16).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        let raw1: Vec<u8> = (0..260 * 16).map(|i| ((i * 17 + 3) % 251) as u8).collect();
        std::fs::write(&p0, &raw0).unwrap();
        std::fs::write(&p1, &raw1).unwrap();
        let mut f0 = File::open(&p0).unwrap();
        let f1 = File::open(&p1).unwrap();
        let pick = |i: usize| {
            if i.is_multiple_of(2) {
                (&f0, &raw0, i % 260)
            } else {
                (&f1, &raw1, (259 - (i % 260)) % 260)
            }
        };
        // Exercise empty, single, ring-sized, and 257-span tail batches.
        for count in [0usize, 1, 16, 256, 257, 300] {
            let mut buf = vec![0u8; count * 16];
            let mut spans = vec![span(&f0, 0, buf.as_mut_ptr())];
            spans[0].bytes = 0;
            for i in 0..count {
                let (file, _, row) = pick(i);
                // SAFETY: Disjoint 16-byte slices in `buf`.
                let dst = unsafe { buf.as_mut_ptr().add(i * 16) };
                spans.push(span(file, (row * 16) as u64, dst));
            }
            // SAFETY: Files and `buf` outlive `read_spans`.
            unsafe { ring.read_spans(&spans) }.unwrap();
            for i in 0..count {
                let (_, src, row) = pick(i);
                assert_eq!(&buf[i * 16..(i + 1) * 16], &src[row * 16..(row + 1) * 16]);
            }
        }
        // Reject signed-unrepresentable offsets without moving the seek cursor.
        f0.seek(SeekFrom::Start(1)).unwrap();
        for bad_off in [u64::MAX, (i64::MAX as u64) + 1] {
            let mut tmp = [0u8; 16];
            // SAFETY: File and `tmp` outlive `read_spans`.
            let err = unsafe { ring.read_spans(&[span(&f0, bad_off, tmp.as_mut_ptr())]) };
            assert_eq!(err.unwrap_err().kind(), ErrorKind::InvalidInput);
            assert_eq!(f0.stream_position().unwrap(), 1);
        }
        // EOF drains cleanly and keeps the ring reusable.
        let mut bad = vec![0u8; 260 * 16];
        let eof_spans: Vec<ReadSpan> = (0..260)
            .map(|i| {
                let at = if i == 5 { raw0.len() - 4 } else { i * 16 };
                // SAFETY: Disjoint 16-byte slices in `bad`.
                let dst = unsafe { bad.as_mut_ptr().add(i * 16) };
                span(&f0, at as u64, dst)
            })
            .collect();
        // SAFETY: Files and `bad` outlive `read_spans`.
        let err = unsafe { ring.read_spans(&eof_spans) }.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        assert_eq!(&bad[5 * 16..5 * 16 + 4], &raw0[raw0.len() - 4..]);
        // Move ring across threads and reuse after EOF.
        let ring = std::thread::spawn(move || {
            let mut ok = vec![0u8; 32];
            // SAFETY: Disjoint slice in `ok`.
            let second = unsafe { ok.as_mut_ptr().add(16) };
            let spans = [span(&f0, 16, ok.as_mut_ptr()), span(&f1, 32, second)];
            // SAFETY: Files and `ok` outlive `read_spans`.
            unsafe { ring.read_spans(&spans) }.unwrap();
            assert_eq!(&ok[..16], &raw0[16..32]);
            assert_eq!(&ok[16..], &raw1[32..48]);
            ring
        });
        drop(ring.join().unwrap());
        let _ = std::fs::remove_dir_all(dir);
    }
}
