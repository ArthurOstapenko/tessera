use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;
use tessera_ibv as ibv;
use tessera_kv::remote::{self, verbs};
use tessera_kv::{
    GroupSpec, Keep, KvConfig, KvMsg, KvStore, PageStore, RamStore, StoreKind, TierSpec,
    TieredStore, Transport, page_keys,
};

#[test]
fn direct_load_keys() {
    let toks = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    assert_eq!(
        page_keys([11, 29], &toks, 1)[0].0,
        [0x20852c94059f33a7, 0x08cbcf7a9a80d7d4]
    );
    let k3: Vec<[u64; 2]> = page_keys([11, 29], &toks, 3)
        .into_iter()
        .map(|k| k.0)
        .collect();
    assert_eq!(
        k3,
        vec![
            [0xd2b3f162ebe97c67, 0x621df6b2e953a359],
            [0xd13436d96f2d7c32, 0x42ef9e526411e139],
            [0xce85b8bac416e7b8, 0xca6f0307427291c2],
        ]
    );
    let k4: Vec<[u64; 2]> = page_keys([11, 29], &toks, 4)
        .into_iter()
        .map(|k| k.0)
        .collect();
    assert_eq!(
        k4,
        vec![
            [0x1828dadddf0044e1, 0x51565db3b4066eef],
            [0xfb714ee916f5a96f, 0xc5b029aeab7c4fc1],
        ]
    );

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-direct-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ks = page_keys([11, 29], &toks, 3);
    let mut store = PageStore::open_mode(&dir, 32, false).unwrap();
    assert!(store.save(ks[0], &[5u8; 16]).unwrap());
    assert!(store.save(ks[1], &[6u8; 16]).unwrap());
    // Repeated hits trigger LRU compaction while keeping ks[0] hottest.
    let mut dst = [0u8; 16];
    for _ in 0..100 {
        assert!(store.load(ks[0], &mut dst).unwrap());
    }
    assert_eq!(dst, [5u8; 16]);
    assert!(store.save(ks[2], &[7u8; 16]).unwrap());
    assert!(store.has(ks[0]) && !store.has(ks[1]) && store.has(ks[2]));
    // Corrupted oversized or truncated files miss and get dropped.
    let hex = ks[0].hex();
    let path = dir.join(&hex[..2]).join(format!("{hex}.kv"));
    std::fs::write(&path, [9u8; 20]).unwrap();
    assert!(!store.load(ks[0], &mut dst).unwrap());
    assert!(!store.has(ks[0]));
    let hex2 = ks[2].hex();
    let path2 = dir.join(&hex2[..2]).join(format!("{hex2}.kv"));
    std::fs::write(&path2, [9u8; 8]).unwrap();
    assert!(!store.load(ks[2], &mut dst).unwrap());
    assert!(!store.has(ks[2]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn pages_persist_and_evict() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let seed = [11u64, 29];
    let p1 = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let p2 = [1u32, 2, 3, 4, 9, 10, 11, 12];
    let k1 = page_keys(seed, &p1, 4);
    let k2 = page_keys(seed, &p2, 4);
    assert_eq!(k1.len(), 2);
    assert_eq!(k1[0], k2[0]);
    assert_ne!(k1[1], k2[1]);
    assert_ne!(page_keys([11, 30], &p1, 4)[0], k1[0]);

    let mut store = PageStore::open(&dir, 32).unwrap();
    assert!(store.save(k1[0], &[1u8; 16]).unwrap());
    // Saving an identical page skips disk writes.
    assert!(!store.save(k1[0], &[1u8; 16]).unwrap());
    assert!(store.save(k1[1], &[2u8; 16]).unwrap());
    assert_eq!(store.stats().saves, 2);
    assert_eq!(store.prefix(&k1), 2);
    assert_eq!(store.prefix(&k2), 1);

    // Touching k1[0] keeps it hot when k2[1] evicts k1[1].
    let mut got = [0u8; 16];
    assert!(store.load(k1[0], &mut got).unwrap());
    assert_eq!(got, [1u8; 16]);
    assert!(store.save(k2[1], &[3u8; 16]).unwrap());
    assert_eq!(store.stats().evictions, 1);
    assert!(store.has(k1[0]));
    assert!(!store.has(k1[1]));
    assert!(store.has(k2[1]));
    drop(store);

    // Reopening recovers existing pages from disk.
    let mut reopened = PageStore::open(&dir, 32).unwrap();
    assert_eq!(reopened.prefix(&k2), 2);
    let mut tail = [0u8; 16];
    assert!(reopened.load(k2[1], &mut tail).unwrap());
    assert_eq!(tail, [3u8; 16]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn parses_kv_specs() {
    let inline = "cache:spare,kind=spare_ram,floor=2G;ram:,size=16G,keep=all;ssd:/tmp/kv,size=4G,persist=on,keep=system,cache=spare;remote:auto,size=8G,group=g1,cap=16G,weight=1000";
    let cfg = KvConfig::parse(inline).unwrap();
    assert_eq!(cfg.tiers.len(), 3);
    assert_eq!(cfg.tiers[0].store, StoreKind::Ram { bytes: 16 << 30 });
    assert_eq!(cfg.tiers[1].spare_ram, Some(2 << 30));
    assert_eq!(cfg.tier_keep(&cfg.tiers[1]), Keep::System);
    assert!(matches!(cfg.tiers[2].store, StoreKind::Remote { .. }));
    assert!(KvConfig::parse("off").unwrap().disabled);
    assert!(KvConfig::parse("ssd:/tmp/x").is_err());
    assert!(KvConfig::parse("ram:,size=1G,persist=on").is_err());
    assert!(KvConfig::parse("remote:h:7,size=8G,group=g,cap=4G").is_err());

    let y = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-spec-{}.yaml", std::process::id()));
    std::fs::write(
        &y,
        "caches:\n  sp: {kind: spare_ram, floor: 1G}\ntiers:\n  - keep: all\n    store:\n      ram: {size_per_rank: 2G}\n  - keep: sessions\n    cache: sp\n    store:\n      ssd: {path: /tmp/kv2, size_per_rank: 4G, persist: true}\n",
    )
    .unwrap();
    let ycfg = KvConfig::parse(&format!("@{}", y.display())).unwrap();
    assert_eq!(ycfg.tiers.len(), 2);
    assert_eq!(ycfg.tiers[0].store, StoreKind::Ram { bytes: 2 << 30 });
    assert_eq!(ycfg.tiers[1].spare_ram, Some(1 << 30));
    let _ = std::fs::remove_file(&y);
}

#[test]
fn tiered_ram_ssd_cascade() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-tier-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut ram = RamStore::new(32);
    let keys = page_keys([3, 7], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4);
    assert!(ram.save(keys[0], &[1u8; 16]).is_empty());
    assert!(ram.save(keys[1], &[2u8; 16]).is_empty());
    let ev = ram.save(keys[2], &[3u8; 16]);
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].0, keys[0]);

    let mut cfg = KvConfig {
        tiers: vec![
            tessera_kv::TierSpec {
                name: "ram".into(),
                store: StoreKind::Ram { bytes: 16 },
                keep: Some(Keep::All),
                spare_ram: None,
            },
            tessera_kv::TierSpec {
                name: "ssd".into(),
                store: StoreKind::Ssd {
                    path: dir.clone(),
                    bytes: 64,
                    persist: false,
                },
                keep: Some(Keep::All),
                spare_ram: None,
            },
        ],
        ..KvConfig::default()
    };
    let mut tiered = TieredStore::open(&cfg, 0, 1).unwrap();
    assert!(tiered.save(keys[0], &[10u8; 16]).unwrap());
    assert!(tiered.save(keys[1], &[20u8; 16]).unwrap());
    // keys[0] evicted from RAM and cascaded to SSD.
    let mut got = [0u8; 16];
    assert!(tiered.load(keys[0], &mut got).unwrap());
    assert_eq!(got, [10u8; 16]);
    // persist=false clears SSD on reopen.
    drop(tiered);
    let reopened = TieredStore::open(&cfg, 0, 1).unwrap();
    assert!(!reopened.has(keys[0]));
    // A page saved again counts as reuse for keep=system.
    cfg.tiers[1].keep = Some(Keep::System);
    let mut system = TieredStore::open(&cfg, 0, 1).unwrap();
    assert!(system.save(keys[0], &[10u8; 16]).unwrap());
    assert!(!system.save(keys[0], &[10u8; 16]).unwrap());
    assert!(system.save(keys[1], &[20u8; 16]).unwrap());
    assert!(system.load(keys[0], &mut got).unwrap());
    assert!(!system.has(keys[1]));
    std::fs::remove_dir_all(&dir).unwrap();
}

// Spare-RAM tiering has no Windows probe.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn spare_ram_caches() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-spare-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let keys = page_keys([5, 9], &[1, 2, 3, 4], 4);
    let payload = [7u8; 64];
    let make_cfg = |floor: u64| KvConfig {
        tiers: vec![tessera_kv::TierSpec {
            name: "ssd".into(),
            store: StoreKind::Ssd {
                path: dir.clone(),
                bytes: 256,
                persist: false,
            },
            keep: Some(Keep::All),
            spare_ram: Some(floor),
        }],
        ..KvConfig::default()
    };

    // A 1-byte floor caches pages in spare RAM.
    let mut cached = TieredStore::open(&make_cfg(1), 0, 1).unwrap();
    assert!(cached.save(keys[0], &payload).unwrap());
    let mut got = [0u8; 64];
    assert!(cached.load(keys[0], &mut got).unwrap());
    assert_eq!(got, payload);
    assert_eq!(cached.stats().hits, 0);
    drop(cached);

    // An unreachable floor bypasses spare RAM for disk.
    let mut uncached = TieredStore::open(&make_cfg(u64::MAX), 0, 1).unwrap();
    assert!(uncached.save(keys[0], &payload).unwrap());
    let mut got2 = [0u8; 64];
    assert!(uncached.load(keys[0], &mut got2).unwrap());
    assert_eq!(got2, payload);
    assert_eq!(uncached.stats().hits, 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cleans_tmp_files() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-tmp-clean-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let key = page_keys([13, 37], &[1, 2, 3, 4], 4)[0];
    let hex = key.hex();
    let bucket = dir.join(&hex[..2]);
    let target = bucket.join(format!("{hex}.kv"));
    // Directory at target forces rename failure.
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(bucket.join(format!("{hex}.tmp.0")), [1u8; 64]).unwrap();

    let mut store = PageStore::open_mode(&dir, 4096, false).unwrap();
    assert!(store.save(key, &[1u8; 64]).is_err());

    for entry in std::fs::read_dir(&bucket).unwrap() {
        let name = entry.unwrap().file_name();
        let name = name.to_string_lossy();
        assert!(!name.contains(".tmp."), "leftover temp file: {name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn drops_page_cache() {
    use std::ffi::{c_int, c_long, c_void};
    use std::os::fd::AsRawFd;

    const TMPFS_MAGIC: u64 = 0x0102_1994;
    const RAMFS_MAGIC: u64 = 0x8584_58f6;
    const SC_PAGESIZE: c_int = 30;
    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;

    unsafe extern "C" {
        fn fstatfs(fd: c_int, buf: *mut u64) -> c_int;
        fn sysconf(name: c_int) -> c_long;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    fn is_memfs(file: &std::fs::File) -> bool {
        let mut buf = [0u64; 16];
        // SAFETY: `buf` exceeds 120-byte Linux `struct statfs`.
        let rc = unsafe { fstatfs(file.as_raw_fd(), buf.as_mut_ptr()) };
        rc == 0 && matches!(buf[0], TMPFS_MAGIC | RAMFS_MAGIC)
    }

    fn resident_pages(path: &std::path::Path) -> (usize, usize) {
        let file = std::fs::File::open(path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        // SAFETY: `_SC_PAGESIZE` is a valid `sysconf` query.
        let page_size = unsafe { sysconf(SC_PAGESIZE) } as usize;
        assert!(page_size > 0);
        // SAFETY: `file` owns `fd` for the mapping call.
        let addr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(addr, !0usize as *mut c_void);
        let n_pages = len.div_ceil(page_size);
        let mut vec = vec![0u8; n_pages];
        // SAFETY: `addr` and `vec` cover `len` bytes.
        let rc = unsafe { mincore(addr, len, vec.as_mut_ptr()) };
        // SAFETY: `addr` was returned by `mmap` with `len`.
        let unmap_rc = unsafe { munmap(addr, len) };
        assert_eq!(rc, 0);
        assert_eq!(unmap_rc, 0);
        let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
        (resident, n_pages)
    }

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-pagecache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let key = page_keys([17, 41], &[1, 2, 3, 4], 4)[0];
    let payload = vec![0x5au8; 256 * 1024];

    let mut store = PageStore::open_mode(&dir, 1 << 20, false).unwrap();
    assert!(store.save(key, &payload).unwrap());

    let hex = key.hex();
    let bucket = dir.join(&hex[..2]);
    let path = bucket.join(format!("{hex}.kv"));
    for entry in std::fs::read_dir(&bucket).unwrap() {
        let name = entry.unwrap().file_name();
        let name = name.to_string_lossy();
        assert!(!name.contains(".tmp."), "leftover temp file: {name}");
    }

    let probe = std::fs::File::open(&path).unwrap();
    if is_memfs(&probe) {
        drop(probe);
        std::fs::remove_dir_all(&dir).unwrap();
        return;
    }
    drop(probe);

    let (res_after_save, total) = resident_pages(&path);
    assert!(total > 0);
    assert_eq!(res_after_save, 0);

    let mut dst = vec![0u8; payload.len()];
    assert!(store.load(key, &mut dst).unwrap());
    assert_eq!(dst, payload);
    let (res_after_load, _) = resident_pages(&path);
    assert_eq!(res_after_load, 0);

    // Direct read without DONTNEED proves `mincore` detects residency.
    let raw = std::fs::read(&path).unwrap();
    assert_eq!(raw, payload);
    let (res_cached, _) = resident_pages(&path);
    assert_eq!(res_cached, total);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn disk_reseed_isolation() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-reseed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = KvConfig::parse(&format!(
        "ssd:{},size=1M,persist=on,keep=all",
        dir.display()
    ))
    .unwrap();
    let meta = [(0u32, 0u32, 16usize, "f32")];
    let mut kv = KvStore::open_config(&cfg, 0, 1, 4, &meta).unwrap().unwrap();
    let base = kv.seed;
    let tokens = [1u32, 2, 3, 4];

    kv.reseed(Some(&[]));
    assert_eq!(kv.seed, base);
    kv.reseed(Some(&[10, 20]));
    let s1 = kv.seed;
    assert_ne!(s1, base);
    let spill = kv.spill_pairs(&[0], &tokens);
    assert_eq!(spill.len(), 1);
    kv.save_pairs(
        &spill,
        |e| e,
        |_p, _g, buf| {
            buf.fill(0x5a);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(kv.prefix_local(&tokens, 0, false), (0, 1));

    kv.reseed(Some(&[10, 21]));
    assert_ne!(kv.seed, s1);
    assert_eq!(kv.prefix_local(&tokens, 0, false), (0, 0));

    kv.reseed(None);
    assert_eq!(kv.prefix_local(&tokens, 0, false), (0, 0));
    assert!(kv.missing_keys(&tokens, 0).1.is_empty());
    assert!(kv.spill_pairs(&[0], &tokens).is_empty());
    let (n, sync) = kv
        .exec(&KvMsg::Prefix(vec![spill[0].1]), |e| e, |_, _, _, _| Ok(()))
        .unwrap();
    assert_eq!((n, sync), (0, true));
    let (n, sync) = kv
        .exec(&KvMsg::Save(spill.clone()), |e| e, |_, _, _, _| Ok(()))
        .unwrap();
    assert_eq!((n, sync), (0, false));
    assert_eq!(kv.load_pairs(&spill, |e| e, |_, _, _| Ok(())).unwrap(), 0);

    kv.reseed(Some(&[10, 20]));
    assert_eq!(kv.seed, s1);
    assert_eq!(kv.prefix_local(&tokens, 0, false), (0, 1));
    let _ = std::fs::remove_dir_all(&dir);
}

const MAGIC_VER: u32 = 0x5653_3647 ^ 1;

fn read_hdr(s: &mut TcpStream) -> Option<(u32, u64, u64, u64)> {
    let mut b = [0u8; 32];
    s.read_exact(&mut b).ok()?;
    assert_eq!(u32::from_le_bytes(b[0..4].try_into().unwrap()), MAGIC_VER);
    Some((
        u32::from_le_bytes(b[4..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        u64::from_le_bytes(b[16..24].try_into().unwrap()),
        u64::from_le_bytes(b[24..32].try_into().unwrap()),
    ))
}

fn write_hdr(s: &mut TcpStream, op: u32, a: u64, b: u64, c: u64) {
    let mut out = [0u8; 32];
    out[0..4].copy_from_slice(&MAGIC_VER.to_le_bytes());
    out[4..8].copy_from_slice(&op.to_le_bytes());
    out[8..16].copy_from_slice(&a.to_le_bytes());
    out[16..24].copy_from_slice(&b.to_le_bytes());
    out[24..32].copy_from_slice(&c.to_le_bytes());
    s.write_all(&out).unwrap();
}

fn spawn_mock(seg_bytes: usize, max_bytes: usize) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            thread::spawn(move || serve_conn(conn, seg_bytes, max_bytes));
        }
    });
    addr
}

fn serve_conn(mut s: TcpStream, seg_bytes: usize, max_bytes: usize) {
    let mut mem: Vec<u8> = Vec::new();
    let mut span = 0usize;
    while let Some((op, a, b, c)) = read_hdr(&mut s) {
        match op {
            7 => {
                let body = br#"{"bytes":1024}"#;
                write_hdr(&mut s, 0, body.len() as u64, 0, 0);
                s.write_all(body).unwrap();
            }
            1 => {
                let mut name = vec![0u8; c as usize];
                s.read_exact(&mut name).unwrap();
                let total = (a * b) as usize;
                if total > max_bytes {
                    let msg = b"no room";
                    write_hdr(&mut s, 4, 0, 0, msg.len() as u64);
                    s.write_all(msg).unwrap();
                    continue;
                }
                mem = vec![0u8; total];
                span = total;
                write_hdr(&mut s, 0, 1, total as u64, 0);
                s.write_all(&[7u8; 16]).unwrap();
            }
            8 => {
                let mut body = vec![0u8; a as usize];
                s.read_exact(&mut body).unwrap();
                let block = u64::from_le_bytes(body[0..8].try_into().unwrap()) as usize;
                let floor = u64::from_le_bytes(body[8..16].try_into().unwrap()) as usize;
                let bps = (seg_bytes / block).max(1);
                span = bps * block;
                let segs = floor.div_ceil(span).max(1);
                mem = vec![0u8; segs * span];
                write_hdr(&mut s, 0, 2, segs as u64, bps as u64);
                s.write_all(&[9u8; 16]).unwrap();
            }
            3 => {
                let mut skip = vec![0u8; 16 + a as usize * 8];
                s.read_exact(&mut skip).unwrap();
                let msg = b"no rdma";
                write_hdr(&mut s, 7, 0, 0, msg.len() as u64);
                s.write_all(msg).unwrap();
            }
            5 => {
                let (off, len) = (a as usize, b as usize);
                assert!(off / span == (off + len - 1) / span);
                s.read_exact(&mut mem[off..off + len]).unwrap();
                // A page that starts with 0xEE fails to write.
                write_hdr(&mut s, if mem[off] == 0xEE { 4 } else { 0 }, 0, 0, 0);
            }
            4 => {
                let (off, len) = (a as usize, b as usize);
                assert!(off / span == (off + len - 1) / span);
                write_hdr(&mut s, 0, len as u64, 0, 0);
                s.write_all(&mem[off..off + len]).unwrap();
            }
            6 => {
                let mut raw = vec![0u8; a as usize * 16];
                s.read_exact(&mut raw).unwrap();
                let mut out = Vec::new();
                for ch in raw.as_chunks::<16>().0 {
                    let off = u64::from_le_bytes(ch[0..8].try_into().unwrap()) as usize;
                    let len = u64::from_le_bytes(ch[8..16].try_into().unwrap()) as usize;
                    assert!(off / span == (off + len - 1) / span);
                    out.extend_from_slice(&mem[off..off + len]);
                }
                write_hdr(&mut s, 0, out.len() as u64, 0, 0);
                s.write_all(&out).unwrap();
            }
            _ => break,
        }
    }
}

/// A failed batch frees each of its slots once.
#[test]
fn remote_failed_batch() {
    let addr = spawn_mock(1 << 20, 1 << 20);
    let mut store = remote::RemoteStore::open(&addr.to_string(), 32, None, 0, 1, Some(16)).unwrap();
    let keys = page_keys([3, 5], &[1, 2, 3, 4, 5, 6], 1);
    let pages = |b: [u8; 3]| b.iter().flat_map(|&x| [x; 16]).collect::<Vec<u8>>();
    assert!(
        store
            .save_many(&keys[..3], &pages([1, 0xEE, 3]), 16)
            .is_err()
    );
    store.save_many(&keys[3..], &pages([4, 5, 6]), 16).unwrap();
    let mut got = [0u8; 16];
    assert!(store.load(keys[3], &mut got).unwrap());
    assert_eq!(got, [4; 16]);
}

#[test]
fn remote_tiered_group() {
    let addr = spawn_mock(128, 4096);
    assert!(
        remote::stats_json(&addr.to_string())
            .unwrap()
            .contains("1024")
    );

    // Reject oversized lease loudly.
    let too_big = KvConfig::parse(&format!("remote:{addr},size=1M")).unwrap();
    assert!(TieredStore::open(&too_big, 0, 1).is_err());

    // Cascade RAM eviction into Remote and verify batched DiskKv.
    let keys = page_keys([3, 7], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4);
    let cfg = KvConfig {
        tiers: vec![
            TierSpec {
                name: "ram".into(),
                store: StoreKind::Ram { bytes: 16 },
                keep: Some(Keep::All),
                spare_ram: None,
            },
            TierSpec {
                name: "remote".into(),
                store: StoreKind::Remote {
                    address: addr.to_string(),
                    bytes: 32,
                    group: None,
                },
                keep: Some(Keep::All),
                spare_ram: None,
            },
        ],
        ..KvConfig::default()
    };
    let mut tiered = TieredStore::open(&cfg, 0, 1).unwrap();
    assert!(tiered.save(keys[0], &[11u8; 16]).unwrap());
    assert!(tiered.save(keys[1], &[22u8; 16]).unwrap());
    assert!(tiered.save(keys[2], &[33u8; 16]).unwrap());
    let mut got = [0u8; 16];
    assert!(tiered.load(keys[0], &mut got).unwrap());
    assert_eq!(got, [11u8; 16]);

    // Batched DiskKv over GOPEN multi-segment lease.
    let gcfg = KvConfig {
        tiers: vec![TierSpec {
            name: "remote".into(),
            store: StoreKind::Remote {
                address: addr.to_string(),
                bytes: 256,
                group: Some(GroupSpec {
                    name: "g1".into(),
                    cap: Some(512),
                    weight: Some(1000),
                }),
            },
            keep: Some(Keep::All),
            spare_ram: None,
        }],
        ..KvConfig::default()
    };
    let meta = [(0u32, 0u32, 48usize, "u8")];
    let mut kv = KvStore::open_config(&gcfg, 0, 2, 4, &meta)
        .unwrap()
        .unwrap();
    let toks = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let pairs = kv.spill_pairs(&[0, 1, 2, 3], &toks);
    kv.save_pairs(
        &pairs,
        |e| e,
        |phys, _, buf| {
            for (i, &p) in phys.iter().enumerate() {
                buf[i * 48..(i + 1) * 48].fill((p + 10) as u8);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(kv.prefix_local(&toks, 0, false), (0, 4));
    let mut loaded = Vec::new();
    let n = kv
        .load_pairs(
            &pairs,
            |e| e,
            |_, _, buf| {
                loaded.extend_from_slice(buf);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(n, 4);
    assert_eq!(&loaded[0..48], &[10u8; 48]);
    assert_eq!(&loaded[144..192], &[13u8; 48]);
    assert_eq!(
        remote::RemoteStore::open(&addr.to_string(), 64, None, 0, 1, Some(16))
            .unwrap()
            .transport(),
        Transport::Tcp
    );

    // Stateful KvStore requires both KV pages and recurrent state.
    let scfg = KvConfig::parse(&format!("remote:{addr},size=1K,keep=all")).unwrap_or(KvConfig {
        tiers: vec![TierSpec {
            name: "remote".into(),
            store: StoreKind::Remote {
                address: addr.to_string(),
                bytes: 1024,
                group: None,
            },
            keep: Some(Keep::All),
            spare_ram: None,
        }],
        ..KvConfig::default()
    });
    let smeta = [(1u32, 32u32, 110usize, "f16")];
    let mut skv = KvStore::open_stateful(&scfg, 0, 1, 4, &meta, &smeta)
        .unwrap()
        .unwrap();
    let spairs = skv.spill_pairs(&[0, 1, 2, 3], &toks);
    skv.save_pairs(
        &spairs,
        |e| e,
        |_, _, buf| {
            buf.fill(0x33);
            Ok(())
        },
    )
    .unwrap();
    // Without recurrent state, stateful prefix returns 0.
    assert_eq!(skv.prefix_local(&toks, 0, false), (0, 0));
    let bkey = skv.boundary_key(&toks, 2).unwrap();
    let state_in: Vec<u8> = (0..110u8).collect();
    assert!(skv.save_state(bkey, &state_in).unwrap());
    assert_eq!(skv.prefix_local(&toks, 0, false), (0, 2));
    let mut state_out = vec![0u8; 110];
    assert!(skv.load_state(bkey, &mut state_out).unwrap());
    assert_eq!(state_out, state_in);
    let enc = KvMsg::SaveState(bkey, 1, 7).encode();
    assert!(matches!(tessera_kv::decode_msg(&enc), Some(KvMsg::SaveState(k, 1, 7)) if k == bkey));
    let enc2 = KvMsg::LoadState(bkey, 2).encode();
    assert!(matches!(tessera_kv::decode_msg(&enc2), Some(KvMsg::LoadState(k, 2)) if k == bkey));
}

#[test]
fn verbs_gid_abi() {
    assert_eq!(
        verbs::gid_ipv4("0000:0000:0000:0000:0000:ffff:0a64:05ec\n"),
        Some(Ipv4Addr::new(10, 100, 5, 236))
    );
    assert_eq!(
        verbs::gid_ipv4("fe80:0000:0000:0000:0000:0000:0000:0001"),
        None
    );
    assert_eq!(std::mem::size_of::<ibv::Sge>(), 16);
    assert_eq!(std::mem::size_of::<ibv::SendWr>(), 128);
    assert_eq!(std::mem::size_of::<ibv::Wc>(), 48);

    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("tessera-kv-roce-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let p = root.join("rocep1s0f1/ports/1");
    std::fs::create_dir_all(p.join("gids")).unwrap();
    std::fs::create_dir_all(p.join("gid_attrs/types")).unwrap();
    std::fs::write(p.join("state"), "4: ACTIVE\n").unwrap();
    std::fs::write(
        p.join("gids/0"),
        "0000:0000:0000:0000:0000:ffff:0a64:05ec\n",
    )
    .unwrap();
    std::fs::write(p.join("gid_attrs/types/0"), "RoCE v2\n").unwrap();
    assert_eq!(
        verbs::roce_addrs(root.to_str().unwrap()),
        vec![(Ipv4Addr::new(10, 100, 5, 236), "rocep1s0f1".into(), 0)]
    );
    std::fs::remove_dir_all(&root).unwrap();
}
