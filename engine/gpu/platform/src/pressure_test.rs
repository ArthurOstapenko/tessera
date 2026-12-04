use crate::pressure::{
    Fragmentation, Level, Memory, Process, Snapshot, buddy_frag, darwin_level, psi_level, psi_stall,
};

#[test]
fn reads_psi() {
    let text = "some avg10=12.50 avg60=3.00 avg300=1.00 total=42\n\
                full avg10=0.00 avg60=0.00 avg300=0.00 total=7\n";
    assert_eq!(psi_stall(text), Some([12.5, 0.0]));
    assert_eq!(psi_stall("some avg10=1.00\n"), None);
    assert_eq!(psi_level([0.5, 0.0]), Level::Normal);
    assert_eq!(psi_level([12.5, 0.0]), Level::High);
    assert_eq!(psi_level([1.0, 0.1]), Level::Normal);
    assert_eq!(psi_level([8.0, 7.5]), Level::High);
    assert_eq!(psi_level([90.0, 75.0]), Level::Critical);
}

#[test]
fn reads_darwin() {
    assert_eq!(darwin_level(1), Some(Level::Normal));
    assert_eq!(darwin_level(2), Some(Level::High));
    assert_eq!(darwin_level(4), Some(Level::Critical));
    assert_eq!(darwin_level(0), None);
}

#[test]
fn warns_per_problem() {
    assert!(Snapshot::default().warnings().is_empty());
    let snapshot = Snapshot {
        memory: Memory {
            level: Some(Level::High),
            stall: Some([20.0, 12.0]),
            fragmentation: Some(Fragmentation {
                level: Level::Critical,
                unusable: 1.0,
                block_bytes: 512 << 20,
                largest_bytes: 64 << 20,
            }),
            ..Memory::default()
        },
        others: Some(vec![
            Process {
                pid: 1234,
                name: Some("python".into()),
            },
            Process {
                pid: 5678,
                name: None,
            },
        ]),
    };
    assert_eq!(
        snapshot.warnings(),
        [
            "warning: memory pressure is high (PSI some 20%, full 12%); load may be slow",
            "warning: memory fragmentation is critical (100% below 512 MiB, largest block 64 MiB); \
             run 'sudo tesserax compact-memory' or reboot",
            "warning: 2 other processes are using this GPU (pids 1234 python, 5678); \
             load and first compile may be slow",
        ]
    );
}

#[test]
fn reads_buddyinfo() {
    let healthy = "Node 0, zone DMA 10 12 11 11 10 6 9 8 3 3 2 2 0 0\n\
                   Node 0, zone Normal 513 186 83 29 23 11 8 3 2 1 0 2 3 232\n";
    let frag = buddy_frag(healthy, 64 << 10, 512 << 20, Some(124 << 30)).unwrap();
    assert_eq!(frag.level, Level::Normal);
    assert_eq!(frag.largest_bytes, 512 << 20);

    let aged =
        "Node 0, zone Normal 22389 16186 15321 11771 9915 7135 5481 3571 1288 202 10 0 0 0\n";
    let frag = buddy_frag(aged, 64 << 10, 512 << 20, Some(124 << 30)).unwrap();
    assert_eq!(frag.level, Level::Critical);
    assert_eq!(frag.largest_bytes, 64 << 20);
    assert_eq!(buddy_frag(aged, 64 << 10, 512 << 20, Some(400 << 30)), None);

    let four_k = "Node 0, zone Normal 4096 2048 1024 512 256 128 64 32 16 4 0\n";
    let frag = buddy_frag(four_k, 4 << 10, 2 << 20, None).unwrap();
    assert_eq!(frag.level, Level::High);
    assert_eq!(frag.block_bytes, 2 << 20);
}

#[cfg(target_os = "linux")]
#[test]
fn compact_pools() {
    use crate::pressure::{CompactOptions, compact_at};
    use std::fs;
    for (page, block, order) in [(4096, 2 << 20, 9), (65536, 512 << 20, 13)] {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("tessera-compact-{}-{order}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let mem = "MemFree: 8388608 kB\nMemAvailable: 8400000 kB\nSecPageTables: 34 kB\nHardwareCorrupted: 16 kB\n";
        fs::write(root.join("meminfo"), mem).unwrap();
        fs::write(
            root.join("buddyinfo"),
            format!("Node 0, zone Normal {}8\n", "0 ".repeat(order)),
        )
        .unwrap();
        let run = |opts: &CompactOptions, sync: fn() -> std::io::Result<()>| {
            compact_at(&root, &root, page, block, opts, sync)
        };
        let mut opts = CompactOptions {
            report_only: true,
            ..Default::default()
        };
        let report = run(&opts, || panic!("unexpected sync")).unwrap();
        assert_eq!(report.before.target_blocks, Some(8));
        assert_eq!(report.before.hardware_corrupted_kib, Some(16));
        opts.report_only = false;
        opts.dry_run = true;
        assert!(
            run(&opts, || panic!("unexpected sync"))
                .unwrap()
                .after
                .is_none()
        );
        opts.dry_run = false;
        fs::create_dir(root.join("987654")).unwrap();
        fs::write(root.join("987654/comm"), "vllm").unwrap();
        assert!(
            run(&opts, || panic!("unexpected sync"))
                .unwrap_err()
                .to_string()
                .contains("active")
        );
        fs::create_dir_all(root.join("sys/vm")).unwrap();
        for name in ["drop_caches", "compact_memory"] {
            fs::write(root.join("sys/vm").join(name), "0").unwrap();
        }
        let pool = |k| root.join(format!("hugepages-{k}kB/nr_hugepages"));
        for k in [2048, block / 1024] {
            fs::create_dir_all(pool(k).parent().unwrap()).unwrap();
            fs::write(pool(k), "7").unwrap();
        }
        fs::remove_dir_all(root.join("987654")).unwrap();
        let late = compact_at(&root, &root, page, block, &opts, || {
            fs::create_dir(root.join("987654"))?;
            fs::write(root.join("987654/comm"), "vllm")
        });
        assert!(late.unwrap_err().to_string().contains("active"));
        assert_eq!(
            fs::read_to_string(root.join("sys/vm/drop_caches")).unwrap(),
            "0"
        );
        opts.force = true;
        fs::write(root.join("meminfo"), mem.replace("8400000", "3600000")).unwrap();
        assert!(
            run(&opts, || Ok(()))
                .unwrap()
                .sweeps
                .iter()
                .all(|p| p.requested == 0)
        );
        fs::write(root.join("meminfo"), mem).unwrap();
        let report = run(&opts, || Ok(())).unwrap();
        assert_eq!(report.sweeps.len(), if order == 9 { 2 } else { 3 });
        for pass in report.sweeps {
            assert_eq!(pass.requested, (4096 * 1024) / pass.page_kib);
            assert_eq!(pass.allocated, pass.requested);
            assert_eq!(fs::read_to_string(pool(pass.page_kib)).unwrap(), "7");
        }
        assert_eq!(report.after.unwrap().sec_page_tables_kib, Some(34));
        let result = compact_at(&root, &root, page, block, &opts, || {
            fs::write(root.join("meminfo"), mem.replace("16 kB", "17 kB"))
        });
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("HardwareCorrupted")
        );
        fs::remove_dir_all(root).unwrap();
    }
}

#[cfg(target_os = "linux")]
#[test]
fn selects_pmd() {
    use crate::pressure::pmd_bytes;
    use std::fs;
    let mm = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("target/pmd-{}", std::process::id()));
    fs::create_dir_all(mm.join("transparent_hugepage")).unwrap();
    fs::write(mm.join("meminfo"), "Hugepagesize: 1048576 kB\n").unwrap();
    let size = mm.join("transparent_hugepage/hpage_pmd_size");
    fs::write(&size, "2097152").unwrap();
    assert!(pmd_bytes(&mm, 4096).is_err());
    for kb in [2048, 524288] {
        let pool = mm.join(format!("hugepages/hugepages-{kb}kB"));
        fs::create_dir_all(&pool).unwrap();
        fs::write(pool.join("nr_hugepages"), "7").unwrap();
    }
    assert_eq!(pmd_bytes(&mm, 4096).unwrap(), 2 << 20);
    fs::remove_file(size).unwrap();
    assert_eq!(pmd_bytes(&mm, 65536).unwrap(), 512 << 20);
    fs::remove_dir_all(mm).unwrap();
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn interrupted_pool() {
    use crate::pressure::{count, reserve, signals};
    use std::{fs, io, path::Path};
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("target/interrupt-{}/pool", std::process::id()));
    if std::env::args().any(|a| a == "compact_contender") {
        let err = signals::run(Path::new("."), || fs::write("pool", "8")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    } else if std::env::args().any(|a| a == "compact_child_marker") {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "7").unwrap();
        let outcome = signals::run(path.parent().unwrap(), || {
            reserve(&path, 7, 2055, || {
                assert_eq!(count(&path)?, 2055);
                let status = std::process::Command::new(std::env::current_exe()?)
                    .current_dir(path.parent().unwrap())
                    .args([
                        "--exact",
                        "pressure_test::interrupted_pool",
                        "--skip",
                        "compact_contender",
                    ])
                    .status()?;
                assert!(status.success());
                // SAFETY: Raise a handled signal in this child.
                unsafe { libc::raise(libc::SIGTERM) };
                count(&path)
            })
        });
        assert_eq!(outcome.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert_eq!(count(&path).unwrap(), 7);
        fs::remove_file(&path).unwrap();
        fs::remove_dir(path.parent().unwrap()).unwrap();
    } else {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pressure_test::interrupted_pool",
                "--skip",
                "compact_child_marker",
            ])
            .status()
            .unwrap();
        assert!(status.success());
    }
}
