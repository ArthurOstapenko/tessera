use crate::pressure::{Level, Memory, Process, Snapshot, darwin_level, psi_level, psi_stall};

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
            "warning: 2 other processes are using this GPU (pids 1234 python, 5678); \
             load and first compile may be slow",
        ]
    );
}
