use crate::shown::view;
use serde_json::json;
use tern_sdk::{View, plain};
use tessera_tasks::task::Shown;

fn text(shown: &Shown<'_>) -> String {
    plain(View::new().main(vec![view::<()>(shown)]), 80)
}

fn plan_json() -> serde_json::Value {
    json!({
        "model": "small",
        "ctx": 4096,
        "slots": 2,
        "device": {"backend": "metal", "name": "M4", "integrated": true, "total": 16_000_000_000u64, "free": 8_000_000_000u64},
        "host": {"total": 96_000_000_000u64, "available": 40_000_000_000u64},
        "weights": 4_000_000_000u64,
        "kv": 2_000_000_000u64,
        "scratch": 1_000_000_000u64,
        "load_copy": 0,
        "need": 7_000_000_000u64,
        "fits": true,
        "headroom": 11_000_000_000i64,
    })
}

#[test]
fn plan_tiles() {
    let shown = text(&Shown::Size(&plan_json()));
    for label in ["Need", "Device free", "Headroom", "Fits"] {
        assert!(shown.contains(label), "{shown}");
    }
}

#[test]
fn boot_tiles() {
    let json = json!({
        "model": "small",
        "ctx": 4096,
        "slots": 2,
        "device": {"backend": "metal", "name": "M4", "integrated": true, "total": 16_000_000_000u64, "free": 8_000_000_000u64},
        "host": {"total": 96_000_000_000u64, "available": 40_000_000_000u64},
        "boot": {
            "phases": [{"name": "download", "seconds": 1.5}],
            "load_seconds": 2.0,
            "first_step_seconds": 0.5,
            "peak_rss": 4_000_000_000u64,
            "peak_host_used": 2_000_000_000u64,
            "peak_device_used": 3_000_000_000u64,
        }
    });
    let shown = text(&Shown::Size(&json));
    for label in ["Load", "First step", "Peak memory", "Peak device"] {
        assert!(shown.contains(label), "{shown}");
    }
    assert!(shown.contains("download"), "{shown}");
}

#[test]
fn same_errors_fold() {
    let kernel =
        |entry: &str| json!({"entry": entry, "rule": "r", "kind": "k", "error": "no CUDA"});
    let report = json!({"arch": "sm_120a", "total": 3, "failed": 3, "kernels": [kernel("a"), kernel("b"), kernel("c")]});
    let shown = text(&Shown::Kernels(&report));
    assert_eq!(shown.matches("no CUDA").count(), 1, "{shown}");
    assert!(shown.contains("3 kernels"), "{shown}");
}
