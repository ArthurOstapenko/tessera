use super::ui::{Dashboard, visible_len};
use serde_json::{Value, json};
use std::time::Duration;
use tessera_tern::tune_state::{StageState, friendly_change, friendly_regime, friendly_stage};

#[test]
fn friendly_labels() {
    for (stage, want) in [
        ("rules", "Kernel Selection"),
        ("launch", "GPU Scheduling"),
        ("shape", "Kernel Shapes"),
    ] {
        assert_eq!(friendly_stage(stage), want);
    }
    for (target, streams, prompt, want) in [
        ("decode", 1, 128, "Single-User Reply (C1)"),
        ("decode", 4, 128, "Multi-User Throughput (C4)"),
        ("prefill", 1, 2048, "Prompt Speed (2K)"),
    ] {
        assert_eq!(friendly_regime(target, streams, prompt), want);
    }
    let change = |knob, value| friendly_change(knob, value);
    let (text, raw) = change("launch.pdl", "false");
    assert_eq!(text, "Disabled GPU kernel launch overlap");
    assert_eq!(raw, "launch.pdl=false");
    let (text, raw) = change("lane_norm:warps,rows=1..1", "6");
    assert_eq!(text, "Tuned GPU warp count on lane_norm");
    assert_eq!(raw, "lane_norm:warps=6");
    let (text, _) = change("barred", "mxfp8_decode");
    assert_eq!(text, "Bypassed slower kernel mxfp8_decode");
}

#[test]
fn live_and_summary() {
    let mut ui = Dashboard::new(false, true, 88);
    let mut log = Vec::new();
    let events: Vec<(String, Value)> =
        serde_json::from_str(include_str!("ui_events.json")).unwrap();
    for (k, v) in &events {
        if let Some(line) = ui.apply_event(k, v) {
            log.push(line);
        }
    }
    let plain = ui.render_frame(88, false, Duration::from_secs(258));
    let color = ui.render_frame(88, true, Duration::from_secs(258));
    assert!(plain.contains("TESSERA AUTOTUNE") && plain.contains("138.2 ->   151.6 tok/s"));
    assert!(plain.contains("2 blocked (1 spill, 1 parity, 0 guard)"));
    assert!(color.contains("\x1b[36m") && ui.state.stages[0].state == StageState::Done);
    for w in [42, 46, 72, 80, 88] {
        let frame = ui.render_frame(w, true, Duration::from_secs(258));
        assert!(
            frame.lines().all(|l| visible_len(l) <= w),
            "overflow at {w}"
        );
    }
    for (w, h) in [(80, 24), (42, 16), (88, 20)] {
        let bounded =
            super::ui::render_live_bounded(&ui.state, w, h, true, Duration::from_secs(258));
        assert!(
            bounded.lines().count() <= h - 2,
            "height overflow at {w}x{h}: {}",
            bounded.lines().count()
        );
        assert!(
            bounded.lines().all(|l| visible_len(l) <= w),
            "width overflow at {w}x{h}"
        );
    }

    let done = ui
        .apply_event(
            "done",
            &json!({
                "scorecard": [
                    {"before": 138.2, "after": 151.6, "spills_after": 0, "unit": "step/s"},
                    {"before": 105.5, "after": 113.8, "spills_after": 0, "unit": "step/s"},
                    {"before": 9880.0, "after": 10615.0, "spills_after": 0, "unit": "tok/s"}
                ],
                "evaluated": 54, "skipped": 21, "saved": "tuned/recipe.toml"
            }),
        )
        .unwrap();
    assert!(done.contains("EXECUTIVE SCORECARD") && done.contains("NEEDS QUALITY GATE (1)"));
    assert!(done.contains("step/s") && done.contains("Saved finished recipe to tuned/recipe.toml"));
    for w in [42, 46, 72, 80, 88] {
        let fin = ui.render_summary_at(w, true, Duration::from_secs(402));
        assert!(
            fin.lines().all(|l| visible_len(l) <= w),
            "done overflow at {w}"
        );
    }
}
