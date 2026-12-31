//! Shared test fixtures for picked-group Metal 4 rules.

#![allow(dead_code, reason = "shared across integration test binaries")]

use tessera_linear::trellis_form::meta_len;
use tessera_lower::{Backend, Device, Plan, Platform, Settings, Shape, Step};
use tessera_rule_cases::testing::trellis::{MoeSpec, entries};
use tessera_rule_cases::testing::{gpu_runs, mock_platform, tuned};

pub const RULE: &str = "picked_trellis_pg";
pub const KNOB: &str = "picked_trellis_metal";
pub const K3: &str = "trellis_k3_pmul1x_f16";

pub fn slot_offset(rows: usize, count: usize, bm: usize, slot: usize) -> usize {
    (meta_len(rows, count, bm) + slot * 3) * 4
}

pub fn g17d_plat() -> Platform {
    let mut p = mock_platform("metal", "applegpu_g17d", "Apple M5 Ultra");
    (p.units, p.bandwidth, p.limits.tensor_ops) = (80, 1228e9, true);
    p
}

pub fn f32_spec(
    experts: usize,
    top_k: usize,
    [hidden, ffn, out_dim]: [usize; 3],
    clamp: Option<f32>,
    softcap: Option<f32>,
) -> MoeSpec {
    #[rustfmt::skip]
    return MoeSpec {
        experts, top_k, hidden, ffn, out_dim, clamp, softcap,
        bf16_io: false, bf16_w: false, mix_axis: None, ..Default::default()
    };
}

pub fn ds_spec() -> MoeSpec {
    f32_spec(384, 6, [5120, 2304, 5120], Some(10.0), None)
}

pub fn metal() -> Option<(Settings, Device)> {
    let s = gpu_runs(Backend::Metal)?;
    let d = Device::guess(&s);
    d.platform.limits.tensor_ops.then_some((s, d))
}

pub fn tune_pg(dev: &Device, ks: &[&str]) -> Device {
    tuned(
        dev,
        &ks.iter().map(|s| format!("{KNOB}:{s}")).collect::<Vec<_>>(),
    )
}

pub fn pg_entries(p: &Plan) -> Vec<&'static str> {
    entries(p, |r| r == RULE)
}

pub fn pg_steps(p: &Plan) -> Vec<&Step> {
    p.steps.iter().filter(|s| s.rule == RULE).collect()
}

pub fn shape_of(s: &Step) -> Shape {
    s.kernel.launches(s)[0].shape
}

pub fn shape_at(p: &Plan, i: usize) -> Shape {
    shape_of(pg_steps(p)[i])
}

pub fn smem_at(p: &Plan, i: usize) -> usize {
    pg_steps(p)[i].kernel.needs().group_bytes
}

pub fn step_th(s: &Step) -> usize {
    match shape_of(s) {
        Shape::Grid { threads, .. } | Shape::Indirect { threads, .. } => threads,
        other => panic!("unexpected shape {other:?}"),
    }
}
