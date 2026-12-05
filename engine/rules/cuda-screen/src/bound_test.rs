//! Code error and sum depth under the screen's bound.

use crate::screen::{DEPTH, FLOOR, GAMMA, SLACK};
use tessera_graph::F16;
use tessera_lower::form::named;
use tessera_testkit::Noise;

/// The worst code error past `SLACK` scales, over `values`.
fn excess(values: &[f32]) -> f64 {
    let form = named("q8_0").expect("q8_0 is a form");
    let bytes = form.pack(values);
    let mut worst = f64::NEG_INFINITY;
    for (i, &w) in values.iter().enumerate() {
        let at = i / 32 * 34;
        let scale = F16(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32();
        let error = (f64::from(w) - f64::from(form.unpack(&bytes, i))).abs();
        worst = worst.max(error - f64::from(SLACK) * f64::from(scale));
    }
    worst
}

/// Blocks led by a value sweep, from zero scales up.
fn blocks() -> Vec<f32> {
    let mut noise = Noise(31);
    let mut values = Vec::new();
    for e in -40..=14 {
        for j in 0..16 {
            let top = (1.0 + j as f32 / 16.0) * 2f32.powi(e);
            values.push(top);
            values.extend((1..32).map(|_| noise.draw() * top));
        }
    }
    values
}

#[test]
fn bound_constants() {
    assert!(excess(&blocks()) <= f64::from(FLOOR));
    let depth = DEPTH as f64 * 2f64.powi(-24);
    assert!(depth / (1.0 - depth) <= f64::from(GAMMA));
}
