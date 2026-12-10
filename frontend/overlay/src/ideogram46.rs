//! Ideogram 4.6 overlay key mapping for split and fused checkpoints.

use crate::merge::SliceOp;
use std::collections::HashMap;

/// Maps Ideogram 4.6 attention stems between split and fused layouts.
pub(crate) fn ideogram46_targets(
    stem: &str,
    base_shapes: &HashMap<String, Vec<usize>>,
) -> Vec<(String, SliceOp)> {
    let Some(rest) = stem.strip_prefix("layers.") else {
        return Vec::new();
    };
    let Some((idx, tail)) = rest.split_once(".attention.") else {
        return Vec::new();
    };
    let p = format!("layers.{idx}.attention");
    let has = |k: &str| base_shapes.contains_key(k);
    match tail {
        "qkv" => {
            let q = format!("{p}.to_q.weight");
            let k = format!("{p}.to_k.weight");
            let v = format!("{p}.to_v.weight");
            if has(&q) && has(&k) && has(&v) {
                return vec![
                    (q, SliceOp::Third(0)),
                    (k, SliceOp::Third(1)),
                    (v, SliceOp::Third(2)),
                ];
            }
        }
        "to_q" | "to_k" | "to_v" => {
            let fused = format!("{p}.qkv.weight");
            if has(&fused) {
                let part = match tail {
                    "to_q" => 0,
                    "to_k" => 1,
                    _ => 2,
                };
                return vec![(fused, SliceOp::IntoThird(part))];
            }
        }
        "o" => {
            let split_o = format!("{p}.to_out.0.weight");
            if has(&split_o) {
                return vec![(split_o, SliceOp::Full)];
            }
        }
        "to_out.0" => {
            let fused_o = format!("{p}.o.weight");
            if has(&fused_o) {
                return vec![(fused_o, SliceOp::Full)];
            }
        }
        _ => {}
    }
    Vec::new()
}
