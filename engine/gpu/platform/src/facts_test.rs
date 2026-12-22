//! The table and presets against what the platform compilers accept.

use std::collections::BTreeSet;

use tessera_platform_facts::{self as facts, Cuda, Fact, Input, Tile};

use crate::platform::{Platform, row_for};

/// Tiles that the compilers accept but no row lists.
const GAPS: [(&str, Input); 4] = [
    ("intel 0xe2*", Input::Fp16),
    ("intel 0xe2*", Input::Tf32),
    ("rocm gfx11*", Input::Bf16),
    ("rocm gfx120*", Input::Bf16),
];

/// The target with all features of the chip, if any.
fn full(arch: &str) -> Option<&'static Cuda> {
    facts::cuda(&format!("{arch}a"))
}

/// Each chip's id and tiles.
fn compiled() -> Vec<(String, &'static [Tile])> {
    let mut out = Vec::new();
    for chip in facts::CUDA {
        let tiles = full(chip.arch).unwrap_or(chip).tiles;
        out.push((format!("cuda {}", chip.arch), tiles));
    }
    for chip in facts::ROCM {
        let mode = chip.default_lanes.known().and_then(|l| chip.mode(l));
        let tiles = mode.expect("a mode for the default lanes").tiles;
        out.push((format!("rocm {}", chip.arch), tiles));
    }
    for chip in facts::INTEL {
        let Some(mode) = chip.mode(16) else { continue };
        for id in chip.device_ids {
            out.push((format!("intel {id:#x}"), mode.tiles));
        }
    }
    out
}

#[test]
fn rows_match_compilers() {
    let (mut gaps, mut wrong) = (BTreeSet::new(), Vec::new());
    for (id, tiles) in compiled() {
        let Some(row) = row_for(&id) else { continue };
        // The main tile is fp16 on ROCm, tf32 elsewhere.
        let (tf32, fp16) = match id.starts_with("rocm") {
            true => (None, row.tile),
            false => (row.tile, row.fp16_tile),
        };
        for (input, listed) in [
            (Input::Tf32, tf32),
            (Input::Fp16, fp16),
            (Input::Bf16, row.bf16_tile),
            (Input::Mxfp8, row.mxfp8_tile),
        ] {
            let known = tiles
                .iter()
                .find(|t| t.input == input && t.fact == Fact::Known(()));
            let known = known.map(|t| t.shape);
            if listed.is_none() && known.is_some() {
                gaps.insert(format!("{:?}", (&row.matches[0], input)));
            } else if listed != known {
                wrong.push(format!("{id} {input:?}: {listed:?}, compiler {known:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert_eq!(gaps, GAPS.map(|gap| format!("{gap:?}")).into());
}

#[test]
fn presets_match_compilers() {
    for p in Platform::presets() {
        let limits = &p.limits;
        let mut pairs = Vec::new();
        if let Some(chip) = facts::cuda(&p.arch) {
            pairs.push((limits.group_bytes, chip.group_bytes));
            pairs.extend(full(chip.arch).map(|c| (limits.dynamic_group_bytes, c.group_bytes)));
        }
        if let Some(chip) = facts::rocm(&p.arch) {
            pairs.push((limits.group_bytes, chip.group_bytes));
            pairs.push((limits.lanes, chip.default_lanes));
        }
        for (listed, fact) in pairs {
            if let Some(known) = fact.known() {
                assert_eq!(listed, known, "{}", p.arch);
            }
        }
    }
}
