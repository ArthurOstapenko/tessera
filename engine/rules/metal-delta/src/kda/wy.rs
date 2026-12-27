//! Metal 4 midpoint-shifted chunkwise WY prefill for vector-decay KDA.

use super::Tune;
use crate::wy::{WyPlan, wy_build_drafts, wy_max_chunks, wy_ready, wy_scan_words};
use tessera_lower::{Draft, T, Tree, plan_target};

const KDA_WY_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("../slot_chunk.metal"),
    include_str!("../wy_common.metal"),
    include_str!("kda_wy_metal.metal"),
);

const CHUNK: usize = 32;
const SCAN_SMEM: usize = 2_048;
const DESC_WORDS: usize = 36;
const WY_MIN_WORK: usize = 128_000_000;

fn prep_words(dk: usize, width: usize) -> Option<usize> {
    let dv_pad = width.checked_add(31)? & !31;
    let rows = dk.checked_add(CHUNK)?;
    let meta = dk.checked_add(4)?.checked_mul(2)?;
    let bfloats = rows
        .checked_mul(dk.checked_add(dv_pad)?)?
        .checked_add(meta)?;
    Some(bfloats / 2)
}

pub(super) fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut vtile_knob = 16usize;
    let ready = wy_ready(tree, at, true, WY_MIN_WORK, |rows| {
        let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
        vtile_knob = tune.wy_vtile();
        (tune.wy() != 0, tune.wy_min_rows())
    })?;
    let site = ready.site;
    let dk = site.key_width;
    let vtile = if dk == 128 && vtile_knob < 32 && site.width >= 16 {
        16
    } else {
        32
    };
    let max_chunks = wy_max_chunks(site.rows.most(), site.seqs, CHUNK);
    let scan_words = wy_scan_words(site.seqs, max_chunks, DESC_WORDS)?;
    let p_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(prep_words(dk, site.width)?)?;
    let prep_entry = if dk == 128 {
        "kda_wy_prep_128"
    } else {
        "kda_wy_prep_64"
    };
    let prep_smem = if dk == 128 { 25_600 } else { 17_408 };
    let rec_entry = match (dk, vtile) {
        (128, 16) => "kda_wy_rec_128_v16",
        (128, _) => "kda_wy_rec_128_v32",
        _ => "kda_wy_rec_64_v32",
    };
    wy_build_drafts(
        ready,
        WyPlan {
            source: KDA_WY_SOURCE,
            scan: ("kda_metal_wy_scan", "kda_wy_scan_c32", 30, SCAN_SMEM),
            prep: ("kda_metal_wy_prep", prep_entry, 31, prep_smem),
            rec: ("kda_metal_wy_rec", rec_entry, 32, vtile),
            chunk: CHUNK,
            max_chunks,
            words: [scan_words, p_words, site.out()],
        },
    )
}
