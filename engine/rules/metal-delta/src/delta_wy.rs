//! Metal 4 chunkwise WY prefill for standard Gated DeltaNet.

use crate::wy::{WyPlan, wy_build_drafts, wy_max_chunks, wy_ready, wy_scan_words};
use tessera_lower::{Draft, T, Tree, plan_target};

const DM_WY_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("slot_chunk.metal"),
    include_str!("wy_common.metal"),
    include_str!("delta_wy_metal.metal"),
);

const SCAN_SMEM_C64: usize = 2_560;
const SCAN_SMEM_C32: usize = 2_048;
const DESC_WORDS_C64: usize = 68;
const DESC_WORDS_C32: usize = 36;
/// Minimum work so 3-step WY beats portable delta_rows.
const WY_MIN_WORK: usize = 250_000_000;

tessera_lower::knob_table! {
    kernel "delta_metal";
    wy = 1, knob 0..=1;
    wy_min_rows = 256, knob 2..=65536;
    wy_chunk = 64, knob 32..=64;
    wy_vtile = 16, knob 16..=32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WyCfg {
    chunk: usize,
    vtile: usize,
    dk: usize,
}

impl WyCfg {
    fn from_tune(dk: usize, width: usize, chunk_knob: usize, vtile_knob: usize) -> Self {
        let chunk = if chunk_knob < 64 { 32 } else { 64 };
        let vtile = if dk == 128 && vtile_knob < 32 && width >= 16 {
            16
        } else {
            32
        };
        Self { chunk, vtile, dk }
    }

    fn scan_entry(self) -> &'static str {
        if self.chunk == 64 {
            "dm_wy_scan_c64"
        } else {
            "dm_wy_scan_c32"
        }
    }

    fn scan_smem(self) -> usize {
        if self.chunk == 64 {
            SCAN_SMEM_C64
        } else {
            SCAN_SMEM_C32
        }
    }

    fn desc_words(self) -> usize {
        if self.chunk == 64 {
            DESC_WORDS_C64
        } else {
            DESC_WORDS_C32
        }
    }

    fn prep_words(self, width: usize) -> Option<usize> {
        let dv_pad = width.checked_add(31)? & !31;
        let rows = self.dk.checked_add(self.chunk)?;
        let bfloats = rows
            .checked_mul(self.dk.checked_add(dv_pad)?)?
            .checked_add(8)?;
        Some(bfloats / 2)
    }

    fn prep_entry(self) -> &'static str {
        match (self.chunk, self.dk) {
            (64, 128) => "dm_wy_prep_c64_128",
            (64, _) => "dm_wy_prep_c64_64",
            (_, 128) => "dm_wy_prep_c32_128",
            _ => "dm_wy_prep_c32_64",
        }
    }

    fn prep_smem(self) -> usize {
        match (self.chunk, self.dk) {
            (64, 128) => 25_856,
            (32, 128) => 17_408,
            (64, _) => 17_664,
            _ => 9_216,
        }
    }

    fn rec_entry(self) -> &'static str {
        match (self.chunk, self.dk, self.vtile) {
            (64, 128, 16) => "dm_wy_rec_c64_128_v16",
            (64, 128, _) => "dm_wy_rec_c64_128_v32",
            (32, 128, 16) => "dm_wy_rec_c32_128_v16",
            (32, 128, _) => "dm_wy_rec_c32_128_v32",
            (64, _, _) => "dm_wy_rec_c64_64_v32",
            _ => "dm_wy_rec_c32_64_v32",
        }
    }
}

pub(crate) fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut cfg_knobs = (64usize, 16usize);
    let ready = wy_ready(tree, at, false, WY_MIN_WORK, |rows| {
        let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
        cfg_knobs = (tune.wy_chunk(), tune.wy_vtile());
        (tune.wy() != 0, tune.wy_min_rows())
    })?;
    let site = ready.site;
    let cfg = WyCfg::from_tune(site.key_width, site.width, cfg_knobs.0, cfg_knobs.1);
    let max_chunks = wy_max_chunks(site.rows.most(), site.seqs, cfg.chunk);
    let scan_words = wy_scan_words(site.seqs, max_chunks, cfg.desc_words())?;
    let prep_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(cfg.prep_words(site.width)?)?;
    wy_build_drafts(
        ready,
        WyPlan {
            source: DM_WY_SOURCE,
            scan: ("delta_metal_wy_scan", cfg.scan_entry(), 20, cfg.scan_smem()),
            prep: ("delta_metal_wy_prep", cfg.prep_entry(), 23, cfg.prep_smem()),
            rec: ("delta_metal_wy_rec", cfg.rec_entry(), 24, cfg.vtile),
            chunk: cfg.chunk,
            max_chunks,
            words: [scan_words, prep_words, site.out()],
        },
    )
}
