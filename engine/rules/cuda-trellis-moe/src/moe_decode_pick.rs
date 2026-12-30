//! Flags, knobs and entry picks for trellis MoE decode.

use super::{Pick, any_knob_set, is_k2_form, max_tiles, wide_k2_def};
use crate::U32_MOST;
use tessera_device::io::BLOCK;
use tessera_device::trellis_form::cta_target_sk;
use tessera_lower::{Source, Tree};

const MOE_DECODE: &str = include_str!("moe_decode.cu");
pub(super) const fn dec_smem(wt: usize) -> [usize; 3] {
    let fc1 = (2048 + 2 * wt) * 4;
    let down = (2 * wt + 2 * 512) * 4;
    [fc1, down, down]
}
pub(super) const fn dec_smem_for(wt: usize, chunk: usize, tma: bool, reg_down: bool) -> [usize; 3] {
    let btab = if chunk <= 2 { 1024 } else { chunk * 512 };
    let mbar = if tma && wt > 0 { 16 } else { 0 };
    let fc1 = if wt == 0 {
        (if btab > 1024 { btab } else { 1028 }) * 4
    } else {
        (btab + 2 * wt) * 4 + mbar
    };
    let down_bt = if wt == 0 && reg_down {
        4 * 512
    } else {
        2 * 512
    };
    let down = (2 * wt + down_bt) * 4 + mbar;
    [fc1, down, down]
}
pub(crate) const DEC_BM: usize = 8;
pub(crate) const DEC_GROUPED: u32 = 1 << 0;
pub(crate) const DEC_X_BF16: u32 = 1 << 1;
pub(crate) const DEC_HAS_SIGNS_IN: u32 = 1 << 2;
pub(crate) const DEC_SIGNS_IN_BF16: u32 = 1 << 3;
pub(crate) const DEC_X_ROUND_BF16: u32 = 1 << 4;
pub(crate) const DEC_UP_SOFTCAP: u32 = 1 << 5;
pub(crate) const DEC_UP_Y_BF16: u32 = 1 << 6;
pub(crate) const DEC_GATE_SOFTCAP: u32 = 1 << 7;
pub(crate) const DEC_INNER_BF16: u32 = 1 << 8;
pub(crate) const DEC_PLAIN_RELU2: u32 = 1 << 9;
pub(crate) const DEC_UP_CLAMP: u32 = 1 << 10;
pub(crate) const DEC_GATE_CLAMP: u32 = 1 << 11;
pub(crate) const DEC_COMPACT_ONE: u32 = 1 << 12;
pub(crate) const DEC_GSU_SHIFT: u32 = 13;
pub(crate) const DEC_GSV_SHIFT: u32 = 15;
pub(crate) const DEC_USU_SHIFT: u32 = 17;
pub(crate) const DEC_USV_SHIFT: u32 = 19;
pub(crate) const DEC_DSU_SHIFT: u32 = 21;
pub(crate) const DEC_GATE_SILU_CLAMP: u32 = 1 << 23;
pub(crate) const DEC_HAS_SIGNS_OUT: u32 = 1 << 3;
pub(crate) const DEC_SIGNS_OUT_BF16: u32 = 1 << 4;
pub(crate) const DEC_DOWN_Y_BF16: u32 = 1 << 5;
pub(crate) const DEC_W_BF16: u32 = 1 << 6;
pub(crate) const DEC_NO_MIX: u32 = 1 << 7;
pub(crate) const DEC_OUT_BF16: u32 = 1 << 8;
pub(crate) const DEC_DOWN_COMPACT_ONE: u32 = 1 << 9;
pub(crate) const DEC_FIXED_MIX: u32 = 1 << 10;
pub(crate) const DEC_DSV_SHIFT: u32 = 11;
pub(super) const DEC_ZERO_PHASE: u32 = 1 << 24;
tessera_device::device_module!(
    moe_decode_source,
    moe_decode_source_with = Cuda(
        "moe_decode.kernel",
        MOE_DECODE,
        &[
            ("moe_decode_k4.cuh", include_str!("moe_decode_k4.cuh")),
            (
                "moe_decode_common.cuh",
                include_str!("moe_decode_common.cuh")
            ),
            ("moe_decode_gu.cuh", include_str!("moe_decode_gu.cuh")),
        ]
    )
);
tessera_lower::knob_table! {
    kernel "picked_trellis_decode" as DecodeMoeTune;
    max_rows = 8, knob 1..=U32_MOST;
    max_rows_per_expert = 0, knob 0..=U32_MOST;
    max_rows_per_expert_f16, knob 0..=U32_MOST, dynamic;
    relu2_max_rows = 8, knob 0..=U32_MOST;
    rpe_cap_rows = 8, knob 0..=U32_MOST;
    grouped = 1, knob 0..=1;
    group_min_rows = 4, knob 2..=U32_MOST;
    dual_ob_min_rows, knob 1..=U32_MOST, unset;
    wide_split_ctas = 800, knob 0..=U32_MOST;
    sk5_max_ctas = 160, knob 0..=U32_MOST;
    sk5_min_blocks = 16, knob 0..=U32_MOST;
    sk4_max_ctas = 800, knob 0..=U32_MOST;
    sk2_max_ctas = 1600, knob 0..=U32_MOST;
    plain_sk8_max_ctas = 640, knob 0..=U32_MOST;
    plain_sk4_max_ctas = 1280, knob 0..=U32_MOST;
    fc1_split_k = 0, knob 0..=8;
    fc1_split_k_wide = 0, knob 0..=8;
    fc1_sk_target = 0, knob 0..=4096;
    atomic_mix = 0, knob 0..=1;
    compact_one = 1, knob 0..=1;
    q7x_smem = 0, knob 0..=1;
    fast_math = 0, knob 0..=1;
    gu_par = 0, knob 0..=1;
    down_par = 0, knob 0..=1;
    fc1_par = 0, knob 0..=1;
    wide_par = 0, knob 0..=1;
    tma = 0, knob 0..=1;
    reg8 = 0, knob 0..=1;
    reg12 = 0, knob 0..=1;
    reg_fc1 = 0, knob 0..=2;
    reg_gu = 0, knob 0..=1;
    reg_down_min_rows = 1, knob 1..=U32_MOST;
    fused_gu_min_rows, knob 1..=U32_MOST, unset;
    fused_gu_min_ctas = 0, knob 0..=U32_MOST;
    fused_gu_books = 0, knob 0..=U32_MOST;
    fc1_gu_min_blocks, knob 1..=16, unset;
    evict, knob 0..=1, unset;
    batch_sk_lo = 768, knob 0..=16384;
    batch_sk_hi = 1536, knob 0..=32768;
    sk_cap_rows = 0, knob 0..=U32_MOST;
    chunk, knob 1..=4, unset;
    compact_chunk, knob 1..=8, unset;
    k3_min_blocks, knob 1..=16, unset;
    reg_down_min_blocks, knob 1..=16, unset;
    fc1_k3_min_blocks, knob 1..=16, unset;
    pmcgx_min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    wide_min_blocks, knob 1..=16, unset;
    batch_sk_lo = 2720, chip "sm_120";
    batch_sk_hi = 5440, chip "sm_120";
    max_rows = U32_MOST as usize, chip "sm_120";
    max_rows_per_expert = 2, chip "sm_120";
    group_min_rows = 2, chip "sm_120";
    fc1_split_k_wide = 4, chip "sm_120";
    fast_math = 1, chip "sm_120";
    reg8 = 1, chip "sm_120";
    reg12 = 1, chip "sm_120";
    reg_fc1 = 1, chip "sm_120";
    reg_down_min_rows = 4, chip "sm_120";
    reg_down_min_blocks = 5, chip "sm_120";
    fused_gu_books = 1, chip "sm_120";
    fused_gu_min_rows = 16, chip "sm_120";
    fused_gu_min_ctas = 1100, chip "sm_120";
    gu_par = 1, chip "sm_120";
    down_par = 1, chip "sm_120";
    fc1_par = 1, chip "sm_120";
    wide_par = 1, chip "sm_120";
    max_rows = U32_MOST as usize, chip "sm_121";
    relu2_max_rows = 0, chip "sm_121";
    max_rows_per_expert = 2, chip "sm_121";
    group_min_rows = 2, chip "sm_121";
    fc1_split_k = 8, chip "sm_121";
    fc1_split_k_wide = 6, chip "sm_121";
    sk_cap_rows = 2, chip "sm_121";
    wide_min_blocks = 2, chip "sm_121";
    q7x_smem = 1, chip "sm_121";
    fast_math = 1, chip "sm_121";
    fused_gu_books = 2, chip "sm_121";
    fused_gu_min_rows = 2, chip "sm_121";
    fused_gu_min_ctas = 1500, chip "sm_121";
    gu_par = 1, chip "sm_121";
    down_par = 1, chip "sm_121";
    fc1_par = 1, chip "sm_121";
    wide_par = 1, chip "sm_121";
    tma = 1, chip "sm_121";
    reg8 = 1, chip "sm_121";
    reg_fc1 = 1, chip "sm_121";
    reg_down_min_blocks = 5, chip "sm_121";
    batch_sk_lo = 144, chip "sm_121";
    batch_sk_hi = 1200, chip "sm_121";
}
/// Decode kernel defines that knobs set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecKnobs {
    chunks: [Option<usize>; 2],
    evict: Option<usize>,
    k3_blk: Option<usize>,
    reg_down_blk: Option<usize>,
    fc1_k3_blk: Option<usize>,
    fc1_gu_blk: Option<usize>,
    pmcgx_blk: Option<usize>,
    gen_blk: Option<usize>,
    wide_blk: Option<usize>,
    pub(crate) q7x_smem: bool,
    pub(crate) fast_math: bool,
    pub(crate) gu_par: bool,
    pub(crate) down_par: bool,
    pub(crate) fc1_par: bool,
    pub(crate) wide_par: bool,
    pub(crate) tma: bool,
    pub(crate) reg8: bool,
    pub(crate) reg12: bool,
    pub(crate) reg_fc1: usize,
    pub(crate) reg_gu: bool,
    pub(crate) fused_gu_all: bool,
}
fn reg_fc1_ok(p: Pick, mode: usize) -> bool {
    mode != 0
        && !p.k2_gen
        && p.book != 6
        && match p.k2 {
            None => p.book == 3 || (mode >= 2 && matches!(p.book, 1..=4)),
            Some(4 | 6 | 8) => mode >= 2,
            _ => false,
        }
}
impl DecKnobs {
    pub(crate) fn read(tune: &DecodeMoeTune<'_>) -> Self {
        Self {
            chunks: [tune.chunk(), tune.compact_chunk().or(tune.chunk())],
            evict: tune.evict(),
            k3_blk: tune.k3_min_blocks(),
            reg_down_blk: tune.reg_down_min_blocks(),
            fc1_k3_blk: tune.fc1_k3_min_blocks(),
            fc1_gu_blk: tune.fc1_gu_min_blocks(),
            pmcgx_blk: tune.pmcgx_min_blocks(),
            gen_blk: tune.gen_min_blocks(),
            wide_blk: tune.wide_min_blocks(),
            q7x_smem: tune.q7x_smem() != 0,
            fast_math: tune.fast_math() != 0,
            gu_par: tune.gu_par() != 0,
            down_par: tune.down_par() != 0,
            fc1_par: tune.fc1_par() != 0,
            wide_par: tune.wide_par() != 0,
            tma: tune.tma() != 0,
            reg8: tune.reg8() != 0,
            reg12: tune.reg12() != 0,
            reg_fc1: tune.reg_fc1(),
            reg_gu: tune.reg_gu() != 0,
            fused_gu_all: tune.fused_gu_books() != 0,
        }
    }
    /// Effective chunk count for `fc1` btab sizing.
    pub(crate) fn eff_chunk(self) -> usize {
        self.chunks[0].unwrap_or(4)
    }
    /// Effective `fc1` chunk count for `p` with `wt` words.
    pub(crate) fn eff_chunk_for(self, p: Pick, wt: usize) -> usize {
        if let Some(c) = self.chunks[0] {
            return c;
        }
        if self.eff_tma(1, p) {
            let sm4 = dec_smem_for(wt, 4, true, false)[0];
            if sm4 > 32 * 1024 {
                return 2;
            }
            if p.k2 == Some(8) && sm4 > 24 * 1024 {
                return 3;
            }
        }
        4
    }
    /// Whether `p` uses the `K2 == 8` register-direct down path.
    pub(crate) fn eff_reg8(self, kind: usize, p: Pick) -> bool {
        self.reg8 && kind == 2 && p.k2 == Some(8) && p.book != 6
    }
    /// Whether `p` uses the `K2 == 12` register-direct down path.
    pub(crate) fn eff_reg12(self, kind: usize, p: Pick) -> bool {
        self.reg12 && kind == 2 && p.k2 == Some(12) && p.book == 5
    }
    /// Register-direct weight decode in dec_fc1.
    pub(crate) fn eff_reg_fc1(self, kind: usize, p: Pick) -> bool {
        kind == 1 && reg_fc1_ok(p, self.reg_fc1)
    }
    /// Whether `p` uses warp-register-direct K2=8 weights in fused GU decode.
    pub(crate) fn eff_reg_gu(self, kind: usize, p: Pick) -> bool {
        self.reg_gu && kind == 4 && p.k2 == Some(8) && p.book != 6
    }
    /// Whether `p` uses any warp-register-direct weight path as `kind`.
    pub(crate) fn eff_reg(self, kind: usize, p: Pick) -> bool {
        self.eff_reg8(kind, p)
            || self.eff_reg12(kind, p)
            || self.eff_reg_fc1(kind, p)
            || self.eff_reg_gu(kind, p)
    }
    /// Whether `p` uses 1D TMA async weight staging as `kind`.
    pub(crate) fn eff_tma(self, kind: usize, p: Pick) -> bool {
        if !self.tma || self.eff_reg(kind, p) {
            return false;
        }
        let q7x = p.book == 6;
        if q7x && !self.q7x_smem {
            return false;
        }
        let q7x_par = q7x
            && self.q7x_smem
            && ((kind == 4 && self.gu_par && p.k2.is_some_and(|k2| k2 <= 4))
                || (kind == 2 && self.down_par && p.k2.is_some_and(|k2| k2 <= 4))
                || (kind == 1 && self.fc1_par && p.k2.is_some_and(|k2| k2 <= 4)));
        !q7x_par
    }
    /// The minimum-blocks define and knob of `p` as `kind`.
    fn blk(self, kind: usize, p: Pick) -> (&'static str, Option<usize>) {
        if kind == 4 {
            let wide = p.k2.is_none() || p.k2.is_some_and(|k2| k2 >= 8);
            let def = if wide {
                "DEC_FC1_GU_WIDE_BLK"
            } else {
                "DEC_FC1_GU_BLK"
            };
            return (def, self.fc1_gu_blk);
        }
        if self.eff_reg_fc1(kind, p) {
            return ("DEC_FC1_K3_BLK", self.fc1_k3_blk);
        }
        if self.eff_reg(kind, p) {
            return ("DEC_REG_DOWN_BLK", self.reg_down_blk.or(self.k3_blk));
        }
        let wide = !self.eff_tma(kind, p) && p.k2.is_some_and(|k2| k2 >= 6 && k2.is_multiple_of(2));
        let wide_or = |v: Option<usize>| v.or(self.wide_blk.filter(|_| wide));
        match (kind == 1, p.book, p.k2) {
            _ if p.k2_gen => ("DEC_GEN_BLK", self.gen_blk),
            (_, 0, None) | (_, 5, Some(10 | 12)) | (true, 3, Some(9)) => {
                ("DEC_GEN_BLK", self.gen_blk)
            }
            (true, 0 | 1 | 2 | 4, Some(8)) if !self.eff_tma(1, p) => {
                ("DEC_PMCGX_BLK", self.pmcgx_blk)
            }
            (_, 2, None) => ("DEC_PMCGX_BLK", self.pmcgx_blk),
            (true, _, Some(_)) => ("DEC_FC1_K3_BLK", wide_or(self.fc1_k3_blk)),
            (_, 3 | 4 | 6, None) if kind == 2 => ("DEC_K3_BLK", wide_or(self.k3_blk)),
            (_, _, None) => ("DEC_PMUL1X_BLK", self.pmcgx_blk),
            (false, _, Some(_)) => ("DEC_K3_BLK", wide_or(self.k3_blk)),
        }
    }
    /// Appends the defines `p` reads as `kind`.
    fn push(self, kind: usize, p: Pick, wt: usize, defs: &mut Vec<(&'static str, usize)>) {
        if let (def, Some(v)) = self.blk(kind, p) {
            defs.push((def, v));
        }
        let chunk = self.chunks[0].or_else(|| {
            let c = self.eff_chunk_for(p, wt);
            (kind == 1 && c != 4).then_some(c)
        });
        for (def, c) in std::iter::zip(["DEC_CHUNK", "DEC_COMPACT_CHUNK"], [chunk, self.chunks[1]])
        {
            defs.extend(c.filter(|_| kind == 1).map(|c| (def, c)));
        }
        if let Some(ev) = self.evict {
            defs.push(("DEC_EVICT", ev));
        }
        if self.q7x_smem && p.book == 6 {
            defs.push(("DEC_Q7X_SMEM", 1));
        }
        if self.fast_math && matches!(kind, 1 | 4) {
            defs.push(("DEC_FAST_MATH", 1));
        }
        if self.eff_reg8(kind, p) {
            defs.push(("DEC_REG8", 1));
        }
        if self.eff_reg12(kind, p) {
            defs.push(("DEC_REG12", 1));
        }
        if self.eff_reg_fc1(kind, p) {
            defs.push(("DEC_REG_FC1", 1));
        }
        if self.eff_reg_gu(kind, p) {
            defs.push(("DEC_REG_GU", 1));
        }
        if self.eff_tma(kind, p) {
            defs.push(("DEC_TMA", 1));
        }
        let q7x = self.q7x_smem && p.book == 6;
        if self.gu_par && kind == 4 && q7x && p.k2.is_some_and(|k2| k2 <= 4) {
            defs.push(("DEC_GU_PAR", 1));
        }
        if self.down_par && kind == 2 && q7x && p.k2.is_some_and(|k2| k2 <= 4) {
            defs.push(("DEC_DOWN_PAR", 1));
        }
        if self.fc1_par && kind == 1 && q7x && p.k2.is_some_and(|k2| k2 <= 4) {
            defs.push(("DEC_FC1_PAR", 1));
        }
        if self.wide_par
            && q7x
            && p.k2.is_some_and(|k2| k2 <= 4)
            && ((kind == 4 && self.gu_par) || (kind == 2 && self.down_par))
        {
            defs.push(("DEC_WIDE_PAR", 1));
        }
    }
}
/// Effective decode `fc1_split_k` with CTA-target scaling and user flag.
pub(crate) fn decode_knob_sk(
    tree: &Tree,
    tgt: tessera_lower::module::Target<'_>,
    tune: &DecodeMoeTune<'_>,
    [ffn, rows, local, ex, mats]: [usize; 5],
    base_ctas: usize,
) -> (usize, bool) {
    let ks = ["fc1_split_k", "fc1_split_k_wide"];
    let u = any_knob_set(tree, "picked_trellis_decode", &ks, &tgt);
    let loc = rows.saturating_mul(local).div_ceil(ex.max(1));
    let raw = eff_split_k(tree, tgt, tune, base_ctas);
    (
        cta_target_sk([ffn, loc, local, mats], raw, tune.fc1_sk_target(), u),
        u,
    )
}
pub(crate) fn eff_split_k(
    tree: &Tree,
    tgt: tessera_lower::module::Target<'_>,
    tune: &DecodeMoeTune<'_>,
    base_ctas: usize,
) -> usize {
    if base_ctas > tune.wide_split_ctas()
        && tune.fc1_split_k_wide() > 0
        && tree
            .knobs
            .at("picked_trellis_decode", "fc1_split_k", &tgt)
            .is_none()
    {
        return tune.fc1_split_k_wide();
    }
    tune.fc1_split_k()
}
pub(crate) fn pick_split_k(
    tune: &DecodeMoeTune<'_>,
    [hidden, ffn, max_slots]: [usize; 3],
    knob_sk: usize,
) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    let ctas = (ffn / BLOCK) * 2 * max_slots;
    let target = match knob_sk {
        0 if ctas <= tune.sk5_max_ctas() && blk_per >= tune.sk5_min_blocks() => 5,
        0 if ctas <= tune.sk4_max_ctas() => 4,
        0 if ctas <= tune.sk2_max_ctas() => 2,
        0 => 1,
        k => k,
    };
    let k_per = blk_per.div_ceil(target.min(blk_per));
    blk_per.div_ceil(k_per)
}
pub(crate) fn btab_chunk_words(grouped: bool) -> usize {
    if grouped { 512 } else { 64 }
}
/// Whether `rows` rows run grouped, and their weight slots.
pub(crate) fn decode_slots(
    tune: &DecodeMoeTune<'_>,
    rows: usize,
    total_rows: usize,
    count: usize,
) -> (bool, usize) {
    if tune.grouped() != 0 && rows >= tune.group_min_rows() {
        (true, max_tiles(total_rows, count, DEC_BM))
    } else {
        (false, total_rows)
    }
}
/// Hand entries by code: fc1, down_s, down_d names and smem.
macro_rules! dec_names {
    ($tag:literal) => {
        [
            concat!("dec_fc1_", $tag, "_v3"),
            concat!("dec_down_s_", $tag, "_v3"),
            concat!("dec_down_d_", $tag, "_v3"),
        ]
    };
}
macro_rules! dec_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $wt:literal)),*) => {
        [$((($book, $k2), dec_names!($tag), dec_smem($wt))),*]
    };
}
type DecFast = ((u32, u32), [&'static str; 3], [usize; 3]);
const DEC_FAST: [DecFast; 30] = dec_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 3, "k1p5_pmcgx", 768),
    (2, 4, "k2_pmcgx", 1024),
    (2, 5, "k2p5_pmcgx", 1280),
    (2, 6, "k3_pmcgx", 1536),
    (2, 8, "k4_pmcgx", 2048),
    (3, 3, "k1p5_pmul1x_f16", 768),
    (3, 4, "k2_pmul1x_f16", 1024),
    (3, 5, "k2p5_pmul1x_f16", 1280),
    (3, 6, "k3_pmul1x_f16", 1536),
    (3, 8, "k4_pmul1x_f16", 2048),
    (3, 9, "k4p5_pmul1x_f16", 2304),
    (4, 3, "k1p5_pmul1x", 768),
    (4, 4, "k2_pmul1x", 1024),
    (4, 5, "k2p5_pmul1x", 1280),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (5, 4, "k2_mul1_f16", 1024),
    (5, 6, "k3_mul1_f16", 1536),
    (5, 8, "k4_mul1_f16", 2048),
    (5, 10, "k5_mul1_f16", 2560),
    (5, 12, "k6_mul1_f16", 3072),
    (6, 3, "k0p75_q7x", 0),
    (6, 4, "k1_q7x", 0),
    (6, 5, "k1p25_q7x", 0)
];
const DEC_WIDE_GEN: [[&str; 3]; 3] = [
    dec_names!("k4p5_gen"),
    dec_names!("k5_gen"),
    dec_names!("k6_gen"),
];
/// Fallback entries with the one book each runs.
const DEC_FALLBACK: [(u32, [&str; 3]); 7] = [
    (0, dec_names!("k2_gen")),
    (1, dec_names!("mul1")),
    (2, dec_names!("pmcgx")),
    (3, dec_names!("pmul1x_f16")),
    (4, dec_names!("pmul1x")),
    (6, dec_names!("q7x")),
    (0, dec_names!("gen")),
];
/// Entry `slot` (fc1, down_s, down_d) for `codes`.
pub(crate) fn dec_pick(slot: usize, codes: &[(u32, u32)]) -> Pick {
    let (k2, book) = codes[0];
    if codes.iter().all(|&c| c == (k2, book)) {
        for (code, names, smem) in DEC_FAST {
            if code == (book, k2) {
                return Pick::new(names[slot], smem[slot], book, Some(k2));
            }
        }
    }
    if let Some((_, idx, wt)) = wide_k2_def(codes) {
        return Pick::k2_gen(DEC_WIDE_GEN[idx][slot], dec_smem(wt)[slot]);
    }
    let smem = dec_smem(2048)[slot];
    if codes
        .iter()
        .all(|&(k2, book)| book == 3 && matches!(k2, 0 | 4 | 6 | 8))
    {
        return Pick::new(DEC_FALLBACK[3].1[slot], smem, 3, None);
    }
    if codes.iter().any(|&(k2, book)| is_k2_form(k2, book)) {
        return Pick::k2_gen(DEC_FALLBACK[0].1[slot], smem);
    }
    let one_book = |f: &(u32, _)| codes.iter().all(|&(_, b)| b == f.0);
    let idx = DEC_FALLBACK[1..6]
        .iter()
        .position(one_book)
        .map_or(6, |i| i + 1);
    let (book, names) = DEC_FALLBACK[idx];
    Pick::new(names[slot], smem, book, None)
}
pub(crate) fn push_dec_prune(defs: &mut Vec<(&'static str, usize)>, p: Pick) {
    defs.push(("DEC_ONLY_BOOK", p.book));
    if let Some(k2) = p.k2 {
        defs.push(("DEC_ONLY_K2", k2));
        if p.book != 6 && k2.is_multiple_of(2) {
            defs.push(("DEC_ONLY_K", k2 / 2));
        }
    }
}
pub(super) fn dec_source(kind: usize, p: Pick, codes: &[(u32, u32)], knobs: DecKnobs) -> Source {
    let mut defs = vec![("DEC_ONLY_KIND", kind)];
    if p.k2_gen
        && let Some((def, _, _)) = wide_k2_def(codes)
    {
        defs.push((def, 1));
    }
    if p.k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    } else {
        push_dec_prune(&mut defs, p);
    }
    let wt = if knobs.eff_reg(kind, p) {
        0
    } else {
        pick_wt_words(p, codes, knobs.q7x_smem)
    };
    knobs.push(kind, p, wt, &mut defs);
    moe_decode_source_with(p.entry, defs)
}

pub(super) fn pick_wt_words(p: Pick, codes: &[(u32, u32)], q7x_smem: bool) -> usize {
    if p.book == 6 {
        if q7x_smem {
            return 128 * p.k2.unwrap_or(4);
        }
        return 0;
    }
    if let Some(k2) = p.k2 {
        return 256 * k2;
    }
    if p.k2_gen
        && let Some((_, _, wt)) = wide_k2_def(codes)
    {
        return wt;
    }
    2048
}
macro_rules! dec_gu_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $wt:literal)),*) => {
        [$((($book, $k2), concat!("dec_fc1_gu_", $tag, "_v3"), (2048 + 2 * $wt) * 4)),*]
    };
}
const DEC_GU_FAST: [((u32, u32), &str, usize); 28] = dec_gu_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 3, "k1p5_pmcgx", 768),
    (2, 4, "k2_pmcgx", 1024),
    (2, 5, "k2p5_pmcgx", 1280),
    (2, 6, "k3_pmcgx", 1536),
    (2, 8, "k4_pmcgx", 2048),
    (3, 3, "k1p5_pmul1x_f16", 768),
    (3, 4, "k2_pmul1x_f16", 1024),
    (3, 5, "k2p5_pmul1x_f16", 1280),
    (3, 6, "k3_pmul1x_f16", 1536),
    (3, 8, "k4_pmul1x_f16", 2048),
    (3, 9, "k4p5_pmul1x_f16", 2304),
    (4, 3, "k1p5_pmul1x", 768),
    (4, 4, "k2_pmul1x", 1024),
    (4, 5, "k2p5_pmul1x", 1280),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (5, 4, "k2_mul1_f16", 1024),
    (5, 6, "k3_mul1_f16", 1536),
    (5, 8, "k4_mul1_f16", 2048),
    (6, 3, "k0p75_q7x", 384),
    (6, 4, "k1_q7x", 512),
    (6, 5, "k1p25_q7x", 640)
];
const DEC_GU_BOOK: [(u32, &str); 3] = [
    (1, "dec_fc1_gu_mul1_v3"),
    (2, "dec_fc1_gu_pmcgx_v3"),
    (4, "dec_fc1_gu_pmul1x_v3"),
];

pub(crate) fn fused_gu_pick(
    gk2: u32,
    gbook: u32,
    uk2: u32,
    ubook: u32,
    q7x_smem: bool,
    all_books: bool,
) -> Option<Pick> {
    if (gk2, gbook) != (uk2, ubook) {
        return None;
    }
    if gbook == 6 {
        if !q7x_smem {
            return None;
        }
    } else if !all_books {
        return None;
    }
    if gk2 != 0 {
        return DEC_GU_FAST
            .iter()
            .find(|&&(code, _, _)| code == (gbook, gk2))
            .map(|&(_, entry, smem)| Pick::new(entry, smem, gbook, Some(gk2)));
    }
    DEC_GU_BOOK
        .iter()
        .find(|&&(b, _)| b == gbook)
        .map(|&(_, entry)| Pick::new(entry, (2048 + 2 * 2048) * 4, gbook, None))
}

pub(crate) fn fused_gu_ready(
    tune: &DecodeMoeTune<'_>,
    codes: [(u32, u32); 2],
    rows: usize,
    exp_gu_ctas: usize,
) -> bool {
    let [(gk2, gbook), (uk2, ubook)] = codes;
    let book_min = tune.fused_gu_books();
    let row_ok = tune.fused_gu_min_rows().is_some_and(|v| rows >= v)
        && (gbook == 6 || (book_min > 0 && rows >= book_min));
    let cta_ok = gbook == 6 || exp_gu_ctas >= tune.fused_gu_min_ctas();
    row_ok
        && cta_ok
        && fused_gu_pick(gk2, gbook, uk2, ubook, tune.q7x_smem() != 0, book_min > 0).is_some()
}
