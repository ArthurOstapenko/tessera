use super::TARGET_GROUPS;
use tessera_graph::DimName;
use tessera_lower::module::Target;
use tessera_lower::{Knobs, Tree};

pub fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

#[derive(Clone, Copy)]
enum DtrTuneInner<'a> {
    Mma(MmaTune<'a>),
    Turned(TurnedTune<'a>),
}

/// Dense trellis tuning knobs.
#[derive(Clone, Copy)]
pub struct DtrTune<'a>(DtrTuneInner<'a>);

/// Both dense knob tables and the `DtrTune` readers.
macro_rules! dtr_knobs {
    (@ret) => { usize };
    (@ret unset) => { Option<usize> };
    ($($name:ident $(= $default:expr)?, knob $range:expr $(, $unset:ident)?;)*
     $(@chip $($cname:ident = $cval:expr, chip $chip:literal;)*)?) => {
        tessera_registry::knob_table! {
            kernel "trellis_mma" as MmaTune;
            $($name $(= $default)?, knob $range $(, $unset)?;)*
            $($($cname = $cval, chip $chip;)*)?
        }
        tessera_registry::knob_table! {
            kernel "trellis_turned" as TurnedTune;
            $($name $(= $default)?, knob $range $(, $unset)?;)*
            $($($cname = $cval, chip $chip;)*)?
        }
        impl<'a> DtrTune<'a> {
            $(pub fn $name(self) -> dtr_knobs!(@ret $($unset)?) {
                match self.0 {
                    DtrTuneInner::Mma(t) => t.$name(),
                    DtrTuneInner::Turned(t) => t.$name(),
                }
            })*
        }
    };
}

dtr_knobs! {
    splits, knob 1..=16, unset;
    split_max_rows = 32, knob 1..=64;
    small_rows = 2, knob 1..=16;
    mid_rows = 16, knob 2..=64;
    target_small = TARGET_GROUPS, knob 1..=1024;
    target_mid = TARGET_GROUPS, knob 1..=1024;
    target_large = 96, knob 1..=1024;
    split_cap_mid = 16, knob 1..=16;
    split_cap_large = 8, knob 1..=16;
    no_split_min_ob = 0, knob 0..=1024;
    no_split_max_rows = 7, knob 1..=64;
    tile_rows, knob 8..=32, unset;
    tile8_max_rows = 8, knob 1..=32;
    tile16_max_rows = 16, knob 1..=64;
    prefill_min_rows = 17, knob 1..=1024;
    prefill_tile, knob 32..=128, unset;
    prefill_tile32_max_rows = 32, knob 1..=128;
    prefill_wide_rows = 64, knob 32..=2048;
    prefill_wide_cols = 2048, knob 128..=65536;
    prefill_large_rows = 128, knob 64..=2048;
    prefill_min_groups = 48, knob 1..=1024;
    prefill_t128_tail_min = 0, knob 0..=1024;
    prefill_t64_wave_max = 0, knob 0..=1024;
    prefill_swizzle = 16, knob 1..=64;
    min_blocks, knob 1..=16, unset;
    t8_min_blocks, knob 1..=16, unset;
    t16_min_blocks, knob 1..=16, unset;
    prep_min_blocks, knob 1..=16, unset;
    reduce_min_blocks, knob 1..=16, unset;
    mx8_f16 = 0, knob 0..=1;
    @chip
    prefill_min_groups = 1, chip "sm_120";
    prefill_min_groups = 16, chip "sm_121";
    prefill_t128_tail_min = 48, chip "sm_121";
    prefill_t64_wave_max = 144, chip "sm_121";
    target_small = 96, chip "sm_121";
    target_mid = 96, chip "sm_121";
    no_split_min_ob = 48, chip "sm_121";
    prefill_swizzle = 8, chip "sm_121";
}

tessera_registry::knob_table! {
    kernel "trellis_pre_sk" as PreSkTune;
    splits, knob 1..=16, unset;
    min_ibs = 8, knob 2..=64;
    max_base = 32, knob 1..=1024;
    mid_base = 16, knob 1..=256;
    target = 96, knob 1..=1024;
    cap_small = 8, knob 1..=16;
    cap_t128 = 4, knob 1..=16;
    cap = 6, knob 1..=16;
    max_base = 256, chip "sm_120";
    mid_base = 64, chip "sm_120";
    target = 384, chip "sm_120";
    cap_t128 = 6, chip "sm_120";
    max_base = 48, chip "sm_121";
    mid_base = 8, chip "sm_121";
    target = 192, chip "sm_121";
    cap_t128 = 3, chip "sm_121";
}

tessera_registry::knob_table! {
    kernel "picked_trellis" as PickedTune;
    chunk, knob 1..=4, unset;
    min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    group_min_rows = 32, knob 8..=512;
    group_bm32_per_expert = 12, knob 1..=256;
    group_bm16_per_expert = 4, knob 1..=256;
    pre_min_rows, knob 64..=65536, dynamic;
    pre_min_rows_per_expert = 24, knob 1..=1024;
    pre_bm, knob 64..=128, unset;
    pre_bm_rows_per_expert = 96, knob 1..=4096;
    prep_min_blocks, knob 1..=16, unset;
    pre_min_blocks, knob 1..=16, unset;
    evict, knob 0..=1, unset;
    split_k, knob 1..=8, unset;
    split_k_max_blocks = 0, knob 0..=1024;
    reduce_min_blocks, knob 1..=16, unset;
    pf_min_blocks, knob 1..=4, unset;
    one_slot = 0, knob 0..=1;
    group_min_blocks, knob 1..=8, unset;
    cast_min_blocks, knob 1..=8, unset;
    group_min_rows = 12, chip "sm_121";
}

impl<'a> DtrTune<'a> {
    pub fn at(knobs: &'a Knobs, target: Target<'a>, rule: &str) -> Self {
        if rule == "trellis_turned" {
            Self(DtrTuneInner::Turned(TurnedTune::at(knobs, target)))
        } else {
            Self(DtrTuneInner::Mma(MmaTune::at(knobs, target)))
        }
    }
}

/// Prefill split-K override from `trellis_pre_sk` knobs.
pub fn pre_sk_splits(knobs: &Knobs, target: Target<'_>) -> Option<usize> {
    PreSkTune::at(knobs, target).splits()
}
