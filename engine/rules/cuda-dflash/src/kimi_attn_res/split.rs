//! Split-H score and finish kernels of the depth attention residual.

use super::{
    F_HAS_ONORM, KarSplitCfg, KarV8Cfg, LANES, PORT, SPLIT_PART_STRIDE, base, kar_input_ok,
    kar_mix_launches, kar_mix_load, prepend_defines,
};
use crate::kit::{flag_bf16, flag_bytes, form_bf16};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Extent, GUESS, Kernel, Launch, Load, Shape, Source, Step, load_key};

/// Split-H Stage 1: multi-CTA partial `(dot, sq)` reduction.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "kimi_attn_res_split_score_cuda",
    sizes = [self.outer.most(), self.prev, self.width, self.split.splits],
    work = self.outer.most() * (self.prev + 1) * self.width,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    accepts = kar_split_score_accepts,
    emits = form.name() == "f32",
    needs = PORT.module.needs(self.group_bytes(), self.split.score_warps * LANES),
    source = kar_split_score_source(self),
    launches = kar_split_score_launches,
    load = kar_split_score_load,
    load_key = load_key((
        self.outer.most(),
        self.prev,
        self.width,
        self.flags,
        self.tune,
        self.v8,
        self.split,
    )),
    pdl,
)]
pub(super) struct KimiAttnResSplitScore {
    pub(super) outer: Extent,
    pub(super) prev: usize,
    pub(super) width: usize,
    pub(super) flags: u8,
    pub(super) tune: base::Tune,
    pub(super) v8: KarV8Cfg,
    pub(super) split: KarSplitCfg,
}

impl KimiAttnResSplitScore {
    fn group_bytes(&self) -> usize {
        (4 * (self.split.score_warps * 64 + 2)).next_multiple_of(16)
    }
}

fn kar_split_score_source(k: &KimiAttnResSplitScore) -> Source {
    let src = PORT.source(k.tune, "kar_split_score");
    prepend_defines(
        src,
        &[
            ("KAR_V8_WARPS", k.split.score_warps),
            ("KAR_V8_MIN_GROUPS", k.split.score_mg),
            ("KAR_SLOTS", k.split.score_slots),
            ("KAR_CACHE", 0),
            ("KAR_V8_J_BF16", usize::from(k.v8.j_bf16)),
            ("KAR_V8_L_BF16", usize::from(k.v8.l_bf16)),
        ],
    )
}

fn kar_split_score_accepts(k: &KimiAttnResSplitScore, input: usize, form: &dyn Stored) -> bool {
    if input > 3 {
        return false;
    }
    form_bf16(form) == Some(flag_bf16(k.flags, input as u8))
}

fn kar_split_score_launches(k: &KimiAttnResSplitScore, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.split.splits,
        down: k.outer.most(),
        threads: k.split.score_warps * LANES,
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::size(k.outer),
            Arg::count(k.prev),
            Arg::count(k.width),
            Arg::count(k.split.splits),
            Arg::count(k.flags as usize),
        ],
        shape,
    }]
}

fn kar_split_score_load(k: &KimiAttnResSplitScore, _: usize) -> Option<Load> {
    let outer = k.outer.most();
    let threads = k.split.score_warps * LANES;
    Some(Load {
        threads: outer * k.split.splits * threads,
        group: threads,
        trips: (k.prev + 1) as f64,
        reads: vec![
            flag_bytes(k.flags, 0, outer * k.prev * k.width),
            flag_bytes(k.flags, 1, outer * k.width),
            flag_bytes(k.flags, 2, k.width),
            flag_bytes(k.flags, 3, k.width),
        ],
        written: (4 * outer * k.split.splits * SPLIT_PART_STRIDE) as f64,
        flight: 256.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

/// Split-H Stage 2: softmax, weighted mix, and optional RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_onorm() { "kimi_attn_res_split_norm_cuda" } else { "kimi_attn_res_split_cuda" },
    sizes = [self.outer.most(), self.prev, self.width, self.splits],
    work = self.outer.most() * (self.prev + 1) * self.width,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    accepts = kar_split_finish_accepts,
    emits = kar_split_finish_emits,
    needs = PORT.module.needs(self.group_bytes(), self.v8.warps * LANES),
    source = kar_split_finish_source(self),
    launches = kar_split_finish_launches,
    load = kar_split_finish_load,
    load_key = load_key((
        self.outer.most(),
        self.prev,
        self.width,
        self.splits,
        self.flags,
        self.tune,
        self.v8,
    )),
    pdl,
)]
pub(super) struct KimiAttnResSplitFinish {
    pub(super) outer: Extent,
    pub(super) prev: usize,
    pub(super) width: usize,
    pub(super) splits: usize,
    pub(super) res_eps: f32,
    pub(super) out_eps: f32,
    pub(super) flags: u8,
    pub(super) tune: base::Tune,
    pub(super) v8: KarV8Cfg,
}

impl KimiAttnResSplitFinish {
    fn has_onorm(&self) -> bool {
        (self.flags & F_HAS_ONORM) != 0
    }

    fn group_bytes(&self) -> usize {
        (4 * (self.v8.warps + 34)).next_multiple_of(16)
    }
}

fn kar_split_finish_source(k: &KimiAttnResSplitFinish) -> Source {
    let src = PORT.source(k.tune, "kar_split_finish");
    prepend_defines(
        src,
        &[
            ("KAR_V8_WARPS", k.v8.warps),
            ("KAR_V8_MIN_GROUPS", k.v8.min_groups),
            ("KAR_SLOTS", k.v8.slots),
            ("KAR_CACHE", 0),
            ("KAR_V8_J_BF16", usize::from(k.v8.j_bf16)),
            ("KAR_V8_L_BF16", usize::from(k.v8.l_bf16)),
        ],
    )
}

fn kar_split_finish_accepts(k: &KimiAttnResSplitFinish, input: usize, form: &dyn Stored) -> bool {
    let part_idx = if k.has_onorm() { 5 } else { 4 };
    if input == part_idx {
        return form.name() == "f32";
    }
    kar_input_ok(k.flags, input, form)
}

fn kar_split_finish_emits(k: &KimiAttnResSplitFinish, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.flags, 5))
}

fn kar_split_finish_launches(k: &KimiAttnResSplitFinish, step: &Step) -> Vec<Launch> {
    kar_mix_launches(
        step,
        k.outer,
        [k.prev, k.width],
        k.v8.warps * LANES,
        [k.res_eps, k.out_eps],
        k.flags,
        Some(k.splits),
    )
}

fn kar_split_finish_load(k: &KimiAttnResSplitFinish, _: usize) -> Option<Load> {
    let outer = k.outer.most();
    kar_mix_load(
        k.flags,
        outer,
        k.prev,
        k.width,
        k.v8.warps * LANES,
        k.group_bytes(),
        Some((4 * outer * k.splits * SPLIT_PART_STRIDE) as f64),
    )
}
