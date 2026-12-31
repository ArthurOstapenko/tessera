//! Native Metal GQA split-K decode and FlashAttention-2 prefill.

use crate::{io_match, io_source, plain_io};
use tessera_attention::listed;
use tessera_graph::{Mask, Op, Order};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape, Step, T, Term, Tree,
};
use tessera_metal_attention::lead_args;

tessera_lower::knob_table! {
    kernel "attn_metal";
    splits, knob 1..=64, unset;
    split_goal, knob 1..=256, dynamic;
    split_min_keys = 512, knob 64..=4096;
    prefill_min_rows = 17, knob 1..=256;
}

const THREADS: usize = 256;
const TX_THREADS: usize = 128;
const BQ: usize = 16;
const BQ64: usize = 64;
const BK: usize = 32;
const TX_BK: usize = 64;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("attn_metal.metal");
const PF_TX_SOURCE: &str = include_str!("pf_tx_metal.metal");
/// Low default guess so Metal prefers native attention kernels.
const GUESS: f64 = 1.0e-12;

fn pf_bq(width: usize) -> usize {
    if width <= 128 { BQ64 } else { BQ }
}

fn pf_tx_smem(width: usize) -> usize {
    (TX_BK * (width + 8) + BQ64 * 72) * 2 + (8 * 32 + BQ64 * 3 + 1) * 4
}

macro_rules! am_row {
    ($stem:literal) => {
        [
            concat!($stem, "_f32"),
            concat!($stem, "_bf16"),
            concat!($stem, "_f16"),
            concat!($stem, "_fp8"),
            concat!($stem, "_nvfp4"),
        ]
    };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Mode {
    Prefill,
    Multi,
    Decode,
}

impl Mode {
    fn kernel_name(self) -> &'static str {
        match self {
            Self::Prefill => "attn_metal_pf",
            Self::Multi | Self::Decode => "attn_metal_dec",
        }
    }

    fn guess(self, width: usize, tensor: bool) -> f64 {
        match self {
            Self::Prefill if tensor => GUESS / 8.0,
            Self::Prefill if width <= 128 => GUESS / 2.0,
            _ => GUESS,
        }
    }

    fn smem(self, width: usize, tensor: bool, gqa16: bool) -> usize {
        match self {
            Self::Prefill if gqa16 => 0,
            Self::Prefill if tensor => pf_tx_smem(width),
            Self::Prefill => pf_smem(width),
            Self::Multi => dec_smem(width, true),
            Self::Decode => dec_smem(width, false),
        }
    }

    fn tile(self) -> bool {
        !matches!(self, Self::Decode)
    }

    fn entry(self, width: usize, form: &str, tensor: bool) -> Option<&'static str> {
        let fi = match form {
            "f32" => 0,
            "bf16" => 1,
            "f16" => 2,
            "fp8" => 3,
            "nvfp4_g16" => 4,
            _ => return None,
        };
        let row = match (self, width, tensor) {
            (Self::Prefill, 64, true) => am_row!("am_pf_tx_64"),
            (Self::Prefill, 128, true) => am_row!("am_pf_tx_128"),
            (Self::Prefill, 64, false) => am_row!("am_pf_64"),
            (Self::Prefill, 128, false) => am_row!("am_pf_128"),
            (Self::Prefill, 256, _) => am_row!("am_pf_256"),
            (Self::Multi, 128, _) => am_row!("am_dec_m128"),
            (Self::Multi, 256, _) => am_row!("am_dec_m256"),
            (Self::Decode, 64, _) => am_row!("am_dec_64"),
            (Self::Decode, 128, _) => am_row!("am_dec_128"),
            (Self::Decode, 256, _) => am_row!("am_dec_256"),
            _ => return None,
        };
        Some(row[fi])
    }
}

fn ragged_back(tree: &Tree, at: T) -> Option<usize> {
    let Term::Op(Op::Attend(a)) = &tree.node(at).term else {
        return None;
    };
    match a.mask {
        Mask::Causal => Some(u32::MAX as usize),
        Mask::Back(n) => Some(n.min(u32::MAX as u64) as usize),
        _ => None,
    }
}

fn split_kv(
    tune: Tune<'_>,
    rows: usize,
    kv_heads: usize,
    max_keys: usize,
    min_chunk: usize,
) -> usize {
    let max_splits = (max_keys / min_chunk).clamp(1, 64);
    if let Some(s) = tune.splits() {
        return s.clamp(1, max_splits);
    }
    if max_keys < tune.split_min_keys() {
        return 1;
    }
    let goal = tune.split_goal(|| if max_keys >= 8192 { 128 } else { 64 });
    goal.div_ceil((rows * kv_heads).max(1)).clamp(1, max_splits)
}

pub(crate) fn kept_params(
    layout: &'static dyn Layout,
    context: usize,
) -> Option<(usize, usize, usize, usize)> {
    (context > 0).then_some(())?;
    match (layout.page(), layout.name()) {
        (Some(p), _) if p.is_power_of_two() => {
            Some((1, context.div_ceil(p), p.trailing_zeros() as usize, p - 1))
        }
        (None, "dense") => Some((0, context, 0, 0)),
        (None, "ring") => Some((2, context, 0, 0)),
        _ => None,
    }
}

fn mma_smem(width: usize) -> usize {
    let stride = width + 8;
    (BQ * stride + BK * stride) * 2 + BQ * 36 * 6 + BQ * 20 + 128 * 4
}

fn pf_smem(width: usize) -> usize {
    let stride = width + 8;
    if width <= 128 {
        (2 * BK * stride + BQ64 * 36) * 2 + (8 * 64 + BQ64 * 3) * 4
    } else {
        mma_smem(width)
    }
}

fn dec_smem(width: usize, multi: bool) -> usize {
    if multi {
        mma_smem(width) + 1028
    } else {
        usize::from(width == 256) * 6 * width * 2 + (8 * width + 16) * 4
    }
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    seqs: usize,
    rows: usize,
    keys: Extent,
    context: usize,
    back: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    bias_stride: Option<Extent>,
    kept: &'static dyn Layout,
    kv_form: &'static dyn Stored,
    q_bf16: bool,
    out_bf16: bool,
    tensor: bool,
    gqa16: bool,
    mode: Mode,
    splits: usize,
    entry: &'static str,
}

impl Spec {
    fn seen(&self) -> usize {
        self.keys.most().min(self.back.saturating_add(1))
    }

    fn emits_bf16(&self) -> bool {
        self.splits == 1 && self.out_bf16
    }

    fn base_source(&self) -> &'static str {
        if self.tensor { PF_TX_SOURCE } else { SOURCE }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.mode.kernel_name(),
    sizes = [self.0.rows, self.0.seen(), self.0.heads, self.0.width],
    work = self.0.rows * self.0.heads * self.0.seen() * self.0.width,
    guess = self.0.mode.guess(self.0.width, self.0.tensor),
    accepts = attn_accepts,
    emits = attn_emits,
    needs = attn_needs(&self.0),
    order = Order::PerConfig,
    source = io_source(self.0.base_source(), self.0.entry, self.0.q_bf16, self.0.emits_bf16()),
    launches = attn_launches,
    load = attn_load,
    load_key = attn_load_key(&self.0),
)]
struct MetalAttn(Spec);

fn attn_load_key(s: &Spec) -> u64 {
    tessera_lower::load_key((
        [
            s.seqs,
            s.rows,
            s.keys.most(),
            s.back,
            s.heads,
            s.kv_heads,
            s.width,
            s.splits,
        ],
        s.mode,
        s.kept.name(),
        s.kv_form.name(),
        [s.q_bf16, s.out_bf16, s.tensor, s.gqa16],
    ))
}

fn attn_emits(k: &MetalAttn, form: &dyn Stored) -> bool {
    io_match(k.0.emits_bf16(), form)
}

fn attn_accepts(k: &MetalAttn, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.0.q_bf16, form),
        1 | 2 => form.name() == k.0.kv_form.name(),
        5 if k.0.bias_stride.is_none() => true,
        5 => form.name() == "f32",
        _ => !form.narrow(),
    }
}

fn attn_needs(s: &Spec) -> Needs {
    Needs {
        lanes: Lanes::OneOf(&[32]),
        group_bytes: s.mode.smem(s.width, s.tensor, s.gqa16),
        group_threads: if s.tensor { TX_THREADS } else { THREADS },
        tile: s.mode.tile(),
        compiler: true,
        msl_bfloat: s.tensor,
        tensor_ops: s.tensor,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn multi_groups(s: &Spec) -> usize {
    let gqa = s.heads / s.kv_heads;
    let q_blocks = (s.rows * gqa).div_ceil(BQ);
    let slot_groups = if s.rows == 1 { 1 } else { s.seqs };
    slot_groups * s.kv_heads * q_blocks * s.splits
}

fn attn_load(k: &MetalAttn, _: usize) -> Option<Load> {
    let s = &k.0;
    let keys = s.seen() as f64;
    let kv_eb = s.kv_form.element_bytes();
    let q_eb = if s.q_bf16 { 2 } else { 4 };
    let out_eb = if s.out_bf16 { 2 } else { 4 };
    let q_bytes = (q_eb * s.rows * s.heads * s.width) as f64;
    let out_bytes = (out_eb * s.rows * s.heads * s.width) as f64;
    let kv_pass = 2.0 * kv_eb * keys * (s.kv_heads * s.width) as f64;
    let dec_written = if s.splits == 1 {
        out_bytes
    } else {
        (4 * s.rows * s.heads * s.splits * (s.width + 2)) as f64
    };
    let dec_trips = keys / (8 * s.splits) as f64;
    let (groups, trips, kv_copies, written, trip) = match s.mode {
        Mode::Prefill if s.gqa16 => {
            let blocks = s.rows.div_ceil(4);
            let sub = s.heads / 16;
            let trip = Ops {
                tensor_flops: (4 * 64 * 16 * s.width) as f64 / TX_THREADS as f64,
                ..Ops::default()
            };
            (
                blocks * sub,
                keys / 16.0,
                (blocks * (sub / s.kv_heads)) as f64,
                out_bytes,
                trip,
            )
        }
        Mode::Prefill => {
            let bq = pf_bq(s.width);
            let bk = if s.tensor { TX_BK } else { BK };
            let blocks = s.rows.div_ceil(bq);
            let th = if s.tensor { TX_THREADS } else { THREADS };
            let trip = if s.tensor {
                Ops {
                    tensor_flops: (4 * bq * bk * s.width) as f64 / th as f64,
                    ..Ops::default()
                }
            } else {
                Ops::default()
            };
            (
                blocks * s.heads,
                keys / bk as f64,
                blocks as f64,
                out_bytes,
                trip,
            )
        }
        Mode::Multi => (
            multi_groups(s),
            dec_trips,
            s.seqs.min(s.rows) as f64,
            dec_written,
            Ops::default(),
        ),
        Mode::Decode => {
            let g_chunks = (s.heads / s.kv_heads).div_ceil(6);
            // Keys stream without barriers, so loads hide the math.
            let trip = Ops {
                loads: (2 * s.width.div_ceil(128)) as f64,
                fresh: 1.0,
                width: 4.0 * kv_eb,
                ..Ops::default()
            };
            (
                s.rows * s.kv_heads * s.splits,
                dec_trips,
                (s.rows * g_chunks) as f64,
                dec_written,
                trip,
            )
        }
    };
    let th = if s.tensor { TX_THREADS } else { THREADS };
    Some(Load {
        threads: groups * th,
        group: th,
        trips,
        trip,
        reads: vec![q_bytes, kv_pass * kv_copies],
        written,
        flight: 256.0,
        group_bytes: s.mode.smem(s.width, s.tensor, s.gqa16) as f64,
    })
}

fn attn_launches(k: &MetalAttn, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(s.kept, s.context).expect("checked kept layout");
    let page_table = step
        .kept(s.kept)
        .into_iter()
        .next()
        .unwrap_or_else(|| step.read(3));
    let across = match s.mode {
        Mode::Prefill if s.gqa16 => s.rows.div_ceil(4) * (s.heads / 16),
        Mode::Prefill => s.rows.div_ceil(pf_bq(s.width)) * s.heads,
        Mode::Multi => multi_groups(s),
        Mode::Decode => s.rows * s.kv_heads * s.splits,
    };
    let mut args = lead_args(step, 5, page_table, &s.scale, s.rows, s.keys);
    args.extend([
        Arg::count(s.heads),
        Arg::count(s.kv_heads),
        Arg::count(s.splits),
        Arg::count(kept_mode),
        Arg::count(kept_param),
        Arg::count(page_shift),
        Arg::count(page_mask),
        Arg::count(s.seqs),
        step.read(5),
        s.bias_stride.map_or(Arg::count(0), Arg::size),
        Arg::count(s.back),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: if s.tensor { TX_THREADS } else { THREADS },
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "attn_metal_reduce",
    source = io_source(SOURCE, "am_dec_reduce", false, self.out_bf16),
    order = Order::PerConfig,
    sizes = [self.lists, self.splits, self.width],
    work = self.lists * self.splits * self.width,
    guess = GUESS,
    emits = combine_emits,
    accepts = f32_only_in,
    needs = combine_needs(),
    load = combine_load,
    load_key = tessera_lower::load_key((self.lists, self.splits, self.width, self.out_bf16)),
    launches = combine_launches,
)]
pub(crate) struct MetalAttnCombine {
    pub(crate) lists: usize,
    pub(crate) splits: usize,
    pub(crate) width: usize,
    pub(crate) out_bf16: bool,
}

fn combine_emits(c: &MetalAttnCombine, form: &dyn Stored) -> bool {
    io_match(c.out_bf16, form)
}

fn f32_only_in(_: &MetalAttnCombine, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn combine_needs() -> Needs {
    Needs {
        lacks: LACKS,
        compiler: true,
        lanes: Lanes::OneOf(&[32]),
        group_threads: THREADS,
        ..Needs::default()
    }
}

fn combine_load(c: &MetalAttnCombine, _: usize) -> Option<Load> {
    let part = 4 * c.lists * c.splits * (c.width + 2);
    let out = if c.out_bf16 { 2 } else { 4 } * c.lists * c.width;
    Some(Load {
        threads: c.lists * THREADS,
        group: THREADS,
        trips: c.splits as f64,
        reads: vec![part as f64],
        written: out as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn combine_launches(c: &MetalAttnCombine, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(c.lists),
        Arg::count(c.splits),
        Arg::count(c.width),
    ];
    let shape = Shape::Grid {
        across: c.lists,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let back = ragged_back(tree, at)?;
    let (s, [q, k, v, _, slots, positions, _, _, slot_bias]) = listed::site(tree, at)?;
    if !s.ragged
        || s.from_list
        || s.sink_mode > 0
        || s.rel_win > 0
        || s.width == 0
        || s.kv_heads == 0
        || !s.heads.is_multiple_of(s.kv_heads)
        || !plain_io(s.q_form)
        || !plain_io(s.out_form)
    {
        return None;
    }
    let kv_form = tree.node(k).form;
    if tree.node(v).form.name() != kv_form.name() {
        return None;
    }
    if s.bias_stride.is_some() && tree.node(slot_bias).form.name() != "f32" {
        return None;
    }
    let (heads, kv_heads, width, seqs) = (s.heads, s.kv_heads, s.width, s.seqs);
    let rows = (s.len / width) / heads;
    let (kept, context, bias_stride) = (s.kept, s.context, s.bias_stride);
    let (q_bf16, out_bf16) = (s.q_form.name() == "bf16", s.out_form.name() == "bf16");
    kept_params(kept, context)?;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let gqa = heads / kv_heads;
    let pf_min = tune.prefill_min_rows();
    let native_bf16 = tessera_lower::metal_native_bf16(&tree.chip);
    // Non-Metal-4 Apple9+ defers width-128 f32/bf16 ring and dense prefill.
    if native_bf16
        && !tree.tensor_ops
        && bias_stride.is_none()
        && width == 128
        && matches!(kv_form.name(), "f32" | "bf16")
        && ((rows >= pf_min && kept.name() == "dense") || kept.name() == "ring")
    {
        return None;
    }
    let multi_128 = width == 128
        && gqa >= 8
        && (1..=128).contains(&rows)
        && (rows == 1 || seqs <= rows * 4)
        && (rows < pf_min || (rows <= 32 && gqa >= 16 && pf_min == 17));
    let mode = if multi_128 {
        Mode::Multi
    } else if rows >= pf_min {
        Mode::Prefill
    } else if (2..=32).contains(&rows) && width == 256 && gqa == 6 && seqs <= rows * 4 {
        Mode::Multi
    } else {
        Mode::Decode
    };
    let tensor = mode == Mode::Prefill && tree.tensor_ops && width <= 128;
    let gqa16 = tensor
        && width == 128
        && kv_form.name() == "bf16"
        && gqa >= 16
        && gqa.is_multiple_of(16)
        && match (kept.page(), kept.name()) {
            (Some(p), _) => p >= 16,
            (None, "dense") => true,
            (None, "ring") => context.is_multiple_of(16),
            _ => false,
        };
    let entry = if gqa16 {
        "am_pf_g16_bf16"
    } else {
        mode.entry(width, kv_form.name(), tensor)?
    };
    let keys = tree.node(k).extents[1];
    let seen = keys.most().min(back.saturating_add(1));
    let splits = match mode {
        Mode::Prefill => 1,
        Mode::Multi => {
            let q_blocks = (rows * gqa).div_ceil(BQ);
            let min_chunk = if width == 128 && seen <= 2048 {
                128
            } else {
                256
            };
            split_kv(tune, q_blocks, kv_heads, seen, min_chunk)
        }
        Mode::Decode => split_kv(tune, rows, kv_heads, seen, 256),
    };
    let spec = Spec {
        seqs,
        rows,
        keys,
        context,
        back,
        heads,
        kv_heads,
        width,
        scale: s.scale,
        bias_stride,
        kept,
        kv_form,
        q_bf16,
        out_bf16,
        tensor,
        gqa16,
        mode,
        splits,
        entry,
    };
    let out_len = rows * heads * width;
    if splits == 1 {
        Some(vec![Draft::new(
            MetalAttn(spec),
            [q, k, v, slots, positions, slot_bias],
            out_len,
        )])
    } else {
        let lists = rows * heads;
        let part_len = lists * splits * (width + 2);
        let combine = MetalAttnCombine {
            lists,
            splits,
            width,
            out_bf16,
        };
        Some(vec![
            Draft::new(
                MetalAttn(spec),
                [
                    Read::Node(q),
                    Read::Node(k),
                    Read::Node(v),
                    Read::Node(slots),
                    Read::Node(positions),
                    Read::Node(slot_bias),
                ],
                part_len,
            ),
            Draft::new(combine, [Read::Draft(0)], out_len),
        ])
    }
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!("attn_metal", propose, why = why, lacks = LACKS);
