//! Blackwell FP8 GQA2x long-context ragged prefill attention.

use crate::decode::{RaggedMeta, decode_row_cap, decode_target, parse_ragged_all, sunk_args};
use crate::{LANES, needs};
use tessera_device::{Backend, cuda_rule};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const CUDA_GQA_KERNEL: &str = include_str!("sunk_gqa.cu");
const GQA_THREADS: usize = 4 * LANES;
const MERGE_THREADS: usize = 64;
const GQA_BQR: usize = 16;
const GQA_TILE: usize = 8;
const GQA_BK: usize = 64;
const GQA_SMEM: usize = 49_728;
const GQA_PART_WORDS: usize = 66;
const GQA_MIN_RATIO: usize = 8;

tessera_lower::knob_table! {
    kernel "flash_sunk_gqa_cuda" as GqaTune;
    splits, knob 1..=8, unset;
    min_seen = 65_536, knob 0..=1_048_576;
    min_seen = 6_144, rows 65..=256, chip "sm_121";
}

tessera_device::device_module!(
    pub cuda_sunk_gqa_source,
    cuda_sunk_gqa_source_with = Cuda("sunk_gqa.kernel", CUDA_GQA_KERNEL, crate::LOCAL; lanes = crate::LANE_COUNTS)
);

fn gqa_entry(splits: usize, x_bf16: bool, y_bf16: bool) -> &'static str {
    if splits > 1 {
        if x_bf16 {
            "cuda_flash_sunk_gqa_128_fp8_split_xbf16"
        } else {
            "cuda_flash_sunk_gqa_128_fp8_split"
        }
    } else {
        xy_entry!(suffix "cuda_flash_sunk_gqa_128_fp8", x_bf16, y_bf16).unwrap()
    }
}

fn merge_entry(y_bf16: bool) -> &'static str {
    if y_bf16 {
        "cuda_flash_sunk_gqa_128_merge_ybf16"
    } else {
        "cuda_flash_sunk_gqa_128_merge"
    }
}

fn pick_splits(groups: usize, seen: usize, units: usize) -> usize {
    let wave = (units.max(1) * 2).max(1);
    let key_cap = (seen / 2048).clamp(1, 8);
    if groups < wave {
        return wave.div_ceil(groups.max(1)).min(key_cap).max(1);
    }
    let fill = |s: usize| {
        let tot = groups * s;
        tot as f64 / (tot.div_ceil(wave) * wave) as f64
    };
    let base = fill(1);
    let (mut best, mut best_f) = (1usize, base);
    for s in 2..=3.min(key_cap) {
        let f = fill(s);
        if f > best_f + 0.01 && f > base + 0.05 {
            best = s;
            best_f = f;
        }
    }
    best
}

#[derive(Clone, Copy, Debug)]
struct GqaSpec {
    m: RaggedMeta,
    entry: &'static str,
    splits: usize,
}

impl GqaSpec {
    fn g_groups(&self) -> usize {
        (self.m.heads / self.m.kv_heads).div_ceil(GQA_TILE)
    }

    fn blocks(&self) -> usize {
        self.m.rows.most().div_ceil(GQA_BQR) * self.g_groups() * self.m.kv_heads
    }

    fn source(&self, entry: &'static str) -> Source {
        cuda_sunk_gqa_source_with(
            self.m.lanes,
            entry,
            [("CS_NO_REL", 1usize), ("CS_NO_BIAS", 1usize)],
        )
    }
}

fn gqa_emits(k: &FlashGqa, form: &dyn Stored) -> bool {
    if k.0.splits > 1 {
        form.name() == F32_FORM.name()
    } else {
        crate::io_form(k.0.m.y_bf16, form)
    }
}

fn gqa_needs() -> Needs {
    Needs {
        dynamic_shared: GQA_SMEM,
        fp16_tile: true,
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, GQA_THREADS)
    }
}

fn gqa_load(k: &FlashGqa, len: usize) -> Option<Load> {
    let m = &k.0.m;
    let groups = k.0.blocks() * k.0.splits;
    let seen = m.seen();
    let trips = seen.div_ceil(GQA_BK * k.0.splits) as f64;
    let q_bytes = (if m.x_bf16 { 2 } else { 4 } * len) as f64;
    let gqa_groups = m.rows.most().div_ceil(GQA_BQR) * (m.heads / m.kv_heads).div_ceil(GQA_TILE);
    let kv_bytes = (m.kv_form.bytes(seen * m.kv_heads * m.width) * gqa_groups) as f64;
    let out_bytes = if k.0.splits > 1 {
        (4 * m.rows.most() * m.heads * k.0.splits * GQA_PART_WORDS) as f64
    } else {
        (if m.y_bf16 { 2 } else { 4 } * len) as f64
    };
    let mut load = Load {
        threads: groups * GQA_THREADS,
        group: GQA_THREADS,
        trips,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: out_bytes,
        flight: 1024.0,
        group_bytes: GQA_SMEM as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn gqa_launches(k: &FlashGqa, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let m = &s.m;
    let sink = if s.splits > 1 { 0 } else { m.sink_mode };
    let args = sunk_args(m, step, Some(s.splits), sink);
    let shape = Shape::Grid {
        across: s.blocks(),
        down: s.splits,
        threads: GQA_THREADS,
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_sunk_gqa_cuda",
    sizes = vec![self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.18,
    accepts = self.0.m.accepts(input, form),
    emits = gqa_emits,
    needs = gqa_needs(),
    order = Order::PerConfig,
    source = self.0.source(self.0.entry),
    launches = gqa_launches,
    load = gqa_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.x_bf16,
        self.0.m.y_bf16,
        self.0.splits,
    )),
)]
struct FlashGqa(GqaSpec);

fn merge_accepts(k: &GqaMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.m.sink_mode == 0 => true,
        _ => form.name() == F32_FORM.name(),
    }
}

fn merge_emits(k: &GqaMerge, form: &dyn Stored) -> bool {
    crate::io_form(k.0.m.y_bf16, form)
}

fn merge_launches(k: &GqaMerge, step: &Step) -> Vec<Launch> {
    let m = &k.0.m;
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::size(m.rows),
        Arg::count(m.heads),
        Arg::count(k.0.splits),
        Arg::count(m.sink_mode),
    ];
    let shape = Shape::Grid {
        across: m.rows.most() * m.heads,
        down: 1,
        threads: MERGE_THREADS,
    };
    vec![Launch { args, shape }]
}

fn merge_load(k: &GqaMerge, len: usize) -> Option<Load> {
    let m = &k.0.m;
    let lists = m.rows.most() * m.heads;
    let read = (4 * lists * k.0.splits * GQA_PART_WORDS) as f64;
    let written = (if m.y_bf16 { 2 } else { 4 } * len) as f64;
    Some(Load {
        threads: lists * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: k.0.splits as f64,
        reads: vec![read],
        written,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_sunk_gqa_merge",
    sizes = vec![self.0.m.rows.most(), self.0.m.heads, self.0.splits],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.width * self.0.splits,
    guess = GUESS * 0.02,
    accepts = merge_accepts,
    emits = merge_emits,
    needs = needs(Backend::Cuda, 0, MERGE_THREADS),
    order = Order::PerConfig,
    source = self.0.source(merge_entry(self.0.m.y_bf16)),
    launches = merge_launches,
    load = merge_load,
    load_key = load_key((self.0.m.rows, self.0.m.heads, self.0.m.y_bf16, self.0.splits, self.0.m.sink_mode)),
)]
struct GqaMerge(GqaSpec);

fn check_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if !crate::sm_number(&tree.chip).is_some_and(|sm| sm >= 120) {
        return None;
    }
    let (m, reads) = match parse_ragged_all(tree, at, true, false, true)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let gqa = m.heads / m.kv_heads;
    if m.width != 128
        || m.kv_form.name() != "fp8"
        || gqa < GQA_MIN_RATIO
        || m.rel_win > 0
        || m.bias_stride.is_some()
        || m.picks > 0
    {
        return None;
    }
    let rows_n = m.rows.most();
    let bf16_compute = tree.compute_at(at) == Compute::Bf16;
    let min_rows = decode_row_cap(tree, &m, true, bf16_compute);
    if rows_n < min_rows {
        return None;
    }
    let tune = GqaTune::at(&tree.knobs, decode_target(tree, rows_n));
    if m.seen() < tune.min_seen() {
        return None;
    }
    let groups = rows_n.div_ceil(GQA_BQR) * gqa.div_ceil(GQA_TILE) * m.kv_heads;
    let splits = tune
        .splits()
        .unwrap_or_else(|| pick_splits(groups, m.seen(), tree.units));
    let entry = gqa_entry(splits, m.x_bf16, m.y_bf16);
    let spec = GqaSpec { m, entry, splits };
    let lists = rows_n * m.heads;
    let out_len = lists * m.width;
    if splits == 1 {
        Some(Ok(vec![Draft::new(FlashGqa(spec), reads, out_len)]))
    } else {
        let parts = lists * splits * GQA_PART_WORDS;
        let merge = vec![Read::Draft(0), Read::Node(reads[5])];
        Some(Ok(vec![
            Draft::new(FlashGqa(spec), reads, parts),
            Draft::new(GqaMerge(spec), merge, out_len),
        ]))
    }
}

cuda_rule!("flash_sunk_gqa_cuda", check = check_gqa);
