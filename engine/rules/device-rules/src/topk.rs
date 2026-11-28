//! Split-width CUDA radix top-k for wide rows.

use crate::flatten_cuda;
use tessera_device::{CUDA_LACKS, cuda_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    ByBackend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, sites,
};

const KERNEL: &str = include_str!("topk.cu");
const BINS: usize = 2048;
const THREADS: usize = 256;
const MAX_SPLITS: usize = 64;
const CAND_CAP: usize = 65536;
const HDR: usize = 4 + 2 * MAX_SPLITS;
const MIN_K: usize = 33;
const MAX_K: usize = 2048;
const MIN_WIDTH: usize = 4096;
const MIN_ROW_ROWS: usize = 64;
const MIN_ROW_WIDTH: usize = 16_384;
const HIST_SMEM: usize = BINS * 4;
const FILTER_SMEM: usize = (THREADS + 24) * 4;
const FINISH_SMEM: usize = (2048 * 2 + BINS + THREADS + 16) * 4;
const ROW_SMEM: usize = (3840 * 2 + THREADS + 26) * 4;

tessera_lower::knob!("fast_top_k", "target_ctas", 1, 1024);
tessera_lower::knob!("fast_top_k", "splits", 1, 64);
tessera_lower::knob!("fast_top_k", "min_width", 1024, 1_048_576);

fn topk_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| flatten_cuda("topk.kernel", KERNEL)),
        entry,
    }
}

fn cand_stride(k: usize) -> usize {
    HDR + 2 * k + 2 * CAND_CAP
}

fn cuda_needs(smem: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem,
        group_threads: THREADS,
        compiler: true,
        lacks: CUDA_LACKS,
        ..Needs::default()
    }
}

fn u32_only<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn f32_input<K>(_: &K, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn filter_accepts(_: &TopkFilter, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == "f32"
    } else {
        form.name() == "u32"
    }
}

fn finish_accepts(_: &TopkFinish, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == "f32"
    } else {
        form.name() == "u32"
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_top_k_hist",
    sizes = [self.rows, self.width, self.splits],
    accepts = f32_input,
    emits = u32_only,
    work = self.rows * self.width,
    needs = cuda_needs(HIST_SMEM),
    order = Order::PerConfig,
    source = topk_source("tessera_topk_hist"),
    launches = hist_launches,
    load = hist_load, load_key = tessera_lower::load_key((self.rows, self.width, self.splits)),
    unproven,
)]
struct TopkHist {
    rows: usize,
    width: usize,
    splits: usize,
}

fn grid_load(
    groups: usize,
    trips: f64,
    flight: f64,
    read_words: &[usize],
    written_words: usize,
) -> Option<Load> {
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        flight,
        written: (4 * written_words) as f64,
        ..Load::default()
    };
    load.reads = read_words.iter().map(|&w| (4 * w) as f64).collect();
    Some(load)
}

fn grid_launch(step: &Step, across: usize, down: usize, counts: &[usize]) -> Vec<Launch> {
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    vec![Launch::plain(step, counts, shape)]
}

fn hist_load(k: &TopkHist, _: usize) -> Option<Load> {
    let groups = k.rows * k.splits;
    let trips = k.width.div_ceil(k.splits * THREADS * 4) as f64;
    grid_load(groups, trips, 1024.0, &[k.rows * k.width], groups * BINS)
}

fn hist_launches(k: &TopkHist, step: &Step) -> Vec<Launch> {
    grid_launch(step, k.splits, k.rows, &[k.rows, k.width, k.splits])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_top_k_filter",
    sizes = [self.rows, self.width, self.k, self.splits],
    accepts = filter_accepts,
    emits = u32_only,
    work = self.rows * self.width,
    needs = cuda_needs(FILTER_SMEM),
    order = Order::PerConfig,
    source = topk_source("tessera_topk_filter"),
    launches = filter_launches,
    load = filter_load, load_key = tessera_lower::load_key((self.rows, self.width, self.k, self.splits)),
    unproven,
)]
struct TopkFilter {
    rows: usize,
    width: usize,
    k: usize,
    splits: usize,
}

fn filter_load(k: &TopkFilter, _: usize) -> Option<Load> {
    let groups = k.rows * k.splits;
    let trips = k.width.div_ceil(k.splits * THREADS * 4) as f64;
    grid_load(
        groups,
        trips,
        1024.0,
        &[k.rows * k.width, groups * BINS],
        k.rows * (HDR + 2 * k.k + 2048),
    )
}

fn filter_launches(k: &TopkFilter, step: &Step) -> Vec<Launch> {
    grid_launch(step, k.splits, k.rows, &[k.rows, k.width, k.k, k.splits])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_top_k",
    sizes = [self.rows, self.width, self.k, self.splits, self.first, self.whole],
    accepts = finish_accepts,
    emits = u32_only,
    work = self.rows * self.k * 12,
    needs = cuda_needs(FINISH_SMEM),
    order = Order::PerConfig,
    source = topk_source("tessera_topk_finish"),
    launches = finish_launches,
    load = finish_load, load_key = tessera_lower::load_key((self.rows, self.width, self.k, self.splits, self.first, self.whole)),
    unproven,
)]
struct TopkFinish {
    rows: usize,
    width: usize,
    k: usize,
    splits: usize,
    first: usize,
    whole: usize,
}

fn finish_load(k: &TopkFinish, _: usize) -> Option<Load> {
    grid_load(
        k.rows,
        32.0,
        256.0,
        &[k.rows * (HDR + 2 * k.k + 2048)],
        k.rows * k.k,
    )
}

fn finish_launches(k: &TopkFinish, step: &Step) -> Vec<Launch> {
    grid_launch(
        step,
        k.rows,
        1,
        &[k.rows, k.width, k.k, k.splits, k.first, k.whole],
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_top_k_row",
    sizes = [self.rows, self.width, self.k, self.first, self.whole],
    accepts = f32_input,
    emits = u32_only,
    work = self.rows * (self.width * 2 + self.k * 12),
    needs = cuda_needs(ROW_SMEM),
    order = Order::PerConfig,
    source = topk_source("tessera_topk_row"),
    launches = row_launches,
    load = row_load, load_key = tessera_lower::load_key((self.rows, self.width, self.k, self.first, self.whole)),
    unproven,
)]
struct TopkRow {
    rows: usize,
    width: usize,
    k: usize,
    first: usize,
    whole: usize,
}

fn row_load(k: &TopkRow, _: usize) -> Option<Load> {
    let trips = (k.width * 2).div_ceil(THREADS * 4) as f64;
    grid_load(
        k.rows,
        trips,
        1024.0,
        &[k.rows * k.width, k.rows * k.width],
        k.rows * k.k,
    )
}

fn row_launches(k: &TopkRow, step: &Step) -> Vec<Launch> {
    grid_launch(step, k.rows, 1, &[k.rows, k.width, k.k, k.first, k.whole])
}

pub(crate) fn check_topk(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k,
        first,
        whole,
    } = tree.site(at)?;
    if !(MIN_K..=MAX_K).contains(&k) || rows == 0 || width <= k {
        return None;
    }
    let min_width = tree
        .knobs
        .get("fast_top_k", "min_width")
        .unwrap_or(MIN_WIDTH);
    if width < min_width {
        return None;
    }
    if tree.node(x).form.name() != "f32" {
        return Some(Err(format!(
            "input form {} (requires f32)",
            tree.node(x).form.name()
        )));
    }
    let target = tree.knobs.get("fast_top_k", "target_ctas").unwrap_or(128);
    let max_splits = (width / 2048).clamp(1, MAX_SPLITS);
    let splits = tree
        .knobs
        .get("fast_top_k", "splits")
        .unwrap_or_else(|| (target / rows).clamp(1, max_splits.min(32)))
        .clamp(1, max_splits);
    if splits < 2 {
        if rows < MIN_ROW_ROWS || width < MIN_ROW_WIDTH {
            return None;
        }
        let row = TopkRow {
            rows,
            width,
            k,
            first,
            whole,
        };
        return Some(Ok(vec![Draft::new(row, [Read::Node(x)], rows * k)]));
    }
    let hist = TopkHist {
        rows,
        width,
        splits,
    };
    let filter = TopkFilter {
        rows,
        width,
        k,
        splits,
    };
    let finish = TopkFinish {
        rows,
        width,
        k,
        splits,
        first,
        whole,
    };
    let hist_len = rows * splits * BINS;
    let cand_len = rows * cand_stride(k);
    Some(Ok(vec![
        Draft::new(hist, [Read::Node(x)], hist_len),
        Draft::new(filter, [Read::Node(x), Read::Draft(0)], cand_len),
        Draft::new(finish, [Read::Node(x), Read::Draft(1)], rows * k),
    ]))
}

cuda_rule!("fast_top_k", check = check_topk);
