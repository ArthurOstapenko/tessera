//! CUDA tree-topology GQA/MHA attention (head_dim <= 256, sinks, split-K, F32/BF16/FP8).

use crate::common::{
    LOCAL, TreeAttendSite, form_bf16, io_match, kept_stride, match_tree_attend, page_shift,
    split_count,
};
use crate::cuda_mla::CudaTreeAttnReduce;
use tessera_codegen::kept::Layout;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree,
};

const GQA_THREADS: usize = 128;

tessera_device::device_module!(
    tree_gqa_text = Cuda("tree_gqa.cu", include_str!("tree_gqa.cu"), LOCAL)
);

fn gqa_entry(kv_name: &str) -> Option<&'static str> {
    match kv_name {
        "fp8" => Some("tree_gqa_attend_fp8"),
        "bf16" => Some("tree_gqa_attend_bf16"),
        "f32" => Some("tree_gqa_attend_f32"),
        _ => None,
    }
}

fn gqa_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| tree_gqa_text()),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_gqa_attend",
    sizes = [self.rows, self.heads, self.k_dim, self.v_dim],
    work = self.rows * self.heads * self.keys.most() * self.k_dim,
    guess = GUESS * 0.18,
    accepts = gqa_accepts,
    emits = gqa_emits,
    needs = needs(Backend::Cuda, 0, GQA_THREADS),
    order = Order::PerConfig,
    source = gqa_source(self.entry),
    launches = gqa_launches,
    load = gqa_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.heads, self.kv_heads, self.k_dim, self.v_dim, self.keys),
        (self.context, self.picks, self.from_list, self.splits, self.kept.name()),
        (self.kv_form.name(), self.q_bf16, self.sink_bf16, self.y_bf16),
    )),
)]
struct CudaTreeGqaAttend {
    rows: usize,
    heads: usize,
    kv_heads: usize,
    k_dim: usize,
    v_dim: usize,
    keys: Extent,
    context: usize,
    picks: usize,
    from_list: bool,
    back_win: u32,
    splits: usize,
    scale: f32,
    sink_mode: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    kv_form: &'static dyn Stored,
    q_bf16: bool,
    sink_bf16: bool,
    y_bf16: bool,
    entry: &'static str,
}

fn gqa_accepts(k: &CudaTreeGqaAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        6 => io_match(k.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn gqa_emits(k: &CudaTreeGqaAttend, form: &dyn Stored) -> bool {
    if k.splits > 1 {
        form.name() == F32_FORM.name()
    } else {
        io_match(k.y_bf16, form)
    }
}

fn gqa_load(k: &CudaTreeGqaAttend, _: usize) -> Option<Load> {
    let across = k.rows * k.heads.div_ceil(4);
    let kv_rows = if k.from_list { k.picks } else { k.keys.most() };
    let kv_bytes = k
        .kv_form
        .bytes(k.rows * k.kv_heads * kv_rows * (k.k_dim + k.v_dim)) as f64;
    let out_bytes = (if k.splits > 1 {
        4 * k.rows * k.heads * k.splits * (k.v_dim + 2)
    } else {
        (if k.y_bf16 { 2 } else { 4 }) * k.rows * k.heads * k.v_dim
    }) as f64;
    Some(Load {
        threads: across * k.splits * GQA_THREADS,
        group: GQA_THREADS,
        trips: (kv_rows / k.splits.max(1)).max(1) as f64,
        reads: vec![kv_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn gqa_launches(k: &CudaTreeGqaAttend, step: &Step) -> Vec<Launch> {
    let across = k.rows * k.heads.div_ceil(4);
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(4));
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::KeptHost(step.reads[1]),
        Arg::KeptHost(step.reads[2]),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.k_dim),
        Arg::count(k.v_dim),
        Arg::count(k.picks),
        Arg::count(usize::from(k.from_list)),
        Arg::count(k.back_win as usize),
        Arg::count(k.splits),
        table,
        Arg::count(page_shift(k.kept)),
        Arg::count(k.sink_mode),
        Arg::count(usize::from(k.q_bf16)),
        Arg::count(usize::from(k.sink_bf16)),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across,
        down: k.splits,
        threads: GQA_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_tree_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, false)?;
    if s.k_dim > 256 || s.v_dim > 256 || s.k_form.name() != s.v_form.name() {
        return None;
    }
    let entry = gqa_entry(s.k_form.name())?;
    let q_bf16 = form_bf16(s.q_form)?;
    let sink_bf16 = form_bf16(s.sink_form)?;
    let y_bf16 = form_bf16(s.out_form)?;
    let (context, kept) = kept_stride(s.kept, s.context)?;
    let keys_hint = if s.ids.is_some() {
        s.picks
    } else {
        s.keys.most()
    };
    let splits = split_count(s.rows, s.heads, keys_hint, 4);
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, s.v, ids, s.slots, s.positions, sinks, s.tree_meta];

    let attend = CudaTreeGqaAttend {
        rows: s.rows,
        heads: s.heads,
        kv_heads: s.kv_heads,
        k_dim: s.k_dim,
        v_dim: s.v_dim,
        keys: s.keys,
        context,
        picks: s.picks,
        from_list: s.ids.is_some(),
        back_win: s.back_win,
        splits,
        scale: s.scale,
        sink_mode: s.sink_mode,
        kept,
        sparse: s.sparse,
        kv_form: s.k_form,
        q_bf16,
        sink_bf16,
        y_bf16,
        entry,
    };
    let out_len = s.rows * s.heads * s.v_dim;
    if splits == 1 {
        return Some(Ok(vec![Draft::new(attend, reads, out_len)]));
    }
    let part_len = s.rows * s.heads * splits * (s.v_dim + 2);
    let reduce = CudaTreeAttnReduce {
        total_heads: s.rows * s.heads,
        splits,
        v_dim: s.v_dim,
        y_bf16,
    };
    Some(Ok(vec![
        Draft::new(attend, reads, part_len),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ]))
}

cuda_rule!("cuda_tree_gqa", check = check_tree_gqa);
