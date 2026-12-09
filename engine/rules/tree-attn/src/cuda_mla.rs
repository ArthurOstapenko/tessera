//! CUDA tree-topology MLA attention (full-KV & DSA picked, split-K, F32/BF16/FP8).

use crate::common::{
    LOCAL, TreeAttendSite, form_bf16, io_match, kept_stride, match_tree_attend, page_shift,
    split_count,
};
use tessera_codegen::kept::Layout;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source,
    Step, T, Tree,
};

const MLA_THREADS: usize = 256;
const MLA_SMEM: usize = 9_280;
const MLA64_THREADS: usize = 512;
const MLA64_SMEM: usize = 79_136;
const RED_THREADS: usize = 256;

tessera_device::device_module!(
    pub(crate) tree_mla_text = Cuda("tree_mla.cu", include_str!("tree_mla.cu"), LOCAL)
);
tessera_device::device_module!(
    tree_mla64_text = Cuda("tree_mla64.cu", include_str!("tree_mla64.cu"), LOCAL)
);

fn mla_entry(kv_name: &str, k_dim: usize, out_dim: usize, wide: bool) -> Option<&'static str> {
    if wide {
        return match (kv_name, k_dim, out_dim) {
            ("fp8", 576, 512) => Some("tree_mla64_attend_fp8_v512"),
            ("bf16", 576, 512) => Some("tree_mla64_attend_bf16_v512"),
            _ => None,
        };
    }
    match (kv_name, k_dim, out_dim) {
        ("fp8", 576, 512) => Some("tree_mla_attend_fp8_v512"),
        ("bf16", 576, 512) => Some("tree_mla_attend_bf16_v512"),
        ("f32", 576, 512) => Some("tree_mla_attend_f32_v512"),
        ("fp8", 576, 576) => Some("tree_mla_attend_fp8_v576"),
        ("bf16", 576, 576) => Some("tree_mla_attend_bf16_v576"),
        ("f32", 576, 576) => Some("tree_mla_attend_f32_v576"),
        ("fp8", 512, 512) => Some("tree_mla_attend_fp8_l512"),
        ("bf16", 512, 512) => Some("tree_mla_attend_bf16_l512"),
        ("f32", 512, 512) => Some("tree_mla_attend_f32_l512"),
        _ => None,
    }
}

fn mla_source(entry: &'static str, wide: bool) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(move |_| {
            if wide {
                tree_mla64_text()
            } else {
                tree_mla_text()
            }
        }),
        entry,
    }
}

fn mla_needs(k: &CudaTreeMlaAttend) -> Needs {
    if k.wide {
        Needs {
            dynamic_shared: MLA64_SMEM,
            bf16_tile: true,
            ..needs(Backend::Cuda, 0, MLA64_THREADS)
        }
    } else {
        needs(Backend::Cuda, MLA_SMEM, MLA_THREADS)
    }
}

fn mla64_splits(rows: usize, heads: usize, keys_hint: usize) -> usize {
    if keys_hint <= 256 {
        return 1;
    }
    let groups = rows * (heads / 64);
    let ends: &[usize] = &[1, 2, 4, 8, 16];
    let raw = 1usize << ends.iter().filter(|&&end| groups <= end).count();
    let max_splits = (keys_hint / 128).clamp(1, 32);
    raw.min(max_splits)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.wide { "cuda_tree_mla64_attend" } else { "cuda_tree_mla_attend" },
    sizes = [self.rows, self.heads, self.k_dim, self.out_dim],
    work = self.rows * self.heads * self.keys.most() * self.k_dim,
    guess = GUESS * if self.wide { 0.08 } else { 0.15 },
    accepts = mla_accepts,
    emits = mla_emits,
    needs = mla_needs(self),
    order = Order::PerConfig,
    source = mla_source(self.entry, self.wide),
    launches = mla_launches,
    load = mla_load,
    load_key = tessera_lower::load_key((
        (self.wide, self.rows, self.heads, self.k_dim, self.out_dim, self.keys),
        (self.context, self.picks, self.from_list, self.splits, self.kept.name()),
        (self.kv_form.name(), self.q_bf16, self.sink_bf16, self.y_bf16),
    )),
)]
struct CudaTreeMlaAttend {
    wide: bool,
    rows: usize,
    heads: usize,
    k_dim: usize,
    out_dim: usize,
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

fn mla_accepts(k: &CudaTreeMlaAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => form.name() == k.kv_form.name(),
        5 => io_match(k.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn mla_emits(k: &CudaTreeMlaAttend, form: &dyn Stored) -> bool {
    if k.splits > 1 {
        form.name() == F32_FORM.name()
    } else {
        io_match(k.y_bf16, form)
    }
}

fn mla_load(k: &CudaTreeMlaAttend, _: usize) -> Option<Load> {
    let groups = if k.wide {
        k.rows * (k.heads / 64)
    } else {
        k.rows * k.heads.div_ceil(8)
    };
    let threads = if k.wide { MLA64_THREADS } else { MLA_THREADS };
    let kv_rows = if k.from_list { k.picks } else { k.keys.most() };
    let kv_bytes = k.kv_form.bytes(groups * kv_rows * k.k_dim) as f64;
    let out_bytes = (if k.splits > 1 {
        4 * k.rows * k.heads * k.splits * (k.out_dim + 2)
    } else {
        (if k.y_bf16 { 2 } else { 4 }) * k.rows * k.heads * k.out_dim
    }) as f64;
    let (trips, trip) = if k.wide {
        let t = (kv_rows / (k.splits.max(1) * 32)).max(1) as f64;
        let tc = (64 * 32 * 2 * (k.k_dim + k.out_dim)) as f64 / MLA64_THREADS as f64;
        (
            t,
            Ops {
                bf16_flops: tc,
                ..Ops::default()
            },
        )
    } else {
        let t = (kv_rows / k.splits.max(1)).max(1) as f64;
        let fl = (2 * (k.k_dim + k.out_dim)) as f64 / 32.0;
        (
            t,
            Ops {
                float: fl,
                ..Ops::default()
            },
        )
    };
    Some(Load {
        threads: groups * k.splits * threads,
        group: threads,
        trips,
        trip,
        reads: vec![kv_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn mla_launches(k: &CudaTreeMlaAttend, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(3));
    let args = vec![
        step.read(0),
        step.read(1),
        Arg::KeptHost(step.reads[1]),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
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
    let shape = if k.wide {
        Shape::Grid {
            across: k.splits,
            down: k.rows * (k.heads / 64),
            threads: MLA64_THREADS,
        }
    } else {
        Shape::Grid {
            across: k.rows * k.heads.div_ceil(8),
            down: k.splits,
            threads: MLA_THREADS,
        }
    };
    vec![Launch { args, shape }]
}

/// Exact split-K log-sum-exp combine for tree attention.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_attn_reduce",
    sizes = [self.total_heads, self.splits, self.v_dim],
    work = self.total_heads * self.splits * self.v_dim,
    guess = GUESS * 0.15,
    accepts = red_accepts,
    emits = red_emits,
    needs = needs(Backend::Cuda, 0, RED_THREADS),
    order = Order::PerConfig,
    source = mla_source("tree_attn_reduce", false),
    launches = red_launches,
)]
pub(crate) struct CudaTreeAttnReduce {
    pub total_heads: usize,
    pub splits: usize,
    pub v_dim: usize,
    pub y_bf16: bool,
}

fn red_accepts(_: &CudaTreeAttnReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn red_emits(k: &CudaTreeAttnReduce, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn red_launches(k: &CudaTreeAttnReduce, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.total_heads),
        Arg::count(k.splits),
        Arg::count(k.v_dim),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across: k.total_heads,
        down: 1,
        threads: RED_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_mla(tree: &Tree, at: T, wide: bool) -> Option<Result<Vec<Draft>, String>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, true)?;
    if s.k != s.v || s.kv_heads != 1 {
        return None;
    }
    if wide && (s.heads < 64 || !s.heads.is_multiple_of(64)) {
        return None;
    }
    let entry = mla_entry(s.k_form.name(), s.k_dim, s.out_dim, wide)?;
    let q_bf16 = form_bf16(s.q_form)?;
    let sink_bf16 = form_bf16(s.sink_form)?;
    let y_bf16 = form_bf16(s.out_form)?;
    let (context, kept) = kept_stride(s.kept, s.context)?;
    let keys_hint = if s.ids.is_some() {
        s.picks
    } else {
        s.keys.most()
    };
    let splits = if wide {
        mla64_splits(s.rows, s.heads, keys_hint)
    } else {
        split_count(s.rows, s.heads, keys_hint, 8)
    };
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, ids, s.slots, s.positions, sinks, s.tree_meta];

    let attend = CudaTreeMlaAttend {
        wide,
        rows: s.rows,
        heads: s.heads,
        k_dim: s.k_dim,
        out_dim: s.out_dim,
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
    let out_len = s.rows * s.heads * s.out_dim;
    if splits == 1 {
        return Some(Ok(vec![Draft::new(attend, reads, out_len)]));
    }
    let part_len = s.rows * s.heads * splits * (s.out_dim + 2);
    let reduce = CudaTreeAttnReduce {
        total_heads: s.rows * s.heads,
        splits,
        v_dim: s.out_dim,
        y_bf16,
    };
    Some(Ok(vec![
        Draft::new(attend, reads, part_len),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ]))
}

fn check_tree_mla(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, false)
}

fn check_tree_mla64(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, true)
}

cuda_rule!("cuda_tree_mla", check = check_tree_mla);
cuda_rule!("cuda_tree_mla64", check = check_tree_mla64);
