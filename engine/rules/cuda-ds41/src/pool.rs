//! CUDA rules for DeepSeek-V4.1 `Op::PoolKv` and `Op::CacheComp`.

use crate::LOCAL;
use tessera_composites::pool_kv::{match_pool_kv, pool_draft};
use tessera_cuda_attention::{kept_stride, page_shift, plain_io};
use tessera_cuda_ds41_index::fmt_code;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const POOL_SRC: &str = include_str!("pool.cu");
const THREADS: usize = 128;
const POOL_ENTRIES: [&str; 3] = [
    "tessera_ds41_pool_fwd",
    "tessera_ds41_pool_par",
    "tessera_ds41_pool_serial",
];

tessera_device::device_module!(ds41_pool_mod = Cuda("ds41_pool.cu", POOL_SRC, LOCAL));

fn pool_source(entry: &'static str) -> Source {
    let text = ds41_pool_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn check_pool(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    match match_pool_kv(tree, at)? {
        Ok(m) => Some(Ok(vec![pool_draft(
            m,
            false,
            "fast_ds41_pool",
            ds41_pool_mod(),
            POOL_ENTRIES,
        )])),
        Err(e) => Some(Err(e)),
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_cache_comp",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    accepts = cc_accepts,
    emits = cc_emits,
    needs = cc_needs(),
    order = Order::PerConfig,
    source = pool_source("tessera_ds41_cache_comp"),
    launches = cc_launches,
    load = cc_load,
    load_key = load_key((self.seqs, self.rows, self.context, self.ratio, self.dim, self.kept.name(), self.sparse, self.fmts)),
    unproven,
)]
struct Ds41CacheCompStep {
    seqs: usize,
    rows: Extent,
    live_ctx: Extent,
    context: usize,
    ratio: usize,
    dim: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    fmts: [u8; 2],
}

fn cc_needs() -> Needs {
    needs(Backend::Cuda, 0, THREADS)
}

fn cc_accepts(k: &Ds41CacheCompStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => fmt_code(form.name()) == Some(k.fmts[0]),
        1 | 2 => form.name() == "u32",
        3 => fmt_code(form.name()) == Some(k.fmts[1]),
        _ => false,
    }
}

fn cc_emits(_: &Ds41CacheCompStep, form: &dyn Stored) -> bool {
    plain_io(form)
}

fn cc_launches(k: &Ds41CacheCompStep, step: &Step) -> Vec<Launch> {
    let table = step
        .kept_for(k.kept, !k.sparse)
        .unwrap_or_else(|| step.read(1));
    let pshift = page_shift(k.kept);
    let ctx_param = kept_stride(k.kept, k.context).map_or(k.context, |(s, _)| s);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            table,
            Arg::count(k.seqs),
            Arg::size(k.rows),
            Arg::size(k.live_ctx),
            Arg::count(ctx_param),
            Arg::count(pshift),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::count(k.fmts[0] as usize),
            Arg::count(k.fmts[1] as usize),
        ],
        shape: Shape::grid((k.rows.most().max(1), 1), THREADS),
    }]
}

fn cc_load(k: &Ds41CacheCompStep, _: usize) -> Option<Load> {
    let bytes = (k.rows.most() * k.dim * 2) as f64;
    Some(Load {
        threads: k.rows.most().max(1) * THREADS,
        group: THREADS,
        trips: 1.0,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}

fn check_cache_comp(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::CacheComp(cfg)) = &node.term else {
        return None;
    };
    let [src, slots, pos] = node.args[..] else {
        return None;
    };
    let src_n = tree.node(src);
    let &[_, dim] = &src_n.shape[..] else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(cfg.kept)?;
    if !matches!(kept.name(), "dense" | "paged" | "paged16") {
        return Some(Err(format!("ds41 cache_comp layout {}", kept.name())));
    }
    let seqs = tree.fixed_kept(cfg.kept)?[0];
    let Some(src_fmt) = fmt_code(src_n.form.name()) else {
        return Some(Err("ds41 cache_comp src form unsupported".into()));
    };
    let kform = kv_read(tree.kept_row_form(cfg.kept));
    let Some(kept_fmt) = fmt_code(kform.name()) else {
        return Some(Err(format!("ds41 cache_comp kept form {}", kform.name())));
    };
    let ratio = cfg.ratio as usize;
    if kept_fmt == 4 && (!(dim / ratio).is_multiple_of(16) || !dim.is_multiple_of(16)) {
        return Some(Err("ds41 cache_comp nvfp4 requires 16-aligned width".into()));
    }
    let reads = [
        Read::Node(src),
        Read::Node(slots),
        Read::Node(pos),
        Read::Kept(cfg.kept),
    ];
    let step = Ds41CacheCompStep {
        seqs,
        rows: src_n.extents[0],
        live_ctx: node.extents[1],
        context,
        ratio,
        dim,
        kept,
        sparse: tree.is_sparse_kept(cfg.kept),
        fmts: [src_fmt, kept_fmt],
    };
    Some(Ok(vec![Draft::new(step, reads, 1)]))
}

cuda_rule!("fast_ds41_pool", check = check_pool);
cuda_rule!("fast_ds41_cache_comp", check = check_cache_comp);
