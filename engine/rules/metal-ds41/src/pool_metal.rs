//! Native Metal `Op::PoolKv` and `Op::CacheComp` rules for DeepSeek-V4.1.

use tessera_composites::pool_kv::{match_pool_kv, pool_draft};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, kv_read, plain};
use tessera_lower::kept::Layout;
use tessera_lower::module::{Module, included_text};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const POOL_SRC: &str = include_str!("pool_metal.metal");
const LACKS: &[Backend] = Backend::Metal.others();
const CC_THREADS: usize = 128;
const GUESS: f64 = 1.0e-12;
const ENTRIES: [&str; 3] = [
    "metal_ds41_pool_fwd",
    "metal_ds41_pool_par",
    "metal_ds41_pool_serial",
];

static POOL_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "pool_metal.metal",
    rule: "metal_ds41_pool",
    raw: POOL_SRC,
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

fn fmt_code(form: &dyn Stored) -> Option<u8> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(3),
        _ => None,
    }
}

fn comp_layout(
    layout: &'static dyn Layout,
    context: usize,
    seqs: usize,
    ratio: usize,
) -> Option<(usize, usize, usize)> {
    if context == 0 || ratio == 0 {
        return None;
    }
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() || page < ratio || !page.is_multiple_of(ratio) {
            return None;
        }
        let shift = page.trailing_zeros() as usize;
        if shift >= 31 {
            return None;
        }
        return Some((3, context.div_ceil(page), shift));
    }
    match layout.name() {
        "dense" => Some((0, context, 0)),
        "interleaved" if ratio == 1 || seqs == 1 => Some((1, seqs, 0)),
        "ring" if context.is_multiple_of(ratio) => Some((2, context, 0)),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_ds41_cache_comp",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    guess = GUESS,
    accepts = cc_accepts,
    emits = cc_emits,
    needs = Needs::metal(CC_THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(POOL_MODULE.text(), "metal_ds41_cache_comp"),
    launches = cc_launches,
    load = cc_load,
    load_key = load_key((
        self.seqs,
        self.rows,
        self.live_ctx,
        self.mode,
        self.param,
        self.pshift,
        self.ratio,
        self.dim,
        self.kept.name(),
        self.sparse,
        self.src_form.name(),
        self.kept_form.name(),
    )),
)]
struct MetalCacheComp {
    seqs: usize,
    rows: Extent,
    live_ctx: Extent,
    mode: usize,
    param: usize,
    pshift: usize,
    ratio: usize,
    dim: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    src_form: &'static dyn Stored,
    kept_form: &'static dyn Stored,
}

fn cc_accepts(k: &MetalCacheComp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.src_form.name(),
        1 | 2 => form.name() == "u32",
        3 => form.name() == k.kept_form.name(),
        _ => false,
    }
}

fn cc_emits(_: &MetalCacheComp, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn cc_launches(k: &MetalCacheComp, step: &Step) -> Vec<Launch> {
    let table = if k.mode == 3 {
        step.kept_for(k.kept, !k.sparse)
            .unwrap_or_else(|| step.read(1))
    } else {
        step.read(1)
    };
    let src_fmt = fmt_code(k.src_form).expect("verified src_form") as usize;
    let kept_fmt = fmt_code(k.kept_form).expect("verified kept_form") as usize;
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
            Arg::count(k.mode),
            Arg::count(k.param),
            Arg::count(k.pshift),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::count(src_fmt),
            Arg::count(kept_fmt),
        ],
        shape: Shape::grid((k.rows.most().max(1), 1), CC_THREADS),
    }]
}

fn cc_load(k: &MetalCacheComp, _: usize) -> Option<Load> {
    let elems = k.rows.most().max(1) * k.dim;
    let duty = k.ratio.max(1) as f64;
    Some(Load {
        threads: k.rows.most().max(1) * CC_THREADS,
        group: CC_THREADS,
        trips: 1.0,
        reads: vec![k.src_form.bytes(elems) as f64 / duty],
        written: k.kept_form.bytes(elems) as f64 / duty,
        ..Default::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_pool_kv(tree, at)?.ok()?;
    Some(vec![pool_draft(
        m,
        true,
        "metal_ds41_pool",
        POOL_MODULE.text(),
        ENTRIES,
    )])
}

fn propose_cache_comp(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    let ratio = cfg.ratio as usize;
    if ratio == 0 || !dim.is_multiple_of(ratio) {
        return None;
    }
    let (_, kept, context) = tree.kept_layout(cfg.kept)?;
    let seqs = tree.fixed_kept(cfg.kept)?[0];
    let (mode, param, pshift) = comp_layout(kept, context, seqs, ratio)?;
    let src_form = plain(src_n.form);
    let src_fmt = fmt_code(src_form)?;
    if src_fmt == 3 {
        return None;
    }
    let kept_form = kv_read(tree.kept_row_form(cfg.kept));
    let kept_fmt = fmt_code(kept_form)?;
    if kept_fmt == 3 && (!(dim / ratio).is_multiple_of(16) || !dim.is_multiple_of(16)) {
        return None;
    }
    let step = MetalCacheComp {
        seqs,
        rows: src_n.extents[0],
        live_ctx: node.extents[1],
        mode,
        param,
        pshift,
        ratio,
        dim,
        kept,
        sparse: tree.is_sparse_kept(cfg.kept),
        src_form,
        kept_form,
    };
    Some(vec![Draft::new(
        step,
        [
            Read::Node(src),
            Read::Node(slots),
            Read::Node(pos),
            Read::Kept(cfg.kept),
        ],
        1,
    )])
}

tessera_lower::rule!("metal_ds41_pool", propose, lacks = LACKS);
tessera_lower::rule!("metal_ds41_cache_comp", propose_cache_comp, lacks = LACKS);
