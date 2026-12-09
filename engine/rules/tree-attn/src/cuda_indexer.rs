//! CUDA fused tree-masked DSA Lightning Indexer and standalone tree-causal mask.

use crate::common::{LOCAL, form_bf16, io_match, kept_stride, page_shift};
use tessera_codegen::kept::Layout;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, DType, Op, Order, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree,
    sites,
};

const IDX_THREADS: usize = 128;
const IDX_SMEM: usize = 33_280;
const IDX_MAX_Q: usize = 8_192;
const IDX_MAX_W: usize = 128;
const CAUSAL_THREADS: usize = 256;

tessera_device::device_module!(
    tree_idx_text = Cuda("tree_indexer.cu", include_str!("tree_indexer.cu"), LOCAL)
);

fn idx_entry(kf: &str) -> Option<&'static str> {
    match kf {
        "fp8" => Some("tree_indexer_fp8"),
        "bf16" => Some("tree_indexer_bf16"),
        "f32" => Some("tree_indexer_f32"),
        _ => None,
    }
}

fn idx_source(entry: &'static str) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| tree_idx_text()),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_indexer",
    sizes = [self.rows, self.out_keys, self.heads, self.dim],
    work = self.rows * self.out_keys * self.heads * self.dim,
    guess = GUESS * 0.12,
    accepts = idx_accepts,
    emits = idx_emits,
    needs = needs(Backend::Cuda, IDX_SMEM, IDX_THREADS),
    order = Order::PerConfig,
    source = idx_source(self.entry),
    launches = idx_launches,
    load = idx_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.out_keys, self.keys, self.context, self.kept.name()),
        (self.heads, self.dim, self.tile_keys, self.k_form.name()),
        (self.q_bf16, self.w_bf16, self.y_bf16),
    )),
)]
struct CudaTreeIndexer {
    rows: usize,
    out_keys: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    sparse: bool,
    heads: usize,
    dim: usize,
    tile_keys: usize,
    q_bf16: bool,
    w_bf16: bool,
    y_bf16: bool,
    k_form: &'static dyn Stored,
    entry: &'static str,
}

fn idx_accepts(k: &CudaTreeIndexer, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.q_bf16, form),
        1 => form.name() == k.k_form.name(),
        2 => io_match(k.w_bf16, form),
        _ => !form.narrow(),
    }
}

fn idx_emits(k: &CudaTreeIndexer, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn idx_load(k: &CudaTreeIndexer, _: usize) -> Option<Load> {
    let bx = k.out_keys.div_ceil(k.tile_keys);
    let q_elem = if k.q_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * k.dim) as f64;
    let k_bytes = k.k_form.bytes(k.rows * k.out_keys * k.dim) as f64;
    let out_bytes = ((if k.y_bf16 { 2 } else { 4 }) * k.rows * k.out_keys) as f64;
    Some(Load {
        threads: bx * k.rows * IDX_THREADS,
        group: IDX_THREADS,
        trips: k.tile_keys.div_ceil(4) as f64 * k.heads as f64,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn idx_launches(k: &CudaTreeIndexer, step: &Step) -> Vec<Launch> {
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
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.out_keys),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.dim),
        Arg::count(k.tile_keys),
        table,
        Arg::count(page_shift(k.kept)),
        Arg::count(usize::from(k.q_bf16)),
        Arg::count(usize::from(k.w_bf16)),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across: k.out_keys.div_ceil(k.tile_keys),
        down: k.rows,
        threads: IDX_THREADS,
    };
    vec![Launch { args, shape }]
}

/// Matches Kimi-K3.1 DSA Lightning Indexer ending in `Stage::TreeCausal`.
fn check_tree_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Stage(Stage::TreeCausal) = &node.term else {
        return None;
    };
    let (mut cur, tree_meta) = (node.args[0], node.args[1]);
    if matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let mm_node = tree.node(cur);
    if mm_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (hits_perm, by_head) = (mm_node.args[0], mm_node.args[1]);
    let perm_node = tree.node(hits_perm);
    let Term::Op(Op::View(View::Permute(order))) = &perm_node.term else {
        return None;
    };
    if perm_node.shape.len() != 3 || order.as_slice() != [0, 2, 1] {
        return None;
    }
    let (rows, out_keys, heads) = (perm_node.shape[0], perm_node.shape[1], perm_node.shape[2]);
    if node.shape != [rows, out_keys]
        || tree.node(tree_meta).shape != [rows, 3]
        || tree.node(by_head).shape != [rows, 1, heads]
        || rows == 0
        || heads == 0
        || heads > IDX_MAX_W
    {
        return None;
    }
    let hits_relu = perm_node.args[0];
    if tree.node(hits_relu).term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let hits_node = tree.node(tree.node(hits_relu).args[0]);
    if hits_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (q, k_src) = (hits_node.args[0], hits_node.args[1]);
    let q_node = tree.node(q);
    let &[q_rows, q_heads, dim] = &q_node.shape[..] else {
        return None;
    };
    if q_rows != rows || q_heads != heads || !heads.checked_mul(dim).is_some_and(|n| n <= IDX_MAX_Q)
    {
        return None;
    }
    let gather = tree.node(k_src);
    if gather.term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let (k_append, slots) = (gather.args[0], gather.args[1]);
    let k_node = tree.node(k_append);
    let Term::Op(Op::Append(ki)) = k_node.term else {
        return None;
    };
    let &[_, k_keys, k_dim] = &k_node.shape[..] else {
        return None;
    };
    if k_keys != out_keys
        || k_dim != dim
        || tree.elements(slots) != rows
        || tree.node(slots).form.dtype() != DType::U32
        || tree.node(tree_meta).form.dtype() != DType::U32
    {
        return None;
    }
    let (_, layout, raw_ctx) = tree.kept_layout(ki)?;
    let (context, kept) = kept_stride(layout, raw_ctx)?;
    let entry = idx_entry(k_node.form.name())?;
    let q_bf16 = form_bf16(q_node.form)?;
    let w_bf16 = form_bf16(tree.node(by_head).form)?;
    let y_bf16 = form_bf16(node.form)?;
    let tile_keys = if out_keys <= 256 { 64 } else { 128 };
    let kernel = CudaTreeIndexer {
        rows,
        out_keys,
        keys: k_node.extents[1],
        context,
        kept,
        sparse: tree.is_sparse_kept(ki),
        heads,
        dim,
        tile_keys,
        q_bf16,
        w_bf16,
        y_bf16,
        k_form: k_node.form,
        entry,
    };
    let reads = [q, k_append, by_head, slots, tree_meta];
    Some(Ok(vec![Draft::new(kernel, reads, rows * out_keys)]))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_causal",
    sizes = [self.len, self.width],
    work = self.len,
    guess = GUESS * 0.25,
    accepts = causal_accepts,
    emits = causal_emits,
    needs = needs(Backend::Cuda, 0, CAUSAL_THREADS),
    order = Order::PerConfig,
    source = idx_source("tree_causal_mask"),
    launches = causal_launches,
)]
struct CudaTreeCausal {
    len: usize,
    width: usize,
    x_bf16: bool,
    y_bf16: bool,
}

fn causal_accepts(k: &CudaTreeCausal, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        _ => !form.narrow(),
    }
}

fn causal_emits(k: &CudaTreeCausal, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn causal_launches(k: &CudaTreeCausal, step: &Step) -> Vec<Launch> {
    let blocks = k.len.div_ceil(CAUSAL_THREADS).clamp(1, 65_535);
    let len_u64 = k.len as u64;
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::value(&len_u64),
        Arg::count(k.width),
        Arg::count(usize::from(k.x_bf16)),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across: blocks,
        down: 1,
        threads: CAUSAL_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_tree_causal(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Stage = tree.site(at)?;
    let (Stage::TreeCausal, Some(_)) = (&site.stage, site.operand) else {
        return None;
    };
    let x_bf16 = form_bf16(tree.node(site.x).form)?;
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let kernel = CudaTreeCausal {
        len: site.len,
        width: site.width,
        x_bf16,
        y_bf16,
    };
    Some(Ok(vec![Draft::new(kernel, site.reads(), site.len)]))
}

cuda_rule!("cuda_tree_indexer", check = check_tree_indexer);
cuda_rule!("cuda_tree_causal", check = check_tree_causal);
