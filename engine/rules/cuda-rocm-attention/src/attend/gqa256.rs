//! Tensor-Core CUDA listed GQA-256 attention rule.

use super::stage::{kept_context, page_shift};
use super::{LOCAL, io_match, plain_io};

use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step,
    T, Term, Tree,
};

const GQA256_WIDTH: usize = 256;
const GQA256_STRIDE: usize = GQA256_WIDTH + 4;
const GQA256_SMEM: usize = 22_016;
const GQA256_THREADS: usize = 256;
const GQA256_REDUCE_THREADS: usize = 128;

tessera_device::device_module!(gqa256_source = Cuda("gqa256.cu", include_str!("gqa256.cu"), LOCAL));

tessera_lower::knob_table! {
    kernel "fast_gqa256_attend";
    splits, knob 1..=32, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 32, knob 1..=32;
    min_blocks, knob 1..=3, unset;
    reduce_min_blocks, knob 1..=8, unset;
}

fn gqa256_entry(kv: &str, x_bf16: bool, y_bf16: bool) -> Option<&'static str> {
    match (kv, x_bf16, y_bf16) {
        ("fp8", false, false) => Some("tessera_gqa256_attend_fp8"),
        ("fp8", true, false) => Some("bf16x_tessera_gqa256_attend_fp8"),
        ("fp8", false, true) => Some("bf16y_tessera_gqa256_attend_fp8"),
        ("fp8", true, true) => Some("bf16xy_tessera_gqa256_attend_fp8"),
        ("bf16", false, false) => Some("tessera_gqa256_attend_bf16"),
        ("bf16", true, false) => Some("bf16x_tessera_gqa256_attend_bf16"),
        ("bf16", false, true) => Some("bf16y_tessera_gqa256_attend_bf16"),
        ("bf16", true, true) => Some("bf16xy_tessera_gqa256_attend_bf16"),
        ("f32", false, false) => Some("tessera_gqa256_attend_f32"),
        ("f32", true, false) => Some("bf16x_tessera_gqa256_attend_f32"),
        ("f32", false, true) => Some("bf16y_tessera_gqa256_attend_f32"),
        ("f32", true, true) => Some("bf16xy_tessera_gqa256_attend_f32"),
        _ => None,
    }
}

fn gqa256_splits(groups: usize, picks: usize, tune: Tune<'_>) -> usize {
    let max_tiles = picks.div_ceil(16).max(1);
    if let Some(n) = tune.splits() {
        return n.min(max_tiles);
    }
    let cap = tune.split_cap().min(max_tiles);
    if let Some(goal) = tune.split_goal() {
        return goal.div_ceil(groups.max(1)).next_power_of_two().min(cap);
    }
    let ends: &[usize] = &[16, 32, 64, 128];
    (1usize << ends.iter().filter(|&&end| groups <= end).count()).min(cap)
}

fn gqa256_fixed(
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let text = tessera_device::cuda_prefixed(gqa256_source(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

/// Grouped-Q split-K listed attention for head dimension 256.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa256_attend",
    sizes = [self.rows, self.heads, self.kv_heads, self.keys.most(), self.picks, self.splits],
    work = self.rows * self.heads * self.picks * GQA256_WIDTH,
    accepts = gqa256_accepts,
    emits = gqa256_emits,
    needs = gqa256_needs(),
    order = Order::PerConfig,
    source = gqa256_attn_source(self),
    launches = gqa256_launches,
    load = gqa256_load,
    load_key = tessera_lower::load_key(((self.rows, self.queries, self.heads, self.kv_heads, self.keys, self.context), (self.kept.name(), self.picks, self.ragged, self.has_sinks, self.scale.to_bits()), (self.window, self.splits, self.min_blocks, self.x_bf16, self.y_bf16, self.kv_form.name(), self.entry))),
    unproven,
)]
struct FastGqa256 {
    rows: usize,
    queries: usize,
    heads: usize,
    kv_heads: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    picks: usize,
    ragged: bool,
    has_sinks: bool,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
}

impl FastGqa256 {
    fn hgroups(&self) -> usize {
        self.kv_heads * (self.heads / self.kv_heads).div_ceil(16)
    }
}

fn gqa256_accepts(k: &FastGqa256, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 | 2 => form.name() == k.kv_form.name(),
        3 => form.name() == "u32",
        4 | 5 => !k.ragged || form.name() == "u32",
        6 => io_match(!k.has_sinks && k.x_bf16, form),
        _ => false,
    }
}

fn gqa256_emits(k: &FastGqa256, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn gqa256_needs() -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, GQA256_SMEM, GQA256_THREADS)
    }
}

fn gqa256_attn_source(k: &FastGqa256) -> Source {
    let def = k.min_blocks.map(|v| ("GQA256_MIN_BLOCKS", v as usize));
    gqa256_fixed(k.entry, io_defs(def, k.x_bf16, k.y_bf16, false))
}

fn gqa256_load(k: &FastGqa256, _: usize) -> Option<Load> {
    let groups = k.rows * k.hgroups() * k.splits;
    let seen = k.picks.min(k.keys.most()).max(1);
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * GQA256_WIDTH) as f64;
    let kv_mul = 2 * (k.heads / k.kv_heads).div_ceil(16);
    let kv_bytes = (kv_mul * k.kv_form.bytes(k.rows * seen * k.kv_heads * GQA256_WIDTH)) as f64;
    let out_stride = match k.splits {
        1 => GQA256_WIDTH,
        s => s * GQA256_STRIDE,
    };
    let out_bytes = (y_elem * k.rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * GQA256_THREADS,
        group: GQA256_THREADS,
        trips: seen.div_ceil(16 * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn gqa256_launches(k: &FastGqa256, step: &Step) -> Vec<Launch> {
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(3));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::count(k.queries),
        Arg::size(k.keys),
    ];
    args.extend(
        [
            k.context,
            k.heads,
            k.kv_heads,
            k.picks,
            usize::from(k.ragged),
            k.window.0,
            k.window.1,
            k.splits,
        ]
        .into_iter()
        .map(Arg::count),
    );
    args.push(table);
    args.push(Arg::count(page_shift(k.kept)));
    args.push(Arg::count(usize::from(k.has_sinks)));
    args.push(Arg::KeptHost(step.reads[1]));
    args.push(Arg::KeptHost(step.reads[2]));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.splits,
            down: k.rows * k.hgroups(),
            threads: GQA256_THREADS,
        },
    }]
}

/// Warp-level reduction of split-K GQA-256 partials.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gqa256_reduce",
    sizes = [self.lists, self.splits, GQA256_WIDTH],
    work = self.lists * self.splits * GQA256_WIDTH,
    accepts = gqa256_red_accepts,
    emits = gqa256_red_emits,
    needs = needs(Backend::Cuda, 0, GQA256_REDUCE_THREADS),
    order = Order::PerConfig,
    source = gqa256_red_source(self),
    launches = gqa256_red_launches,
    load = gqa256_red_load,
    load_key = tessera_lower::load_key((self.lists, self.splits, self.min_blocks, self.y_bf16)),
    unproven,
)]
struct FastGqa256Reduce {
    lists: usize,
    splits: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
}

fn gqa256_red_accepts(_: &FastGqa256Reduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn gqa256_red_emits(r: &FastGqa256Reduce, form: &dyn Stored) -> bool {
    io_match(r.y_bf16, form)
}

fn gqa256_red_source(r: &FastGqa256Reduce) -> Source {
    let def = r
        .min_blocks
        .map(|v| ("GQA256_REDUCE_MIN_BLOCKS", v as usize));
    let entry = if r.y_bf16 {
        "bf16_tessera_gqa256_reduce"
    } else {
        "tessera_gqa256_reduce"
    };
    gqa256_fixed(entry, io_defs(def, false, r.y_bf16, false))
}

fn gqa256_red_load(r: &FastGqa256Reduce, _: usize) -> Option<Load> {
    let blocks = r.lists.div_ceil(GQA256_REDUCE_THREADS / 32);
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: blocks * GQA256_REDUCE_THREADS,
        group: GQA256_REDUCE_THREADS,
        trips: r.splits as f64,
        reads: vec![(4 * r.lists * r.splits * GQA256_STRIDE) as f64],
        written: (y_elem * r.lists * GQA256_WIDTH) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn gqa256_red_launches(r: &FastGqa256Reduce, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(r.lists),
            Arg::count(r.splits),
        ],
        shape: Shape::Grid {
            across: r.lists.div_ceil(GQA256_REDUCE_THREADS / 32),
            down: 1,
            threads: GQA256_REDUCE_THREADS,
        },
    }]
}

struct Gqa256Span {
    rows: usize,
    queries: usize,
    heads: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    slots: T,
    positions: T,
}

fn gqa256_span(
    tree: &Tree,
    ragged: bool,
    args: &[T],
    seqs: usize,
    most: usize,
) -> Option<Gqa256Span> {
    let (q, k, v) = (args[0], args[1], args[2]);
    if ragged {
        let &[rows, heads, GQA256_WIDTH] = &tree.node(q).shape[..] else {
            return None;
        };
        let (context, kept) = kept_context(tree, k, v, most)?;
        return Some(Gqa256Span {
            rows,
            queries: 1,
            heads,
            keys: tree.node(k).extents[1],
            context,
            kept,
            slots: args[3],
            positions: args[4],
        });
    }
    let &[_, queries, heads, GQA256_WIDTH] = &tree.node(q).shape[..] else {
        return None;
    };
    let ext = tree.node(k).extents[1];
    if ext.runtime() || tree.kept.run(ext.most()) < ext.most() {
        return None;
    }
    Some(Gqa256Span {
        rows: seqs * queries,
        queries,
        heads,
        keys: Extent::Fixed(most),
        context: most,
        kept: kept::DENSE,
        slots: q,
        positions: q,
    })
}

/// Lowers listed `Op::Attend` (`D=256`) to Tensor-Core CUDA GQA.
fn check_gqa256(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.picked || a.rel_bias {
        return None;
    }
    let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
    let &[seqs, most, kv_heads, GQA256_WIDTH] = &tree.node(k).shape[..] else {
        return None;
    };
    if tree.node(v).shape.last() != Some(&GQA256_WIDTH) {
        return None;
    }
    let span = gqa256_span(tree, a.ragged, &node.args, seqs, most)?;
    if span.rows == 0 || kv_heads == 0 || !span.heads.is_multiple_of(kv_heads) {
        return None;
    }
    if !a.ragged && a.mask.causal() && span.queries > most {
        return None;
    }
    let ids = node.args[a.ids_arg()?];
    let picks = *tree.node(ids).shape.last()?;
    if picks == 0 {
        return None;
    }
    if tree.compute_at(at) != Compute::Bf16 {
        return Some(Err("cuda gqa256 requires bf16 compute".into()));
    }
    let (q_form, y_form) = (tree.node(q).form, node.form);
    if !plain_io(q_form) || !plain_io(y_form) {
        return Some(Err("gqa256 query and output require f32 or bf16".into()));
    }
    let (kv_form, vf) = (tree.node(k).form, tree.node(v).form.name());
    if vf != kv_form.name() {
        return Some(Err(format!(
            "key form {} and value form {vf} differ",
            kv_form.name()
        )));
    }
    let sinks = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).shape.len() > 1 {
                return None;
            }
            if !plain_io(tree.node(s).form) {
                return Some(Err("gqa256 sinks require f32 or bf16".into()));
            }
            s
        }
        None => q,
    };
    let gqa = span.heads / kv_heads;
    let hgroups = kv_heads * gqa.div_ceil(16);
    let Some(groups) = span.rows.checked_mul(hgroups) else {
        return Some(Err("gqa256 grid rows overflow".into()));
    };
    let Some(lists) = span.rows.checked_mul(span.heads) else {
        return Some(Err("gqa256 output lists overflow".into()));
    };
    let target = tessera_lower::module::Target {
        rows: span.rows as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let splits = gqa256_splits(groups, picks, tune);
    let span_u64 = u64::try_from(picks)
        .ok()
        .and_then(|p| p.checked_add(15))
        .and_then(|n| (n >> 4).div_ceil(splits as u64).checked_mul(16))
        .and_then(|per| per.checked_mul(splits as u64));
    let u32_max = u32::MAX as usize;
    let fits_u32 = span_u64.is_some_and(|end| end <= (u32::MAX as u64) - 16)
        && lists <= u32_max
        && groups <= u32_max
        && span.queries <= u32_max
        && span.keys.most() <= u32_max
        && span.context <= u32_max;
    if !fits_u32 {
        return Some(Err("gqa256 geometry exceeds u32 launch bounds".into()));
    }
    let (x_bf16, y_bf16) = (q_form.name() == "bf16", y_form.name() == "bf16");
    let attend_y_bf16 = splits == 1 && y_bf16;
    let Some(entry) = gqa256_entry(kv_form.name(), x_bf16, attend_y_bf16) else {
        return Some(Err(format!(
            "gqa256 kv form {} (supports fp8, bf16, f32)",
            kv_form.name()
        )));
    };
    let (before, after) = a.mask.window(most);
    let window = (before.min(u32::MAX as usize), after.min(u32::MAX as usize));
    let attend = FastGqa256 {
        rows: span.rows,
        queries: span.queries,
        heads: span.heads,
        kv_heads,
        keys: span.keys,
        context: span.context,
        kept: span.kept,
        picks,
        ragged: a.ragged,
        has_sinks: a.sinks,
        scale: a.scale,
        window,
        splits,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        x_bf16,
        y_bf16: attend_y_bf16,
        kv_form,
        entry,
    };
    let reads = [
        Read::Node(q),
        Read::Node(k),
        Read::Node(v),
        Read::Node(ids),
        Read::Node(span.slots),
        Read::Node(span.positions),
        Read::Node(sinks),
    ];
    if splits == 1 {
        return Some(Ok(vec![Draft::new(attend, reads, lists * GQA256_WIDTH)]));
    }
    let reduce = FastGqa256Reduce {
        lists,
        splits,
        min_blocks: tune.reduce_min_blocks().map(|v| v as u32),
        y_bf16,
    };
    Some(Ok(vec![
        Draft::new(attend, reads, lists * splits * GQA256_STRIDE),
        Draft::new(reduce, [Read::Draft(0)], lists * GQA256_WIDTH),
    ]))
}

cuda_rule!("fast_gqa256_attend", check = check_gqa256);
