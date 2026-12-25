//! Native Metal QSA block scores and stable top-k selection.

use crate::indexer_metal::kept_params;
use crate::qsa_keys_metal::{keys_draft, known_layout};
use tessera_attention::qsa::{ScoreSite, score_site};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "qsa_metal";
    wide_rows = 4, knob 1..=64;
}

const THREADS: usize = 256;
const SOURCE: &str = concat!(include_str!("kv.metal"), include_str!("qsa_metal.metal"));
const SOURCE_M4: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("kv.metal"),
    include_str!("qsa_metal.metal")
);
/// Bytes of `QsSelectSmem` besides ten per stored entry.
const SELECT_SMEM: usize = 4_208;
/// Low default guess so Metal prefers native QSA selection.
const GUESS: f64 = 1.0e-12;
/// Selection entries: most blocks picked, and scores stored.
const CAPS: [(usize, usize, &str); 3] = [
    (512, 1024, "qs_select_512"),
    (1024, 2048, "qs_select_1024"),
    (2048, 2560, "qs_select_2048"),
];

/// How a threadgroup scores its rows and blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Wide,
    Tile,
    /// Threadgroups that split a tile's slots, then blocks each.
    Tensor(usize, usize),
}

impl Path {
    /// Entry, tile rows and blocks, threads, memory, tile parts.
    fn shape(self) -> (&'static str, [usize; 5]) {
        match self {
            Path::Wide => ("qs_score_w", [1, THREADS, THREADS, 0, 1]),
            Path::Tile => ("qs_score_t", [32, 64, THREADS, 13_568, 1]),
            Path::Tensor(parts, span) => ("qs_score_m", [8, span, 32, 2_048, parts]),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Site {
    base: ScoreSite,
    /// Layout and context of kept block keys.
    cache: Option<(&'static dyn Layout, usize)>,
    path: Path,
}

impl Site {
    /// Whether the scored block keys are bf16.
    fn keys_bf16(&self) -> bool {
        self.cache.is_some() && self.base.k_bf16
    }

    /// The smallest selection entry holding `block_topk`.
    fn cap(&self) -> (usize, usize, &'static str) {
        *CAPS
            .iter()
            .find(|(most, ..)| *most >= self.base.block_topk)
            .expect("verified block_topk")
    }

    fn score_needs(&self) -> Needs {
        let (_, [_, _, threads, smem, _]) = self.path.shape();
        let tensor = matches!(self.path, Path::Tensor(..));
        Needs {
            msl_bfloat: tensor,
            tensor_ops: tensor,
            ..Needs::metal(threads, smem)
        }
    }
}

/// Scores every visible block of each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_metal_score",
    sizes = [self.0.base.rows, self.0.base.blocks, self.0.base.heads, self.0.base.dim],
    work = self.0.base.rows * self.0.base.blocks * self.0.base.heads * self.0.base.dim,
    guess = GUESS,
    accepts = score_accepts,
    emits = f32_out,
    needs = self.0.score_needs(),
    order = Order::PerConfig,
    source = Source::metal(if self.0.score_needs().tensor_ops { SOURCE_M4 } else { SOURCE }, self.0.path.shape().0),
    launches = score_launches,
    load = score_load,
)]
struct MetalQsaScore(Site);

fn score_accepts(k: &MetalQsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == if k.0.base.q_bf16 { "bf16" } else { "f32" },
        // Whole sequences pass the query again for slots and positions.
        2 | 3 if !k.0.base.ragged => true,
        1 => form.name() == if k.0.keys_bf16() { "bf16" } else { "f32" },
        _ => !form.narrow(),
    }
}

fn f32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn score_load(k: &MetalQsaScore, _: usize) -> Option<Load> {
    let (site, s) = (&k.0, &k.0.base);
    let seen = s.blocks.div_ceil(2).max(1);
    let keys = (if site.keys_bf16() { 2 } else { 4 } * seen * s.dim) as f64;
    let (_, [rows, blocks, threads, ..]) = site.path.shape();
    let (down, across) = (s.rows.div_ceil(rows), s.blocks.div_ceil(blocks));
    let mut trip = Ops::default();
    if site.score_needs().tensor_ops {
        // 32-bit queries take four times the 16-bit work.
        trip.tensor_flops = (4 * 2 * rows * blocks) as f64 / threads as f64;
    }
    Some(Load {
        threads: down * across * threads,
        group: threads,
        trips: (s.heads * s.dim) as f64,
        trip,
        reads: vec![keys * down as f64, (4 * s.rows * s.heads * s.dim) as f64],
        written: (4 * s.rows * seen) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn score_launches(k: &MetalQsaScore, step: &Step) -> Vec<Launch> {
    let (site, s) = (&k.0, &k.0.base);
    let table = site.cache.and_then(|(l, _)| step.kept_for(l, true));
    let (mode, param, shift, mask) = site.cache.map_or((0, 0, 0, 0), |(l, context)| {
        kept_params(l, context).expect("verified layout")
    });
    let (_, [rows, blocks, threads, _, parts]) = site.path.shape();
    let flags = mode
        | (usize::from(s.q_bf16) << 2)
        | (usize::from(site.keys_bf16()) << 3)
        | (usize::from(s.ragged) << 4)
        | (usize::from(site.cache.is_some()) << 5)
        | (parts << 8)
        | (blocks << 16);
    let mut args: Vec<Arg> = (0..4).map(|i| step.read(i)).collect();
    args.push(table.unwrap_or_else(|| step.read(0)));
    args.extend([step.out(), Arg::size(s.rows_ext)]);
    args.extend([s.queries, s.blocks, s.heads, s.dim, s.compress].map(Arg::count));
    args.extend([s.block_topk, param, shift, mask, flags].map(Arg::count));
    let shape = Shape::Grid {
        across: s.blocks.div_ceil(blocks),
        down: s.rows.div_ceil(rows) * parts,
        threads,
    };
    vec![Launch { args, shape }]
}

/// Top blocks of each row, expanded to token ids.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_metal_select",
    sizes = [self.0.base.rows, self.0.base.blocks, self.0.base.block_topk],
    work = self.0.base.rows * self.0.base.blocks,
    guess = GUESS,
    accepts = select_accepts,
    emits = u32_out,
    needs = Needs::metal(THREADS, SELECT_SMEM + 10 * self.0.cap().1),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, self.0.cap().2),
    launches = select_launches,
    load = select_load,
)]
struct MetalQsaSelect(Site);

fn select_accepts(k: &MetalQsaSelect, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 if !k.0.base.ragged => true,
        _ => !form.narrow(),
    }
}

fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn select_load(k: &MetalQsaSelect, _: usize) -> Option<Load> {
    let s = &k.0.base;
    let seen = s.blocks.div_ceil(2).max(1);
    Some(Load {
        threads: s.rows * THREADS,
        group: THREADS,
        trips: seen.div_ceil(THREADS) as f64,
        reads: vec![(4 * s.rows * seen) as f64],
        written: (4 * s.rows * s.picks) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn select_launches(k: &MetalQsaSelect, step: &Step) -> Vec<Launch> {
    let s = &k.0.base;
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.push(Arg::size(s.rows_ext));
    let counts = [
        s.queries,
        s.blocks,
        s.picks,
        s.block_topk,
        s.compress,
        usize::from(s.ragged),
    ];
    args.extend(counts.map(Arg::count));
    let shape = Shape::Grid {
        across: s.rows,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// The generic score draft's site, if Metal serves it.
fn site(tree: &Tree, at: T, score: &Draft) -> Option<Site> {
    let base = score_site(tree, at, CAPS[CAPS.len() - 1].0, THREADS)?;
    let cache = match score.reads.get(1) {
        Some(Read::Kept(bk)) => {
            let (_, layout, context) = tree.kept_layout(*bk)?;
            kept_params(layout, context)?;
            if !known_layout(layout)
                || layout.run(context) < base.compress
                || !base.dim.is_multiple_of(base.compress)
            {
                return None;
            }
            Some((layout, context))
        }
        Some(Read::Draft(0)) => None,
        _ => return None,
    };
    let wide_rows = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, base.rows)).wide_rows();
    // Tensor tiles read 16 blocks of bf16 keys in place.
    let whole = |(layout, context): (&dyn Layout, usize)| {
        let run = layout.run(context);
        run >= context || run.is_multiple_of(16 * base.compress)
    };
    let tensor = tree.tensor_ops
        && (base.heads, base.q_bf16, base.k_bf16) == (4, false, true)
        && cache.is_some_and(whole);
    let tiles = base.rows.div_ceil(8);
    let path = if tensor {
        // Few rows take a threadgroup a slot and tile.
        let parts = base.rows.min(base.seqs).div_ceil(tiles);
        Path::Tensor(parts, if tiles > base.seqs { 64 } else { 16 })
    } else if base.rows <= wide_rows * base.seqs && base.quads(cache.is_some()) {
        Path::Wide
    } else {
        Path::Tile
    };
    Some(Site { base, cache, path })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut drafts = tessera_attention::qsa::propose(tree, at)?;
    let fast_keys = keys_draft(tree, at, &drafts[0]);
    if drafts.len() != 4 {
        let fast = fast_keys?;
        drafts[0] = fast;
        return Some(drafts);
    }
    let s = site(tree, at, &drafts[1])?;
    let score_reads = drafts[1].reads.clone();
    let positions = match drafts[3].reads.get(1) {
        Some(&Read::Node(p)) => p,
        _ => return None,
    };
    let slots = match score_reads.get(2) {
        Some(&Read::Node(sl)) => sl,
        _ => return None,
    };
    drafts.truncate(1);
    if let Some(fast) = fast_keys {
        drafts[0] = fast;
    }
    let [scores, picks] = [s.base.blocks, s.base.picks].map(|n| s.base.rows * n);
    drafts.push(Draft::new(MetalQsaScore(s), score_reads, scores));
    let reads = [Read::Draft(1), Read::Node(slots), Read::Node(positions)];
    drafts.push(Draft::new(MetalQsaSelect(s), reads, picks));
    Some(drafts)
}

tessera_lower::rule!(
    "qsa_metal",
    propose,
    lacks = tessera_lower::Backend::Metal.others()
);
