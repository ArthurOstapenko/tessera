//! Metal 4 chunkwise WY prefill for standard Gated DeltaNet.

use crate::delta_metal::GUESS;
use crate::wy::{
    MetalWyScan, WY_SCAN_THREADS, is_metal4_chip, wy_f32_emits, wy_max_chunks, wy_needs,
    wy_rec_accepts, wy_rec_emits, wy_rec_launches, wy_scan_words, wy_three_drafts,
};
use crate::{delta_io_flags, io_match};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Keeping, Kernel, Launch, Read, Shape, Source, Step, T, Tree, load_key,
    plan_target, sites,
};

const DM_WY_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("slot_chunk.metal"),
    include_str!("wy_common.metal"),
    include_str!("delta_wy_metal.metal"),
);

const SCAN_SMEM_C64: usize = 2_560;
const SCAN_SMEM_C32: usize = 2_048;
const DESC_WORDS_C64: usize = 68;
const DESC_WORDS_C32: usize = 36;
/// Minimum work so 3-step WY beats portable delta_rows.
const WY_MIN_WORK: usize = 250_000_000;

tessera_lower::knob_table! {
    kernel "delta_metal";
    wy = 1, knob 0..=1;
    wy_min_rows = 256, knob 2..=65536;
    wy_chunk = 64, knob 32..=64;
    wy_vtile = 16, knob 16..=32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WyCfg {
    chunk: usize,
    vtile: usize,
    dk: usize,
}

impl WyCfg {
    fn from_tune(dk: usize, width: usize, chunk_knob: usize, vtile_knob: usize) -> Self {
        let chunk = if chunk_knob < 64 { 32 } else { 64 };
        let vtile = if dk == 128 && vtile_knob < 32 && width >= 16 {
            16
        } else {
            32
        };
        Self { chunk, vtile, dk }
    }

    fn scan_entry(self) -> &'static str {
        if self.chunk == 64 {
            "dm_wy_scan_c64"
        } else {
            "dm_wy_scan_c32"
        }
    }

    fn scan_smem(self) -> usize {
        if self.chunk == 64 {
            SCAN_SMEM_C64
        } else {
            SCAN_SMEM_C32
        }
    }

    fn desc_words(self) -> usize {
        if self.chunk == 64 {
            DESC_WORDS_C64
        } else {
            DESC_WORDS_C32
        }
    }

    fn prep_words(self, width: usize) -> Option<usize> {
        let dv_pad = width.checked_add(31)? & !31;
        let bfloats = self
            .chunk
            .checked_mul(self.dk)?
            .checked_mul(3)?
            .checked_add(self.chunk.checked_mul(self.chunk)?)?
            .checked_add(self.chunk.checked_mul(dv_pad)?)?
            .checked_add(8)?;
        Some(bfloats / 2)
    }

    fn prep_entry(self) -> &'static str {
        match (self.chunk, self.dk) {
            (64, 128) => "dm_wy_prep_c64_128",
            (64, _) => "dm_wy_prep_c64_64",
            (_, 128) => "dm_wy_prep_c32_128",
            _ => "dm_wy_prep_c32_64",
        }
    }

    fn prep_smem(self) -> usize {
        match (self.chunk, self.dk) {
            (64, 128) => 26_624,
            (32, 128) => 17_408,
            (64, _) => 18_432,
            _ => 9_216,
        }
    }

    fn rec_entry(self) -> &'static str {
        match (self.chunk, self.dk, self.vtile) {
            (64, 128, 16) => "dm_wy_rec_c64_128_v16",
            (64, 128, _) => "dm_wy_rec_c64_128_v32",
            (32, 128, 16) => "dm_wy_rec_c32_128_v16",
            (32, 128, _) => "dm_wy_rec_c32_128_v32",
            (64, _, _) => "dm_wy_rec_c64_64_v32",
            _ => "dm_wy_rec_c32_64_v32",
        }
    }

    fn rec_threads(self) -> usize {
        if self.vtile == 16 { 128 } else { 256 }
    }

    fn rec_smem(self) -> usize {
        match (self.chunk, self.dk, self.vtile) {
            (64, 128, 32) => 13_312,
            (32, 128, 32) => 11_264,
            (64, 64, 32) => 9_216,
            (64, 128, 16) | (32, 64, 32) => 7_168,
            _ => 6_144,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_metal_wy_prep",
    sizes = [self.max_chunks, self.site.heads, self.cfg.chunk],
    work = self.max_chunks * self.site.heads * (self.site.key_width + self.site.width) * self.cfg.chunk * 2,
    guess = GUESS * 0.002,
    accepts = dm_prep_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_SCAN_THREADS, self.cfg.prep_smem()),
    order = Order::PerConfig,
    source = Source::metal(DM_WY_SOURCE, self.cfg.prep_entry()),
    launches = dm_prep_launches,
    load_key = load_key((
        23u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.width,
        self.io_flags,
        self.max_chunks,
        self.cfg,
    )),
)]
struct MetalDeltaWyPrep {
    site: sites::Delta,
    max_chunks: usize,
    io_flags: u8,
    cfg: WyCfg,
}

fn dm_prep_accepts(k: &MetalDeltaWyPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.io_flags >> input) & 1) != 0, form),
        5 => form.name() == "f32",
        _ => false,
    }
}

fn dm_prep_launches(k: &MetalDeltaWyPrep, step: &Step) -> Vec<Launch> {
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::value(&k.site.scale),
        Arg::count(k.site.seqs),
        Arg::count(k.site.heads),
        Arg::count(k.site.kv_heads),
        Arg::count(k.site.width),
        Arg::count(usize::from(k.io_flags)),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.max_chunks.max(1),
            down: k.site.heads.max(1),
            threads: WY_SCAN_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_metal_wy_rec",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 2,
    guess = GUESS * 0.25,
    accepts = dm_rec_accepts,
    emits = dm_rec_emits,
    needs = wy_needs(self.cfg.rec_threads(), self.cfg.rec_smem()),
    order = Order::PerConfig,
    source = Source::metal(DM_WY_SOURCE, self.cfg.rec_entry()),
    launches = dm_rec_launches,
    load_key = load_key((
        24u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.width,
        self.io_flags,
        self.cfg,
    )),
)]
struct MetalDeltaWyRec {
    site: sites::Delta,
    io_flags: u8,
    cfg: WyCfg,
}

fn dm_rec_accepts(k: &MetalDeltaWyRec, input: usize, form: &dyn Stored) -> bool {
    wy_rec_accepts(k.io_flags, input, form)
}

fn dm_rec_emits(k: &MetalDeltaWyRec, form: &dyn Stored) -> bool {
    wy_rec_emits(k.io_flags, form)
}

fn dm_rec_launches(k: &MetalDeltaWyRec, step: &Step) -> Vec<Launch> {
    wy_rec_launches(
        &k.site,
        k.cfg.vtile,
        k.cfg.rec_threads(),
        usize::from(k.io_flags),
        step,
    )
}

pub(crate) fn propose_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.householder != 1 || tree.keeping() != Keeping::Stores {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if !matches!(site.key_width, 64 | 128)
        || site.width == 0
        || !site.width.is_multiple_of(4)
        || site.kv_heads == 0
        || !site.heads.is_multiple_of(site.kv_heads)
    {
        return None;
    }
    if tree.compute_at(at) != Compute::Bf16
        || !tree.msl_bfloat
        || !tree.tensor_ops
        || !is_metal4_chip(&tree.chip)
    {
        return None;
    }
    let rows = site.rows.most();
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let work = site.out().saturating_mul(site.key_width).saturating_mul(4);
    if tune.wy() == 0
        || rows < tune.wy_min_rows()
        || rows < site.seqs.saturating_mul(2)
        || work < WY_MIN_WORK
    {
        return None;
    }
    let io_flags = delta_io_flags(tree, at, &site.reads)?;
    let cfg = WyCfg::from_tune(site.key_width, site.width, tune.wy_chunk(), tune.wy_vtile());
    let max_chunks = wy_max_chunks(rows, site.seqs, cfg.chunk);
    let scan_words = wy_scan_words(site.seqs, max_chunks, cfg.desc_words())?;
    let prep_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(cfg.prep_words(site.width)?)?;
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let scan = MetalWyScan {
        name: "delta_metal_wy_scan",
        source: DM_WY_SOURCE,
        entry: cfg.scan_entry(),
        key_tag: 20,
        smem: cfg.scan_smem(),
        site,
        max_toks: cfg.chunk,
        max_chunks,
    };
    let prep = MetalDeltaWyPrep {
        site,
        max_chunks,
        io_flags,
        cfg,
    };
    let rec = MetalDeltaWyRec {
        site,
        io_flags,
        cfg,
    };
    let prep_reads = [
        reads[0],
        reads[1],
        reads[2],
        reads[3],
        reads[4],
        Read::Draft(0),
    ];
    wy_three_drafts(
        scan,
        prep,
        rec,
        prep_reads,
        reads,
        [scan_words, prep_words, site.out()],
    )
}
