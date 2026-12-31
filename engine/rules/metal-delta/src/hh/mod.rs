//! Native Metal multi-Householder Gated DeltaProduct rules.

use crate::wy::{
    MetalWyScan, WY_SCAN_THREADS, is_metal4_chip, wy_f32_emits, wy_max_chunks, wy_needs,
    wy_rec_accepts, wy_rec_emits, wy_rec_launches, wy_scan_words, wy_three_drafts,
};
use crate::{delta_io_flags, io_match};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, load_key, plan_target,
};

const LACKS: &[Backend] = Backend::Metal.others();
const REC_SOURCE: &str = concat!(
    include_str!("../slot_chunk.metal"),
    include_str!("hh_metal.metal")
);
const WY_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("../slot_chunk.metal"),
    include_str!("../wy_common.metal"),
    include_str!("hh_wy_prep_metal.metal"),
    include_str!("hh_wy_rec_metal.metal")
);
/// Low default guess so Metal prefers native Householder recurrence.
const GUESS: f64 = 1.0e-13;
const ONE_THREADS: usize = 128;
const ONE_SMEM: usize = 512;
const REC_SMEM: usize = 256;
const V1_THREADS: usize = 256;
const V1_WIDE_THREADS: usize = 128;
/// Must match `MDH_V1_STEPS` in `hh_metal.metal`.
const V1_STEPS: usize = 18;
/// `MdhV1Smem` bytes for `V1_STEPS` staged steps (`< 16 KB`).
const V1_SMEM: usize = 14_336;
/// Max Householder rank for Metal 4 chunkwise WY.
const WY_MAX_HH: usize = 32;
const WY_MAX_TOKS: usize = 32;
const WY_THREADS: usize = 256;
const WY_VTILE: usize = 32;
const WY_SCAN_SMEM: usize = 2_048;
const WY_PREP_SMEM: usize = 26_624;
const WY_REC_SMEM_BF16: usize = 26_624;
const WY_REC_SMEM_F32: usize = 30_720;
const WY_DESC_WORDS: usize = 36;
const WY_PREP_BF16_WORDS: usize = 3_204;
const WY_PREP_F32_WORDS: usize = 6_276;
/// Work floor so 3-step WY beats 1-step portable delta_rows.
const WY_MIN_WORK: usize = 250_000_000;

tessera_lower::knob_table! {
    kernel "delta_hh_metal";
    rec_v1 = 1, knob 0..=1;
    dec_sgs = 4, knob 1..=8;
    one_row = 1, knob 0..=1;
    v1_wide_max, knob 0..=65536, dynamic;
    wy = 1, knob 0..=1;
    wy_min_rows = 512, knob 2..=65536;
    wy_max_hh = 2, knob 0..=32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HhMode {
    One128,
    One64,
    RecV1,
    RecV1Wide,
    Rec128,
    Rec64,
}

impl HhMode {
    fn entry(self) -> &'static str {
        match self {
            Self::One128 => "mdh_one_128",
            Self::One64 => "mdh_one_64",
            Self::RecV1 => "mdh_rec_v1_128",
            Self::RecV1Wide => "mdh_rec_w16_128",
            Self::Rec128 => "mdh_rec_128",
            Self::Rec64 => "mdh_rec_64",
        }
    }

    fn threads(self, dec_sgs: usize) -> usize {
        match self {
            Self::One128 | Self::One64 => ONE_THREADS,
            Self::RecV1 => V1_THREADS,
            Self::RecV1Wide => V1_WIDE_THREADS,
            Self::Rec128 | Self::Rec64 => dec_sgs * 32,
        }
    }

    fn v_tile(self, dec_sgs: usize) -> usize {
        match self {
            Self::One128 | Self::One64 | Self::RecV1Wide => 16,
            Self::RecV1 => 8,
            Self::Rec128 | Self::Rec64 => dec_sgs * 4,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::One128 | Self::One64 => ONE_SMEM,
            Self::RecV1 | Self::RecV1Wide => V1_SMEM,
            Self::Rec128 | Self::Rec64 => REC_SMEM,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_hh_metal_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS,
    accepts = hh_accepts,
    emits = hh_emits,
    needs = hh_needs(self),
    order = Order::PerConfig,
    source = hh_source(self),
    launches = hh_launches,
    commit = hh_commit,
    load_key = hh_key(self),
    no_spare,
)]
struct MetalDeltaHh {
    site: tessera_sites::Delta,
    keeping: Keeping,
    mode: HhMode,
    io_flags: u8,
    dec_sgs: usize,
}

fn hh_key(k: &MetalDeltaHh) -> u64 {
    let d = &k.site;
    load_key((
        k.mode as u8,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.householder,
        k.keeping as u8,
        k.io_flags,
        k.dec_sgs,
    ))
}

fn hh_accepts(k: &MetalDeltaHh, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.io_flags >> input) & 1) != 0, form),
        5 | 6 => !form.narrow(),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn hh_emits(k: &MetalDeltaHh, form: &dyn Stored) -> bool {
    io_match(((k.io_flags >> 5) & 1) != 0, form)
}

fn hh_needs(k: &MetalDeltaHh) -> Needs {
    Needs::metal(k.mode.threads(k.dec_sgs), k.mode.smem())
}

fn hh_source(k: &MetalDeltaHh) -> Source {
    Source::metal(REC_SOURCE, k.mode.entry())
}

fn hh_commit(k: &MetalDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalDeltaHh { keeping, ..*k })
}

fn hh_launches(k: &MetalDeltaHh, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let active_slots = d.rows.most().min(d.seqs);
    let packed = active_slots < d.seqs;
    let skip_out = k.keeping == Keeping::Commits;
    let store = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.io_flags) << 1)
        | (usize::from(skip_out) << 7)
        | (usize::from(packed) << 8)
        | (d.householder << 9);
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
        Arg::count(store),
    ]);
    let cols = k.mode.v_tile(k.dec_sgs);
    let across = (active_slots * d.heads * d.width.div_ceil(cols)).max(1);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: k.mode.threads(k.dec_sgs),
        },
    }]
}

fn hh_wy_needs(smem: usize) -> Needs {
    wy_needs(WY_SCAN_THREADS, smem)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_hh_metal_wy_prep",
    sizes = [self.max_chunks, self.site.heads, self.site.householder],
    work = self.max_chunks * self.site.heads * self.site.key_width * 128,
    guess = GUESS * 0.002,
    accepts = hh_prep_accepts,
    emits = wy_f32_emits,
    needs = hh_wy_needs(WY_PREP_SMEM),
    order = Order::PerConfig,
    source = Source::metal(WY_SOURCE, if self.bf_kq { "mdh_wy_prep_bf16" } else { "mdh_wy_prep_f32" }),
    launches = hh_prep_launches,
    load_key = load_key((
        11u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.householder,
        self.io_flags,
        self.max_chunks,
        self.bf_kq,
    )),
)]
struct MetalDeltaHhWyPrep {
    site: tessera_sites::Delta,
    max_chunks: usize,
    io_flags: u8,
    bf_kq: bool,
}

fn hh_prep_accepts(k: &MetalDeltaHhWyPrep, input: usize, form: &dyn Stored) -> bool {
    if input == 4 {
        return form.name() == "f32";
    }
    [0u8, 1, 3, 4]
        .get(input)
        .is_some_and(|&bit| io_match(((k.io_flags >> bit) & 1) != 0, form))
}

fn hh_prep_launches(k: &MetalDeltaHhWyPrep, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let store = 1usize | (usize::from(k.io_flags) << 1) | (d.householder << 9);
    let mut args: Vec<Arg> = (0..5).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(store),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.max_chunks.max(1),
            down: d.heads.max(1),
            threads: WY_SCAN_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "delta_hh_metal_wy_rec",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 2,
    guess = GUESS * 0.25,
    accepts = hh_rec_accepts,
    emits = hh_rec_emits,
    needs = hh_wy_needs(if self.bf_kq { WY_REC_SMEM_BF16 } else { WY_REC_SMEM_F32 }),
    order = Order::PerConfig,
    source = Source::metal(WY_SOURCE, if self.bf_kq { "mdh_wy_rec_bf16" } else { "mdh_wy_rec_f32" }),
    launches = hh_rec_launches,
    load_key = load_key((
        12u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.width,
        self.site.householder,
        self.io_flags,
        self.bf_kq,
    )),
)]
struct MetalDeltaHhWyRec {
    site: tessera_sites::Delta,
    io_flags: u8,
    bf_kq: bool,
}

fn hh_rec_accepts(k: &MetalDeltaHhWyRec, input: usize, form: &dyn Stored) -> bool {
    wy_rec_accepts(k.io_flags, input, form)
}

fn hh_rec_emits(k: &MetalDeltaHhWyRec, form: &dyn Stored) -> bool {
    wy_rec_emits(k.io_flags, form)
}

fn hh_rec_launches(k: &MetalDeltaHhWyRec, step: &Step) -> Vec<Launch> {
    let store = 1usize | (usize::from(k.io_flags) << 1) | (k.site.householder << 9);
    wy_rec_launches(&k.site, WY_VTILE, WY_THREADS, store, step)
}

fn wy_drafts(site: tessera_sites::Delta, io_flags: u8, reads: Vec<Read>) -> Option<Vec<Draft>> {
    let rows = site.rows.most();
    let max_toks = (64 / site.householder).clamp(2, WY_MAX_TOKS);
    let max_chunks = wy_max_chunks(rows, site.seqs, max_toks);
    let scan_words = wy_scan_words(site.seqs, max_chunks, WY_DESC_WORDS)?;
    let bf_kq = (io_flags & 3) == 3;
    let prep_word_stride = if bf_kq {
        WY_PREP_BF16_WORDS
    } else {
        WY_PREP_F32_WORDS
    };
    let prep_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(prep_word_stride)?;
    let scan = MetalWyScan {
        name: "delta_hh_metal_wy_scan",
        source: WY_SOURCE,
        entry: "mdh_wy_scan",
        key_tag: 10,
        smem: WY_SCAN_SMEM,
        site,
        max_toks,
        max_chunks,
    };
    let prep = MetalDeltaHhWyPrep {
        site,
        max_chunks,
        io_flags,
        bf_kq,
    };
    let rec = MetalDeltaHhWyRec {
        site,
        io_flags,
        bf_kq,
    };
    let prep_reads = [reads[0], reads[1], reads[3], reads[4], Read::Draft(0)];
    wy_three_drafts(
        scan,
        prep,
        rec,
        prep_reads,
        reads,
        [scan_words, prep_words, site.out()],
    )
}

fn pick_mode(site: &tessera_sites::Delta, tune: Tune, is_m4: bool) -> HhMode {
    let one = tune.one_row() == 1 && site.rows.most() == 1;
    if !one && site.key_width == 128 && site.householder <= V1_STEPS && tune.rec_v1() != 0 {
        let wide_max = tune.v1_wide_max(|| if is_m4 { 63 } else { 0 });
        return if site.rows.most() <= wide_max {
            HhMode::RecV1Wide
        } else {
            HhMode::RecV1
        };
    }
    match (site.key_width, one) {
        (128, true) => HhMode::One128,
        (64, true) => HhMode::One64,
        (128, false) => HhMode::Rec128,
        _ => HhMode::Rec64,
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: tessera_sites::Delta = tree.site(at)?;
    if site.vector_decay || site.householder <= 1 || site.householder > (u32::MAX >> 9) as usize {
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
    let io_flags = delta_io_flags(tree, at, &site.reads)?;
    let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
    let max_sgs = site.width.div_ceil(4).clamp(1, 8);
    let dec_sgs = tune.dec_sgs().clamp(1, max_sgs);
    let is_m4 = is_metal4_chip(&tree.chip);
    let mode = pick_mode(&site, tune, is_m4);
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let work = site
        .out()
        .saturating_mul(site.key_width)
        .saturating_mul(site.householder)
        .saturating_mul(4);
    let wy_ok = tree.keeping() == Keeping::Stores
        && tree.msl_bfloat
        && tree.tensor_ops
        && site.key_width == 128
        && site.householder <= tune.wy_max_hh().min(WY_MAX_HH)
        && site.rows.most() / site.seqs.max(1) >= tune.wy_min_rows()
        && work >= WY_MIN_WORK
        && tune.wy() != 0
        && is_m4;
    if wy_ok && let Some(drafts) = wy_drafts(site, io_flags, reads.clone()) {
        return Some(drafts);
    }
    let kernel = MetalDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        io_flags,
        dec_sgs,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

tessera_lower::rule!("delta_hh_metal", propose, lacks = LACKS);
