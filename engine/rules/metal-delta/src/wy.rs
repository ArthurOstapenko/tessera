//! Shared Metal 4 chunkwise WY scan kernel and helpers.

use crate::delta_io_flags;
use crate::delta_metal::GUESS;
use crate::io_match;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Keeping, Kernel, Launch, Needs, Read, Shape, Source, Step, T, Tree,
    load_key,
};

pub(crate) const WY_SCAN_THREADS: usize = 256;
pub(crate) const WY_REC_THREADS: usize = 128;
pub(crate) const WY_REC_SMEM: usize = 5_120;

pub(crate) struct WyReady {
    pub(crate) site: tessera_sites::Delta,
    pub(crate) io_flags: u8,
    pub(crate) reads: Vec<Read>,
}

pub(crate) fn wy_ready(
    tree: &Tree,
    at: T,
    vector_decay: bool,
    min_work: usize,
    wy_ok: impl FnOnce(usize) -> (bool, usize),
) -> Option<WyReady> {
    let site: tessera_sites::Delta = tree.site(at)?;
    if site.vector_decay != vector_decay
        || site.householder != 1
        || tree.keeping() != Keeping::Stores
    {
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
    let (enabled, min_rows) = wy_ok(rows);
    let work = site.out().saturating_mul(site.key_width).saturating_mul(4);
    if !enabled || rows < min_rows || rows < site.seqs.saturating_mul(2) || work < min_work {
        return None;
    }
    let io_flags = delta_io_flags(tree, at, &site.reads)?;
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    Some(WyReady {
        site,
        io_flags,
        reads,
    })
}

pub(crate) fn is_metal4_chip(chip: &str) -> bool {
    let Some(rest) = chip.strip_prefix("applegpu_g") else {
        return false;
    };
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    rest[..n].parse::<u32>().is_ok_and(|g| g >= 17)
}

pub(crate) fn wy_needs(threads: usize, smem: usize) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(threads, smem)
    }
}

pub(crate) fn wy_f32_emits<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

pub(crate) fn wy_max_chunks(rows: usize, seqs: usize, max_toks: usize) -> usize {
    rows.div_ceil(max_toks)
        .saturating_add(seqs.saturating_mul(2))
        .saturating_add(16)
        .min(rows)
}

pub(crate) fn wy_scan_words(seqs: usize, max_chunks: usize, desc_words: usize) -> Option<usize> {
    let head_pad = seqs.checked_add(3)? & !3;
    4usize
        .checked_add(head_pad)?
        .checked_add(max_chunks.checked_mul(desc_words)?)
}

pub(crate) fn wy_rec_accepts(io_flags: u8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((io_flags >> input) & 1) != 0, form),
        5 | 6 => !form.narrow(),
        7..=9 => form.name() == "f32",
        _ => false,
    }
}

pub(crate) fn wy_rec_emits(io_flags: u8, form: &dyn Stored) -> bool {
    io_match(((io_flags >> 5) & 1) != 0, form)
}

pub(crate) fn wy_rec_launches(
    d: &tessera_sites::Delta,
    vtile: usize,
    threads: usize,
    extra: usize,
    step: &Step,
) -> Vec<Launch> {
    // Reads: q..pos, scan, prep, state.
    let mut args: Vec<Arg> = (0..7).map(|i| step.read(i)).collect();
    args.extend([
        step.read(9),
        step.read(7),
        step.read(8),
        step.out(),
        Keeping::Stores.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(Keeping::Stores.rows(d.rows)),
        Arg::count(extra),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: d.width.div_ceil(vtile).max(1),
            down: (d.seqs * d.heads).max(1),
            threads,
        },
    }]
}

pub(crate) struct WyPlan {
    pub(crate) source: &'static str,
    pub(crate) scan: (&'static str, &'static str, u8, usize),
    pub(crate) prep: (&'static str, &'static str, u8, usize),
    pub(crate) rec: (&'static str, &'static str, u8, usize),
    pub(crate) chunk: usize,
    pub(crate) max_chunks: usize,
    pub(crate) words: [usize; 3],
}

pub(crate) fn wy_three_drafts<P: Kernel + 'static, R: Kernel + 'static, const NP: usize>(
    scan: MetalWyScan,
    prep: P,
    rec: R,
    prep_reads: [Read; NP],
    mut reads: Vec<Read>,
    words: [usize; 3],
) -> Option<Vec<Draft>> {
    let d0 = Draft::new(scan, [reads[5], reads[6]], words[0]);
    let d1 = Draft::new(prep, prep_reads, words[1]);
    let kept = reads.pop()?;
    reads.extend([Read::Draft(0), Read::Draft(1), kept]);
    let d2 = Draft::new(rec, reads, words[2]);
    Some(vec![d0, d1, d2])
}

pub(crate) fn wy_build_drafts(ready: WyReady, p: WyPlan) -> Option<Vec<Draft>> {
    let (site, io_flags, reads) = (ready.site, ready.io_flags, ready.reads);
    let scan = MetalWyScan {
        name: p.scan.0,
        source: p.source,
        entry: p.scan.1,
        key_tag: p.scan.2,
        smem: p.scan.3,
        site,
        max_toks: p.chunk,
        max_chunks: p.max_chunks,
    };
    let prep = MetalWyPrep {
        name: p.prep.0,
        source: p.source,
        entry: p.prep.1,
        key_tag: p.prep.2,
        chunk: p.chunk,
        smem: p.prep.3,
        site,
        max_chunks: p.max_chunks,
        io_flags,
    };
    let rec = MetalWyRec {
        name: p.rec.0,
        source: p.source,
        entry: p.rec.1,
        key_tag: p.rec.2,
        vtile: p.rec.3,
        threads: WY_REC_THREADS,
        smem: WY_REC_SMEM,
        site,
        io_flags,
    };
    let prep_reads = [
        reads[0],
        reads[1],
        reads[2],
        reads[3],
        reads[4],
        Read::Draft(0),
    ];
    wy_three_drafts(scan, prep, rec, prep_reads, reads, p.words)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = [self.site.seqs, self.site.rows.most()],
    work = self.site.rows.most() * self.site.seqs,
    guess = GUESS * 0.001,
    accepts = scan_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_SCAN_THREADS, self.smem),
    order = Order::PerConfig,
    source = Source::metal(self.source, self.entry),
    launches = scan_launches,
    load_key = load_key((self.key_tag, self.site.seqs, self.site.rows, self.max_toks, self.max_chunks)),
)]
pub(crate) struct MetalWyScan {
    pub(crate) name: &'static str,
    pub(crate) source: &'static str,
    pub(crate) entry: &'static str,
    pub(crate) key_tag: u8,
    pub(crate) smem: usize,
    pub(crate) site: tessera_sites::Delta,
    pub(crate) max_toks: usize,
    pub(crate) max_chunks: usize,
}

fn scan_accepts(_: &MetalWyScan, input: usize, form: &dyn Stored) -> bool {
    input <= 1 && !form.narrow()
}

fn scan_launches(k: &MetalWyScan, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.site.seqs),
        Arg::size(Keeping::Stores.rows(k.site.rows)),
        Arg::count(k.max_toks),
        Arg::count(k.max_chunks),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: 1,
            down: 1,
            threads: WY_SCAN_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = [self.max_chunks, self.site.heads, self.chunk],
    work = self.max_chunks * self.site.heads * (self.site.key_width + self.site.width) * self.chunk * 2,
    guess = GUESS * 0.002,
    accepts = prep_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_SCAN_THREADS, self.smem),
    order = Order::PerConfig,
    source = Source::metal(self.source, self.entry),
    launches = prep_launches,
    load_key = load_key((
        self.key_tag,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.width,
        self.io_flags,
        self.max_chunks,
        self.chunk,
    )),
)]
pub(crate) struct MetalWyPrep {
    pub(crate) name: &'static str,
    pub(crate) source: &'static str,
    pub(crate) entry: &'static str,
    pub(crate) key_tag: u8,
    pub(crate) chunk: usize,
    pub(crate) smem: usize,
    pub(crate) site: tessera_sites::Delta,
    pub(crate) max_chunks: usize,
    pub(crate) io_flags: u8,
}

fn prep_accepts(k: &MetalWyPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.io_flags >> input) & 1) != 0, form),
        5 => form.name() == "f32",
        _ => false,
    }
}

fn prep_launches(k: &MetalWyPrep, step: &Step) -> Vec<Launch> {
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
    name = self.name,
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 2,
    guess = GUESS * 0.25,
    accepts = rec_accepts,
    emits = rec_emits,
    needs = wy_needs(self.threads, self.smem),
    order = Order::PerConfig,
    source = Source::metal(self.source, self.entry),
    launches = rec_launches,
    load_key = load_key((
        self.key_tag,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.width,
        self.io_flags,
        self.vtile,
        self.entry,
    )),
)]
pub(crate) struct MetalWyRec {
    pub(crate) name: &'static str,
    pub(crate) source: &'static str,
    pub(crate) entry: &'static str,
    pub(crate) key_tag: u8,
    pub(crate) vtile: usize,
    pub(crate) threads: usize,
    pub(crate) smem: usize,
    pub(crate) site: tessera_sites::Delta,
    pub(crate) io_flags: u8,
}

fn rec_accepts(k: &MetalWyRec, input: usize, form: &dyn Stored) -> bool {
    wy_rec_accepts(k.io_flags, input, form)
}

fn rec_emits(k: &MetalWyRec, form: &dyn Stored) -> bool {
    wy_rec_emits(k.io_flags, form)
}

fn rec_launches(k: &MetalWyRec, step: &Step) -> Vec<Launch> {
    wy_rec_launches(&k.site, k.vtile, k.threads, usize::from(k.io_flags), step)
}
