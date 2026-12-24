//! Shared Metal 4 chunkwise WY scan kernel and helpers.

use crate::delta_metal::GUESS;
use crate::io_match;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Keeping, Kernel, Launch, Needs, Read, Shape, Source, Step, load_key, sites,
};

pub(crate) const WY_SCAN_THREADS: usize = 256;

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
    d: &sites::Delta,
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

pub(crate) fn wy_three_drafts<P: Kernel + 'static, R: Kernel + 'static>(
    scan: MetalWyScan,
    prep: P,
    rec: R,
    prep_reads: impl IntoIterator<Item = Read>,
    reads: Vec<Read>,
    words: [usize; 3],
) -> Option<Vec<Draft>> {
    let d0 = Draft::new(scan, [reads[5], reads[6]], words[0]);
    let d1 = Draft::new(prep, prep_reads, words[1]);
    let mut rec_reads = reads;
    let kept = rec_reads.pop()?;
    rec_reads.extend([Read::Draft(0), Read::Draft(1), kept]);
    let d2 = Draft::new(rec, rec_reads, words[2]);
    Some(vec![d0, d1, d2])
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
    pub(crate) site: sites::Delta,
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
