//! CUDA picked trellis matmul for MoE experts.

use super::mma::is_k2_spec;
use super::moe_decode::{CodedChain, MixSite, match_mix, walk_chain};
use super::moe_split::{
    DecodeKnobs, apply_decode_trip, book_k_entry, propose_split, single_book_only,
};
use super::{
    arg_bits, cast_kernel, elem, find_matmul, is_k2_form, k2_l2_ok, max_tiles, meta_len, mx8_codes,
    pre_len, pre_name, pre_needs, pre_smem, prefill_defs, prefill_source_with, prep_entry, sm120,
    trellis_source_with,
};
use crate::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_launch};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
};
use tessera_mem::trellis::{MUL1_F16_BOOK, parse_form_half, parse_mix_half};

pub(crate) const BLOCK: usize = 128;
pub(crate) const THREADS: usize = 256;
pub(crate) const SMEM: usize = 4096 * 4;
const PF_SMEM: usize = SMEM + 128;
const PREP_SMEM: usize = SMEM + 512;
const PREP2_SMEM: usize = 2 * SMEM + 512;
const PREP_MX8_SMEM: usize = 1024;
const PREP2_MX8_SMEM: usize = 1536;
const GROUP_SMEM: usize = (2064 + 8 * 1024) * 4;

fn prep_smem(dual: bool, mx8: bool) -> usize {
    match (dual, mx8) {
        (true, true) => PREP2_MX8_SMEM,
        (false, true) => PREP_MX8_SMEM,
        (true, false) => PREP2_SMEM,
        (false, false) => PREP_SMEM,
    }
}

const PTR_XSLOT1: u32 = 8;
const PTR_TILE_OUT: u32 = 16;
const PTR_TILE_EXTRA: u32 = 32;
const PTR_ROT_OUT: u32 = 64;
const PTR_MIX_OUT: u32 = 128;
const PTR_ZERO_PHASE: u32 = 1 << 24;
const PTR_MIX_W_BF16: u32 = 1 << 25;
const PTR_MIX_IN_BF16: u32 = 1 << 26;
const PTR_SU_IN: u32 = 1 << 27;

use super::tune::PickedTune;

fn pre_smem_of(k: &PickedPrefill) -> usize {
    let k2 = k.mx8 && k.site.turned && k.bits == 4 && k.book == 1;
    if k.bits == 9 {
        return ((k.bm / 8) * 512 * 4 + 2304 * 4).max(25088);
    }
    pre_smem(k.bm, k.mx8, k2 && k2_l2_ok(k.bm, k.min_blocks))
}

fn picked_name(turned: bool, grouped: bool) -> &'static str {
    match (grouped, turned) {
        (true, true) => "picked_pf_t",
        (true, false) => "picked_pf",
        (false, true) => "picked_trellis_t",
        (false, false) => "picked_trellis",
    }
}

/// Grouped decode entry names in `mma.cu` for tile `$tile`.
macro_rules! pf_entry {
    ($tile:literal, $k2:expr, $book:expr, $bits:expr) => {
        match ($k2, $book, $bits) {
            (true, _, 9) => concat!("ptr_pf", $tile, "_k4p5_gen"),
            (true, _, _) => concat!("ptr_pf", $tile, "_k2_gen"),
            (false, 2, 6) => concat!("ptr_pf", $tile, "_t"),
            (false, 2, 8) => concat!("ptr_pf", $tile, "_k4_t"),
            (false, 2, _) => concat!("ptr_pf", $tile, "_pmcgx_t"),
            (false, b, k) => book_k_entry!(
                ["ptr_pf", $tile, "_"],
                "",
                b,
                k,
                concat!("ptr_pf", $tile, "_gen")
            ),
        }
    };
}

fn entry_name(k: &PickedTrellis) -> &'static str {
    let k2 = is_k2_form(k.bits, k.book);
    let book = if k.site.turned { k.book } else { u32::MAX };
    match k.bm {
        Some(8) => pf_entry!(1, k2, book, k.bits),
        Some(16) => pf_entry!(2, k2, book, k.bits),
        Some(_) => pf_entry!(4, k2, book, k.bits),
        None => match (k2, book, k.bits) {
            (true, _, 9) => "ptr_k4p5_gen",
            (true, _, _) => "ptr_k2_gen",
            (false, 2, 6) => "ptr_k3_pmcgx_t",
            (false, 2, 8) => "ptr_k4_pmcgx_t",
            (false, 2, _) => "ptr_pmcgx_t",
            (false, b, bits) => book_k_entry!(["ptr_"], "_t", b, bits, "ptr_gen"),
        },
    }
}

fn picked_source(k: &PickedTrellis) -> Source {
    let entry = entry_name(k);
    let spec_k2 = k.bm.is_some() && is_k2_spec(k.bits, k.book);
    let mut defs = k.dk.defs(entry, k.bm, spec_k2);
    if k.bits == 9 {
        defs.push(("TRELLIS_K4P5", 1));
    }
    defs.push(("MMA_ONLY_KIND", if k.bm.is_some() { 3 } else { 2 }));
    if is_k2_form(k.bits, k.book) {
        defs.push(("MMA_ONLY_K2_GEN", 1));
        if spec_k2 {
            defs.extend([
                ("MMA_K2_BOOK", k.book as usize),
                ("MMA_K2_BITS", k.bits as usize),
                ("MMA_K2_TURNED", usize::from(k.site.turned)),
                ("MMA_K2_SPLIT", 0),
            ]);
        }
    }
    single_book_only(&mut defs, &k.site, k.bits, k.book);
    if let Some(bm) = k.bm {
        let nt = match bm {
            8 => 1,
            16 => 2,
            _ => 4,
        };
        defs.push(("MMA_ONLY_NT", nt));
    }
    let s = &k.site;
    trellis_source_with(entry, io_defs(defs, s.x_bf16, s.y_bf16, s.o_bf16))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_name(self.site.turned, self.bm.is_some())),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = picked_width_needs(self),
    order = Order::PerConfig,
    source = picked_source(self),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.count,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (
            self.site.x_bf16,
            self.site.y_bf16,
            self.site.o_bf16,
            self.bm,
            self.dk.evict,
            self.dk.pf_min_blocks,
        ),
    )),
    unproven,
)]
/// Picked trellis matmul over the experts each row selects.
struct PickedTrellis {
    site: Coded,
    bits: u32,
    book: u32,
    bm: Option<usize>,
    dk: DecodeKnobs,
}

pub(crate) fn picked_needs(grouped: bool) -> Needs {
    Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, if grouped { PF_SMEM } else { SMEM }, THREADS)
    }
}

fn pf_smem_bytes(k: &PickedTrellis) -> usize {
    if k.bits == 9 {
        PF_SMEM + 1024
    } else if k.bm.is_some_and(|bm| bm < 32) && is_k2_spec(k.bits, k.book) {
        (2048 + 2 * 256 * k.bits as usize) * 4 + 128
    } else {
        PF_SMEM
    }
}

fn picked_width_needs(k: &PickedTrellis) -> Needs {
    let mut need = picked_needs(k.bm.is_some());
    if k.bm.is_some() {
        need.group_bytes = pf_smem_bytes(k);
    } else if k.bits == 9 {
        need.group_bytes += 1024;
    }
    need
}

fn load(k: &PickedTrellis, _: usize) -> Option<Load> {
    let Some(bm) = k.bm else {
        let mut load = k.site.load(BLOCK, THREADS);
        apply_decode_trip(k.site, &mut load);
        return Some(load);
    };
    let s = k.site;
    let tiles = max_tiles(s.rows, s.count, bm);
    let mut load = s.load(BLOCK, THREADS);
    load.threads = (s.n / BLOCK) * tiles * THREADS;
    load.reads[0] = s.form.bytes(tiles * s.n * s.k) as f64;
    load.reads[2] = (4 * meta_len(s.rows, s.count, bm)) as f64;
    if s.turned {
        load.reads[3] = (4 * tiles * s.k) as f64;
        load.reads[4] = (4 * tiles * s.n) as f64;
    }
    load.group_bytes = pf_smem_bytes(k) as f64;
    load.trip.bf16_flops = (2 * bm * BLOCK * BLOCK / THREADS) as f64;
    if s.turned {
        load.trip.float = (bm * BLOCK * 8 / THREADS) as f64;
    }
    Some(load)
}

fn launches(k: &PickedTrellis, step: &Step) -> Vec<Launch> {
    let down = match k.bm {
        Some(bm) => max_tiles(k.site.rows, k.site.count, bm),
        None => k.site.rows,
    };
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down,
        threads: THREADS,
    };
    let mut args = k.site.args(step, arg_bits(k.bits, k.book), k.book);
    args.push(Arg::value(&k.site.cap));
    vec![Launch { args, shape }]
}

fn u32_form(_: &PickGroup, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn u32_in(g: &PickGroup, _: usize, form: &dyn Stored) -> bool {
    u32_form(g, form)
}

/// Groups routed rows by expert into fixed tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = u32_in,
    emits = u32_form,
    needs = needs(Backend::Cuda, GROUP_SMEM, THREADS),
    order = Order::PerConfig,
    source = trellis_source_with("ptr_group", std::iter::once(("MMA_ONLY_KIND", 4)).chain(self.min_blocks.map(|v| ("PTR_GROUP_BLK", v)))),
    launches = group_launches,
    load = group_load,
    load_key = tessera_lower::load_key((self.rows, self.count, self.first, self.bm, self.min_blocks)),
    shared,
    unproven,
)]
struct PickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    min_blocks: Option<usize>,
}

/// Sorts `site`'s picks at `ids` into `bm`-row tiles.
pub(crate) fn group_draft(tree: &Tree, site: &Coded, ids: T, bm: usize) -> Draft {
    let min_blocks =
        PickedTune::at(&tree.knobs, crate::plan_target(tree, site.rows)).group_min_blocks();
    let group = PickGroup {
        rows: site.rows,
        count: site.count,
        first: site.first,
        bm,
        min_blocks,
    };
    let len = meta_len(site.rows, site.count, bm);
    Draft::new(group, [Read::Node(ids)], len)
}

fn group_load(g: &PickGroup, _: usize) -> Option<Load> {
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: g.rows.div_ceil(THREADS) as f64,
        reads: vec![(4 * g.rows) as f64],
        written: (4 * meta_len(g.rows, g.count, g.bm)) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn group_launches(g: &PickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Rotates and quantizes routed inputs per tile block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = match (self.dual, self.mx8) {
        (true, true) => "picked_trellis_prep2",
        (true, false) => "picked_trellis_prep2_f16",
        (false, true) => "picked_trellis_prep",
        (false, false) => "picked_trellis_prep_f16",
    },
    sizes = [self.rows, self.k, self.bm],
    work = if self.dual { 2 } else { 1 } * self.rows * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = pre_needs(prep_smem(self.dual, self.mx8)),
    order = Order::PerConfig,
    source = prefill_source_with(
        prep_entry(self.dual, self.mx8, self.x_bf16),
        prefill_defs(
            true,
            self.mx8,
            true,
            self.min_blocks.map(|v| ("DTR_PREP_BLK", v)),
            [self.x_bf16, false, false],
        ),
    ),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.rows, self.k, self.count, self.repeat, self.first, self.bm, self.turned, self.dual,
        self.mx8, self.x_bf16, self.min_blocks,
    )),
    shared,
    unproven,
)]
struct PickedPrep {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    first: usize,
    su_firsts: [usize; 2],
    bm: usize,
    turned: bool,
    dual: bool,
    mx8: bool,
    x_bf16: bool,
    min_blocks: Option<u32>,
}

fn prep_accepts(p: &PickedPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        1 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

fn prep_launches(p: &PickedPrep, step: &Step) -> Vec<Launch> {
    let su = |i: usize| Arg::at(step.reads[i + 2], p.su_firsts[i] * p.k);
    let mut args = if p.dual {
        vec![step.read(0), step.read(1), su(0), su(1), step.out()]
    } else {
        let s0 = if p.turned { su(0) } else { step.read(0) };
        vec![step.read(0), step.read(1), s0, step.out()]
    };
    for c in [p.rows, p.k, p.count, p.repeat, p.first, p.bm] {
        args.push(Arg::count(c));
    }
    if !p.dual {
        args.push(Arg::count(usize::from(p.turned)));
    }
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: p.k / BLOCK,
            down: max_tiles(p.rows, p.count, p.bm),
            threads: THREADS,
        },
    }]
}

fn prep_load(p: &PickedPrep, _: usize) -> Option<Load> {
    let x_bytes = (elem(p.x_bf16) * (p.rows / p.repeat) * p.k) as f64;
    let meta_bytes = (4 * meta_len(p.rows, p.count, p.bm)) as f64;
    let su_bytes = (4 * p.count * p.k) as f64;
    let reads = if p.dual {
        vec![x_bytes, meta_bytes, su_bytes, su_bytes]
    } else if p.turned {
        vec![x_bytes, meta_bytes, su_bytes]
    } else {
        vec![x_bytes, meta_bytes]
    };
    let slots = if p.dual { 2 } else { 1 };
    Some(Load {
        reads,
        written: (slots * if p.mx8 { 1 } else { 2 } * p.rows * p.k) as f64,
        threads: (p.k / BLOCK) * max_tiles(p.rows, p.count, p.bm) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: prep_smem(p.dual, p.mx8) as f64,
        ..Load::default()
    })
}

fn pre_uses_k2(k: &PickedPrefill) -> bool {
    !k.mx8 || is_k2_form(k.bits, k.book)
}

/// One picked prefill entry and its BF16 variants.
macro_rules! pre_row {
    ($($part:tt),*) => {
        [
            concat!($($part),*),
            concat!($($part,)* "_ob"),
            concat!($($part,)* "_yb"),
            concat!($($part,)* "_yob"),
            concat!($($part,)* "_mwb"),
            concat!($($part,)* "_omwb"),
        ]
    };
}

/// Picked prefill entry rows in `prefill.cu` for `$nt` tile rows.
macro_rules! pre_rows {
    ($nt:literal, $k:expr, $k2:expr) => {
        match ($k2, $k.site.turned, $k.book, $k.bits) {
            (true, _, 3, 9) => pre_row!("ptr_pre", $nt, "_pmul_k9"),
            (true, _, 3, _) => pre_row!("ptr_pre", $nt, "_pmul_k2"),
            (true, _, 4, _) => pre_row!("ptr_pre", $nt, "_pmul1x_k2"),
            (true, _, 2, _) => pre_row!("ptr_pre", $nt, "_pmcgx_k2"),
            (true, _, 1, _) => pre_row!("ptr_pre", $nt, "_mul1_f16"),
            (true, _, _, _) => pre_row!("ptr_pre", $nt, "_mcg_f16"),
            (false, true, 0, 4) => pre_row!("ptr_pre", $nt, "_k2_mcg_t"),
            (false, true, 0, 6) => pre_row!("ptr_pre", $nt, "_k3_mcg_t"),
            (false, true, 0, 8) => pre_row!("ptr_pre", $nt, "_k4_mcg_t"),
            (false, true, 1, 4) => pre_row!("ptr_pre", $nt, "_k2_mul1_t"),
            (false, true, 1, 6) => pre_row!("ptr_pre", $nt, "_k3_mul1_t"),
            (false, true, 1, 8) => pre_row!("ptr_pre", $nt, "_k4_mul1_t"),
            (false, true, 4, 4) => pre_row!("ptr_pre", $nt, "_k2_pmul1x_t"),
            (false, true, 4, 6) => pre_row!("ptr_pre", $nt, "_k3_pmul1x_t"),
            (false, true, 4, 8) => pre_row!("ptr_pre", $nt, "_k4_pmul1x_t"),
            (false, true, 2, 6) => pre_row!("ptr_pre", $nt, "_t"),
            (false, true, 2, 8) => pre_row!("ptr_pre", $nt, "_k4_t"),
            (false, true, 2, _) => pre_row!("ptr_pre", $nt, "_pmcgx_t"),
            (false, _, _, _) => pre_row!("ptr_pre", $nt, "_gen"),
        }
    };
}

fn pre_entry(k: &PickedPrefill, mix_bf16: bool) -> &'static str {
    let k2 = pre_uses_k2(k);
    let [plain, ob, yb, yob, mwb, omwb] = if k.bm == 128 {
        pre_rows!(16, k, k2)
    } else {
        pre_rows!(8, k, k2)
    };
    match (mix_bf16, k.site.y_bf16, k.site.o_bf16) {
        (true, _, true) => omwb,
        (true, _, false) => mwb,
        (false, true, true) => yob,
        (false, true, false) => yb,
        (false, false, true) => ob,
        (false, false, false) => plain,
    }
}

fn pre_source(k: &PickedPrefill) -> Source {
    let mix_bf16 = (k.post_flags & (PTR_MIX_W_BF16 | PTR_MIX_IN_BF16)) != 0;
    let (k2, s) = (pre_uses_k2(k), &k.site);
    let entry = pre_entry(k, mix_bf16);
    let only_pmcgx = !k2 && s.turned && k.book == 2;
    let only_mul1 = !k2 && s.turned && matches!(k.book, 0 | 1 | 4) && matches!(k.bits, 4 | 6 | 8);
    let blk_def = match (k.bm, only_pmcgx || only_mul1) {
        (128, true) => "DTR_T16_BLK",
        (128, false) => "DTR_GEN16_BLK",
        (_, true) => "DTR_T8_BLK",
        (_, false) => "DTR_GEN8_BLK",
    };
    let mut defs = prefill_defs(
        true,
        k.mx8,
        only_pmcgx,
        k.min_blocks.map(|v| (blk_def, v)),
        [false, s.y_bf16, s.o_bf16],
    );
    if k.bits == 9 {
        defs.push(("TRELLIS_K4P5", 1));
    }
    if mix_bf16 {
        defs.push(("PTR_MIX_W_BF16_KEY", 1));
    }
    if only_mul1 {
        defs.push(("PTR_PRE_ONLY_MUL1", 1));
        defs.push(("PRE_ONLY_NT", if k.bm == 128 { 16 } else { 8 }));
        defs.push(("PRE_ONLY_K2", k.bits as usize));
        defs.push(("PRE_ONLY_BOOK", k.book as usize));
    } else if !only_pmcgx {
        defs.push(("PTR_PRE_ONLY_GEN", 1));
        defs.push(("PRE_ONLY_NT", if k.bm == 128 { 16 } else { 8 }));
        if k2 {
            defs.push(("PRE_ONLY_K2_GEN", 1));
            defs.push(("PRE_ONLY_BOOK", k.book as usize));
        }
    }
    prefill_source_with(entry, defs)
}

/// Large-tile picked trellis prefill with pre-packed B-fragments.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(pre_name(self.site.turned, self.mx8, self.bm)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = pre_accepts,
    emits = self.site.emits(form),
    needs = pre_needs(pre_smem_of(self)),
    order = if self.mix_k > 0 { Order::Any } else { Order::PerConfig },
    load_key = tessera_lower::load_key((
        (self.bm, self.mx8, self.min_blocks, self.site.y_bf16, self.site.o_bf16),
        (
            self.site.rows,
            self.site.n,
            self.site.k,
            self.site.count,
            self.site.turned,
            self.site.post,
            self.post_flags,
            self.mix_k,
        ),
        self.site.form.name(),
    )),
    source = pre_source(self),
    launches = pre_launches,
    load = pre_load,
    unproven,
)]
struct PickedPrefill {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
    mx8: bool,
    min_blocks: Option<u32>,
    post_flags: u32,
    mix_k: u32,
    aux_first: usize,
    su_firsts: [usize; 2],
}

fn pre_accepts(k: &PickedPrefill, input: usize, form: &dyn Stored) -> bool {
    let extra_idx = 3 + usize::from(k.site.turned);
    let has_extra = k.site.has_extra();
    let aux_idx = extra_idx + usize::from(has_extra);
    let mix_w_bf16 = (k.post_flags & PTR_MIX_W_BF16) != 0;
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.site.form.name(),
        2 => form.name() == "u32",
        i if has_extra && i == extra_idx => x_accepts(k.site.o_bf16, form),
        i if k.mix_k > 0 && i == aux_idx => x_accepts(mix_w_bf16, form),
        _ => form.name() == "f32",
    }
}

fn pre_launches(k: &PickedPrefill, step: &Step) -> Vec<Launch> {
    let s = k.site;
    let extra_idx = 3 + usize::from(s.turned);
    let has_extra = s.has_extra();
    let aux_idx = extra_idx + usize::from(has_extra);
    let has_aux = (k.post_flags & (PTR_ROT_OUT | PTR_MIX_OUT)) != 0;
    let post_val = s.post | k.post_flags | (k.mix_k << 8);
    let make_args = |post_arg: u32| {
        let aux = if (k.post_flags & PTR_ROT_OUT) != 0 {
            Arg::at(step.reads[aux_idx], k.aux_first * s.n)
        } else {
            step.read(if has_aux { aux_idx } else { 0 })
        };
        let su_at = ((k.post_flags & PTR_SU_IN) != 0).then_some(aux_idx + usize::from(has_aux));
        let su_arg = |off: usize| match su_at {
            Some(i) => Arg::at(step.reads[i + off], k.su_firsts[off] * s.k),
            None => step.read(0),
        };
        let mut args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            s.read_sv(step, 3),
            step.read(if has_extra { extra_idx } else { 0 }),
            aux,
            step.out(),
        ];
        for c in [s.rows, s.n, s.k, s.count, s.first] {
            args.push(Arg::count(c));
        }
        let bits = if pre_uses_k2(k) { k.bits } else { k.bits / 2 };
        args.extend([
            Arg::value(&bits),
            Arg::value(&k.book),
            Arg::count(usize::from(s.turned)),
            Arg::value(&post_arg),
            Arg::value(&s.cap),
            su_arg(0),
            su_arg(1),
        ]);
        args
    };
    let main = Launch {
        args: make_args(post_val),
        shape: Shape::Grid {
            across: s.n / BLOCK,
            down: max_tiles(s.rows, s.count, k.bm),
            threads: THREADS,
        },
    };
    if k.mix_k > 0 {
        let out_rows = s.rows / k.mix_k as usize;
        let zero = Launch {
            args: make_args(post_val | PTR_ZERO_PHASE),
            shape: Shape::Grid {
                across: (out_rows * s.n / 4).div_ceil(THREADS),
                down: 1,
                threads: THREADS,
            },
        };
        return vec![zero, main];
    }
    vec![main]
}

fn pre_load(k: &PickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let tiles = max_tiles(s.rows, s.count, k.bm);
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * s.rows * s.k) as f64,
        s.form.bytes(tiles * s.n * s.k) as f64,
        (4 * meta_len(s.rows, s.count, k.bm)) as f64,
    ];
    if s.turned {
        reads.push((4 * tiles * s.n) as f64);
    }
    let o_elem = elem(s.o_bf16);
    match s.post {
        1 => reads.push((o_elem * s.n) as f64),
        2 | 4 | 7 => reads.push((o_elem * s.rows * s.n) as f64),
        _ => {}
    }
    if (k.post_flags & PTR_ROT_OUT) != 0 {
        reads.push((4 * tiles * s.n) as f64);
    } else if k.mix_k > 0 {
        let w_elem = elem((k.post_flags & PTR_MIX_W_BF16) != 0);
        reads.push((w_elem * s.rows) as f64);
    }
    let written = if (k.post_flags & PTR_ROT_OUT) != 0 {
        (if k.mx8 { 1 } else { 2 } * s.rows * s.n) as f64
    } else if k.mix_k > 0 {
        // Each reduction rereads and rewrites an f32 output line.
        let out_bytes = (4 * (s.rows / k.mix_k as usize) * s.n) as f64;
        reads.extend(std::iter::repeat_n(out_bytes, k.mix_k as usize));
        out_bytes * f64::from(k.mix_k + 1)
    } else {
        (elem(s.y_bf16) * s.rows * s.n) as f64
    };
    let mut load = Load {
        reads,
        written,
        threads: (s.n / BLOCK) * max_tiles(s.rows, s.count, k.bm) * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pre_smem_of(k) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.fp8_flops = (2 * k.bm * BLOCK * BLOCK / THREADS) as f64;
    Some(load)
}

pub fn parse_trellis(site: &Coded) -> Option<(u32, u32)> {
    let name = site.form.name();
    // Expert sets have no mul1-f16 kernels.
    parse_form_half(name)
        .filter(|&(_, book)| book != MUL1_F16_BOOK)
        .or_else(|| parse_mix_half(name).map(|b| (0, b)))
}

pub fn coded_compute(tree: &Tree, at: T, skip: Option<T>) -> Option<Compute> {
    find_matmul(tree, at, skip, 12).map(|mm| tree.compute_at(mm))
}

pub fn prefill_min_rows(tree: &Tree, rows: usize, count: usize) -> usize {
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, rows));
    tune.pre_min_rows(|| count.saturating_mul(tune.pre_min_rows_per_expert()))
}

pub(crate) fn prefill_bm_with(tune: PickedTune<'_>, rows: usize, count: usize, mx8: bool) -> usize {
    let per = tune.pre_bm_rows_per_expert();
    match tune.pre_bm() {
        Some(v) if v >= 128 => 128,
        Some(_) => 64,
        None if mx8 && rows >= count.saturating_mul(per) => 128,
        None => 64,
    }
}

pub(crate) fn prefill_bm(tree: &Tree, rows: usize, count: usize, mx8: bool) -> usize {
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, rows));
    prefill_bm_with(tune, rows, count, mx8)
}

pub(crate) fn group_bm(tree: &Tree, rows: usize, count: usize) -> usize {
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, rows));
    if rows >= count.saturating_mul(tune.group_bm32_per_expert()) {
        32
    } else if rows >= count.saturating_mul(tune.group_bm16_per_expert()) {
        16
    } else {
        8
    }
}

/// Prep: two scaled slots, or one rotated slot.
fn prep_draft(prep: PickedPrep, x: T, su: [T; 2], bm: usize, mx8_tile: bool) -> Draft {
    let len = pre_len(prep.rows, prep.count, prep.k, bm, mx8_tile);
    let mut reads = vec![Read::Node(x), Read::Draft(0), Read::Node(su[0])];
    if prep.dual {
        reads.push(Read::Node(su[1]));
    }
    Draft::new(prep, reads, if prep.dual { 2 * len } else { len })
}

/// Fuses picked MoE prefill: PickGroup + ptr_prep2 + up + gate(ROT_OUT) + down(+Mix).
fn try_fuse_moe_prefill(tree: &Tree, down_at: T, mix: Option<&MixSite>) -> Option<Vec<Draft>> {
    let CodedChain {
        mut down,
        down_reads,
        dk2,
        dbook,
        mut gate,
        gate_reads,
        gk2,
        gbook,
        mut up,
        up_reads,
        uk2,
        ubook,
        compute,
    } = walk_chain(tree, down_at)?;
    let fallback_rows = mix.map_or(down.rows, |mx| mx.rows);
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, fallback_rows));
    let pre_min = tune.pre_min_rows(|| down.count.saturating_mul(tune.pre_min_rows_per_expert()));
    if down.rows < pre_min || gate.rows <= gate.repeat {
        return None;
    }
    let k2 = !mx8_codes(&[(gk2, gbook), (uk2, ubook), (dk2, dbook)]);
    // Exact fuses only chains with the grouped path's rounding.
    let declined = k2 || mix.is_some() || down.x_bf16 || down.rows < tune.group_min_rows();
    if compute == Compute::Exact && declined {
        return None;
    }
    let mx8 = compute == Compute::Bf16 && !k2;
    let bm = prefill_bm_with(tune, down.rows, down.count, mx8);
    let prep_blk = tune.prep_min_blocks().map(|v| v as u32);
    let pre_blk = tune.pre_min_blocks().map(|v| v as u32);

    // Gate emits packed xpre for down.
    up.y_bf16 = gate.o_bf16;
    gate.y_bf16 = false;

    let (mix_flags, mix_k, out_len, cast_bf16) = match mix {
        Some(mx) => {
            if (down.n, down.rows) != (mx.out_dim, mx.rows * mx.k_top) {
                return None;
            }
            let in_bf16 = down.y_bf16;
            down.y_bf16 = false;
            let flags = PTR_MIX_OUT
                | if mx.w_bf16 { PTR_MIX_W_BF16 } else { 0 }
                | if in_bf16 { PTR_MIX_IN_BF16 } else { 0 };
            (flags, mx.k_top as u32, mx.rows * down.n, mx.out_bf16)
        }
        None => (0, 0, down.rows * down.n, false),
    };

    let one_slot = tune.one_slot() == 1;
    let prep2 = PickedPrep {
        rows: gate.rows,
        k: gate.k,
        count: gate.count,
        repeat: gate.repeat,
        first: gate.first,
        su_firsts: [up.su_first, gate.su_first],
        bm,
        turned: true,
        dual: !one_slot,
        mx8,
        x_bf16: gate.x_bf16,
        min_blocks: prep_blk,
    };
    let su_in = if one_slot { PTR_SU_IN } else { 0 };
    let mk_pre = |site, bits, book, post_flags, mix_k, aux_first, su_firsts| PickedPrefill {
        site,
        bits,
        book,
        bm,
        mx8,
        min_blocks: pre_blk,
        post_flags,
        mix_k,
        aux_first,
        su_firsts,
    };
    let up_k = mk_pre(up, uk2, ubook, PTR_TILE_OUT, 0, 0, [0, 0]);
    let gate_flags = if one_slot { 0 } else { PTR_XSLOT1 } | PTR_TILE_EXTRA | PTR_ROT_OUT | su_in;
    let gate_k = mk_pre(
        gate,
        gk2,
        gbook,
        gate_flags,
        0,
        down.su_first,
        [gate.su_first, up.su_first],
    );
    let down_k = mk_pre(down, dk2, dbook, mix_flags, mix_k, 0, [0, 0]);

    let mut gate_pre_reads = vec![
        Read::Draft(1),
        Read::Node(gate_reads[1]),
        Read::Draft(0),
        Read::Node(gate_reads[4]),
        Read::Draft(2),
        Read::Node(down_reads[3]),
    ];
    if one_slot {
        gate_pre_reads.extend([Read::Node(gate_reads[3]), Read::Node(up_reads[3])]);
    }
    let mut down_pre_reads = vec![
        Read::Draft(3),
        Read::Node(down_reads[1]),
        Read::Draft(0),
        Read::Node(down_reads[4]),
    ];
    if down.post == 1 {
        down_pre_reads.push(Read::Node(down_reads[5]));
    }
    if let Some(mx) = mix {
        down_pre_reads.push(Read::Node(mx.w_t));
    }
    let up_pre_reads = [
        Read::Draft(1),
        Read::Node(up_reads[1]),
        Read::Draft(0),
        Read::Node(up_reads[4]),
    ];
    let mx8_tile = mx8 && sm120(&tree.chip);
    let down_len = pre_len(down.rows, down.count, down.k, bm, mx8_tile);
    let mut drafts = vec![
        group_draft(tree, &down, down_reads[2], bm),
        prep_draft(
            prep2,
            gate_reads[0],
            [up_reads[3], gate_reads[3]],
            bm,
            mx8_tile,
        ),
        Draft::new(up_k, up_pre_reads, up.rows * up.n),
        Draft::new(gate_k, gate_pre_reads, down_len),
        Draft::new(down_k, down_pre_reads, out_len),
    ];
    if cast_bf16 {
        drafts.push(Draft::new(
            cast_kernel(tree, out_len, down.rows),
            [Read::Draft(4)],
            out_len,
        ));
    }
    Some(drafts)
}

/// Matches MXFP8 large-tile picked trellis prefill and fused MoE + Mix.
fn propose_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(mx) = match_mix(tree, at)
        && let Some(fused) = try_fuse_moe_prefill(tree, mx.down_at, Some(&mx))
    {
        return Some(fused);
    }
    if let Some(fused) = try_fuse_moe_prefill(tree, at, None) {
        return Some(fused);
    }
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (bits, book) = parse_trellis(&site)?;
    let pre_min = prefill_min_rows(tree, site.rows, site.count);
    if site.rows <= site.repeat || site.rows < pre_min {
        return None;
    }
    let skip = site.has_extra().then(|| reads.get(5).copied()).flatten();
    if coded_compute(tree, at, skip)? != Compute::Bf16 {
        return None;
    }
    let mx8 = !is_k2_form(bits, book);
    let bm = prefill_bm(tree, site.rows, site.count, mx8);
    let tune = PickedTune::at(&tree.knobs, crate::plan_target(tree, site.rows));
    let prep = PickedPrep {
        rows: site.rows,
        k: site.k,
        count: site.count,
        repeat: site.repeat,
        first: site.first,
        su_firsts: [site.su_first, 0],
        bm,
        turned: site.turned,
        dual: false,
        mx8,
        x_bf16: site.x_bf16,
        min_blocks: tune.prep_min_blocks().map(|v| v as u32),
    };
    let pre = PickedPrefill {
        site,
        bits,
        book,
        bm,
        mx8,
        min_blocks: tune.pre_min_blocks().map(|v| v as u32),
        post_flags: 0,
        mix_k: 0,
        aux_first: 0,
        su_firsts: [0, 0],
    };
    let [prep_reads, pre_reads] = site.prep_pf_reads(&reads);
    let mx8_tile = mx8 && sm120(&tree.chip);
    Some(vec![
        group_draft(tree, &site, reads[2], bm),
        Draft::new(
            prep,
            prep_reads,
            pre_len(site.rows, site.count, site.k, bm, mx8_tile),
        ),
        Draft::new(pre, pre_reads, site.rows * site.n),
    ])
}

/// Matches picked trellis MoE matmuls (decode and non-MXFP8 fallback).
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (bits, book) = parse_trellis(&site)?;
    if is_k2_form(bits, book) {
        let skip = site.has_extra().then(|| reads.get(5).copied()).flatten();
        if coded_compute(tree, at, skip)? == Compute::Exact {
            return None;
        }
    }
    let target = crate::plan_target(tree, site.rows);
    let min_rows = PickedTune::at(&tree.knobs, target).group_min_rows();
    let grouped = site.rows > site.repeat && site.rows >= min_rows;
    let bm = grouped.then(|| group_bm(tree, site.rows, site.count));
    let dk = DecodeKnobs::read(&tree.knobs, target);
    if let Some(bm) = bm {
        let kernel = PickedTrellis {
            site,
            bits,
            book,
            bm: Some(bm),
            dk,
        };
        let mut pf_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        pf_reads[2] = Read::Draft(0);
        return Some(vec![
            group_draft(tree, &site, reads[2], bm),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    let unsplit = PickedTrellis {
        site,
        bits,
        book,
        bm: None,
        dk,
    };
    let base = Draft::new(unsplit, reads.clone(), site.rows * site.n);
    if let Some(split_drafts) = propose_split(tree, site, bits, book, dk, &reads, base) {
        return Some(split_drafts);
    }
    Some(vec![Draft::new(unsplit, reads, site.rows * site.n)])
}

cuda_rule!("picked_trellis_prefill", propose_prefill);
cuda_rule!("picked_trellis", propose);
