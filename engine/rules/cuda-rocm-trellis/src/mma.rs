//! Trellis MMA kernels: small-batch and prefill from pre-rotated blocks.

use super::{
    DTR_SMEM, DTR_WIDE_SMEM, dtr_needs, elem, is_k2_form, is_mul1_f16, prefill_defs,
    prefill_source_with, trellis_source_with,
};
use crate::io_defs;
use tessera_graph::Order;
use tessera_linear::io::{
    BLOCK, RocmSource, THREADS, epi_accepts, epi_args, push_epi_reads, rocm_needs,
    weight_x_accepts, x_accepts,
};
use tessera_linear::launch_args;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

const ROCM_SMEM_T1: usize = 24 * 1024;
const ROCM_SMEM_T2: usize = 32 * 1024;
const ROCM_SMEM_PRE: usize = 21_504;
/// x rows the ROCm `_v1`, `_v3`, `_n1`, `_n2` entries stage.
const ROCM_NARROW_ROWS: [usize; 4] = [1, 3, 4, 8];

/// Plain and split entry names per x-row staging.
macro_rules! entry_set {
    ($base:literal, $($rows:literal),*) => {
        [$(concat!($base, $rows), concat!($base, $rows, "s")),*]
    };
}

fn dtr_entry(t: &TrellisMma) -> &'static str {
    let ti = usize::from(t.tile > 8) + usize::from(t.tile > 16);
    if is_mul1_f16(t.book) {
        return ["dtr_m1f1", "dtr_m1f2", "dtr_m1f4"][ti];
    }
    if t.bits == 9 {
        return ["dtr_k4p5_gen1", "dtr_k4p5_gen2", "dtr_k4p5_gen4"][ti];
    }
    if is_k2_form(t.bits, t.book) {
        return ["dtr_k2_gen1", "dtr_k2_gen2", "dtr_k2_gen4"][ti];
    }
    let s = usize::from(t.ks > 1);
    match (t.bits, t.book, t.turned) {
        (8, 0, true) => entry_set!("dtr_k4_", "t1", "t2", "t4")[2 * ti + s],
        (8, 0, false) if t.tile == 8 => ["dtr_k4_p1", "dtr_k4_p1s"][s],
        (8, 1, true) => entry_set!("dtr_k4_mul1_", "t1", "t2", "t4")[2 * ti + s],
        (8, 4, true) => entry_set!("dtr_k4_pmul1x_", "t1", "t2", "t4")[2 * ti + s],
        _ => ["dtr_gen1", "dtr_gen2", "dtr_gen4"][ti],
    }
}

fn rocm_small_entry(t: &TrellisMma) -> &'static str {
    let generic = ["rocm_dtr_gen2", "rocm_dtr_gen1"][usize::from(t.tile == 16)];
    let set = match (t.bits, t.book, t.turned) {
        (4, 0, true) => entry_set!("rocm_dtr_k4_", "t1", "v1", "v3", "n1", "n2"),
        (4, 0, false) => entry_set!("rocm_dtr_k4_", "p1", "p1", "p1", "p1", "p1"),
        (3, 2, true) => entry_set!("rocm_dtr_k3_pmcgx_", "t1", "v1", "v3", "n1", "n2"),
        (2, 2, true) => entry_set!("rocm_dtr_k2_pmcgx_", "t1", "v1", "v3", "n1", "n2"),
        (4, 1, true) => entry_set!("rocm_dtr_k4_mul1_", "t1", "v1", "v3", "n1", "n2"),
        (3, 1, true) => entry_set!("rocm_dtr_k3_mul1_", "t1", "v1", "v3", "n1", "n2"),
        (2, 1, true) => entry_set!("rocm_dtr_k2_mul1_", "t1", "v1", "v3", "n1", "n2"),
        _ => return generic,
    };
    let rows = ROCM_NARROW_ROWS.iter().position(|&m| t.m <= m);
    let rows = rows.map_or(0, |a| 2 * a + 2);
    let s = usize::from(t.ks > 1);
    match (t.tile, t.bits, t.book, t.turned) {
        (16, ..) => set[s + rows],
        (32, 4, 0, true) => ["rocm_dtr_k4_t2", "rocm_dtr_k4_t2s"][s],
        (32, 4, 1, true) => ["rocm_dtr_k4_mul1_t2", "rocm_dtr_k4_mul1_t2s"][s],
        _ => generic,
    }
}

fn rocm_small_needs(tile: usize) -> Needs {
    let smem = [ROCM_SMEM_T2, ROCM_SMEM_T1][usize::from(tile == 16)];
    rocm_needs(smem, THREADS, true)
}

/// 32-bit registers in one SM, sm_50 through sm_12x.
const SM_REGISTERS: usize = 64 * 1024;

/// The fewest resident threads of any SM from sm_80 on.
const SM_THREADS: usize = 1536;

/// The fewest shared bytes of any SM from sm_80 on.
const SM_SHARED: usize = 100 * 1024;

/// Registers per thread `dtr_gen1` holds without spills.
const GEN1_REGISTERS: usize = 80;

/// Groups of `dtr_gen1` one SM keeps resident.
fn gen1_groups() -> usize {
    let by_registers = SM_REGISTERS / (THREADS * GEN1_REGISTERS);
    by_registers
        .min(SM_THREADS / THREADS)
        .min(SM_SHARED / DTR_SMEM)
}

fn is_k2_spec(bits: u32, book: u32) -> bool {
    is_k2_form(bits, book) && !is_mul1_f16(book) && matches!(bits, 3 | 4)
}

fn dtr_source(t: &TrellisMma) -> Source {
    let entry = dtr_entry(t);
    let spec_k2 = is_k2_spec(t.bits, t.book);
    let def = if entry.starts_with("dtr_k4_")
        || entry.starts_with("dtr_m1f")
        || (spec_k2 && entry.starts_with("dtr_k2_gen"))
    {
        ["DTR_T1_BLK", "DTR_T2_BLK", "DTR_T4_BLK"]
            [usize::from(t.tile > 8) + usize::from(t.tile > 16)]
    } else {
        "DTR_GEN_BLK"
    };
    let fit = (entry == "dtr_gen1").then(gen1_groups);
    let mut defs = Vec::new();
    if let Some(v) = t.min_blocks.map(|v| v as usize).or(fit) {
        defs.push((def, v));
    }
    defs.push(("MMA_ONLY_KIND", 1));
    if is_mul1_f16(t.book) {
        defs.push(("MMA_ONLY_M1F", t.bits as usize));
    } else if entry.starts_with("dtr_k4_pmul1x_") {
        defs.push(("MMA_ONLY_DTR_PMUL1X", 1));
    } else if is_k2_form(t.bits, t.book) {
        defs.push(("MMA_ONLY_K2_GEN", 1));
        if t.bits == 9 {
            defs.push(("TRELLIS_K4P5", 1));
        } else if spec_k2 {
            defs.push(("MMA_K2_BOOK", t.book as usize));
            defs.push(("MMA_K2_BITS", t.bits as usize));
            defs.push(("MMA_K2_TURNED", usize::from(t.turned)));
            defs.push(("MMA_K2_SPLIT", usize::from(t.ks > 1)));
        }
    }
    if t.epi != 0 {
        defs.push(("DTR_EPI", t.epi as usize));
    }
    trellis_source_with(entry, io_defs(defs, t.x_bf16, t.y_bf16, false))
}

fn trellis_name(form: &dyn Stored, rocm: bool, turned: bool, pre: Option<bool>) -> &'static str {
    let base = match (rocm, turned, pre) {
        (true, true, None) => "rocm_trellis_turned",
        (true, false, None) => "rocm_trellis_mma",
        (false, true, None) => "trellis_turned",
        (false, false, None) => "trellis_mma",
        (true, true, Some(_)) => "rocm_trellis_pf",
        (true, false, Some(_)) => "rocm_trellis_plain_pf",
        (false, true, Some(true)) => "trellis_turned_pf",
        (false, false, Some(true)) => "trellis_mma_pf",
        (false, true, Some(false)) => "trellis_turned_f16",
        (false, false, Some(false)) => "trellis_mma_f16",
    };
    form.suffixed(base)
}

macro_rules! dtr_mma_kernel {
    (
        $(#[$meta:meta])*
        struct $name:ident {
            name: $kname:expr,
            accepts: $accepts:ident,
            emits: $emits:ident,
            rocm_needs: $rneeds:expr,
            cuda_smem: $csmem:expr,
            rocm_entry: $rentry:path,
            cuda_source: $csource:ident,
            launches: $launches:ident,
            load: $load:ident,
            extra: { $($field:ident : $fty:ty,)* }
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Kernel)]
        #[launch(
            name = ($kname)(self),
            sizes = [self.m, self.n, self.k],
            work = self.m * self.n * self.k,
            accepts = $accepts,
            emits = $emits,
            needs = if self.rocm.is_some() { ($rneeds)(self) } else { dtr_needs(($csmem)(self)) },
            order = Order::PerConfig,
            source = if let Some(src) = self.rocm.0 {
                tessera_lower::Source::rocm(src, $rentry(self))
            } else {
                $csource(self)
            },
            launches = $launches,
            load = $load,
            load_key = tessera_lower::load_key((
                (self.m, self.n, self.k, self.ks, self.tile, self.min_blocks),
                (self.bits, self.book, self.turned, self.y_bf16, self.rocm.is_some()),
                ($(self.$field,)*),
                self.form.name(),
            )),
            unproven,
        )]
        pub struct $name {
            pub m: usize,
            pub n: usize,
            pub k: usize,
            pub ks: usize,
            pub tile: usize,
            pub min_blocks: Option<u32>,
            pub bits: u32,
            pub book: u32,
            pub turned: bool,
            pub y_bf16: bool,
            pub rocm: RocmSource,
            $(pub $field: $fty,)*
            pub form: &'static dyn Stored,
        }

        fn $emits(k: &$name, form: &dyn Stored) -> bool {
            x_accepts(k.y_bf16, form)
        }
    };
}

dtr_mma_kernel! {
    /// Dense trellis matmul with warp-per-tile MMA and split-K.
    struct TrellisMma {
        name: |t: &TrellisMma| trellis_name(t.form, t.rocm.is_some(), t.turned, None),
        accepts: mma_accepts,
        emits: mma_emits,
        rocm_needs: |t: &TrellisMma| rocm_small_needs(t.tile),
        cuda_smem: |t: &TrellisMma| {
            let base = if is_mul1_f16(t.book) {
                DTR_WIDE_SMEM
            } else if t.bits == 9 {
                DTR_SMEM + 1024
            } else if is_k2_spec(t.bits, t.book) && t.tile < 32 {
                (2048 + 2 * 256 * t.bits as usize) * 4
            } else {
                DTR_SMEM
            };
            base + usize::from(t.ks > 1) * 4
        },
        rocm_entry: rocm_small_entry,
        cuda_source: dtr_source,
        launches: mma_launches,
        load: mma_load,
        extra: {
            x_bf16: bool,
            epi: u32,
        }
    }
}

fn mma_accepts(k: &TrellisMma, input: usize, form: &dyn Stored) -> bool {
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn trellis_mma_load(
    form: &dyn Stored,
    dims: [usize; 4],
    tile: usize,
    x_elem: usize,
    y_elem: usize,
    scales: &[usize],
) -> Option<Load> {
    let [m, n, k, ks] = dims;
    let groups = (n / BLOCK) * ks * m.div_ceil(tile);
    let mut reads = vec![form.bytes(n * k) as f64, (x_elem * m * k) as f64];
    reads.extend(scales.iter().map(|&len| (4 * len) as f64));
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k / BLOCK / ks) as f64,
        reads,
        written: (y_elem * ks * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn mma_load(t: &TrellisMma, _: usize) -> Option<Load> {
    let scales: &[usize] = match t.turned {
        true => &[t.k, t.n],
        false => &[],
    };
    trellis_mma_load(
        t.form,
        [t.m, t.n, t.k, t.ks],
        t.tile,
        elem(t.x_bf16),
        elem(t.y_bf16),
        scales,
    )
}

fn mma_launches(t: &TrellisMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (t.n / BLOCK) * t.ks,
        down: t.m.div_ceil(t.tile),
        threads: THREADS,
    };
    let sizes = [t.m, t.n, t.k, t.ks];
    let arg_bits = if t.rocm.is_some() || is_k2_form(t.bits, t.book) {
        t.bits
    } else {
        t.bits / 2
    };
    let mut args = launch_args(step, sizes, arg_bits, t.book, t.turned);
    if t.turned && t.ks > 1 {
        args[3] = step.read(3);
    }
    let (part, cnt) = if t.ks > 1 {
        (step.out_at(1), step.out_at(2))
    } else {
        (step.out(), step.out())
    };
    args.push(part);
    args.push(cnt);
    vec![Launch { args, shape }]
}

/// K2-form entry names in `prefill.cu` for `$nt` tile rows.
macro_rules! pre_k2_entry {
    (@pair $name:literal, $nt:literal, $split:expr) => {
        [concat!($name, $nt), concat!($name, $nt, "s")][usize::from($split)]
    };
    ($nt:literal, $t:expr) => {
        match ($t.book, $t.bits) {
            (5, _) => pre_k2_entry!(@pair "dtr_pre_m1f_", $nt, $t.ks > 1),
            (3, 3) => pre_k2_entry!(@pair "dtr_pre_pmul_k3_", $nt, $t.ks > 1),
            (3, 4) => pre_k2_entry!(@pair "dtr_pre_pmul_k4_", $nt, $t.ks > 1),
            (3, 5) => pre_k2_entry!(@pair "dtr_pre_pmul_k5_", $nt, $t.ks > 1),
            (3, 6) => pre_k2_entry!(@pair "dtr_pre_pmul_k6_", $nt, $t.ks > 1),
            (3, 9) => pre_k2_entry!(@pair "dtr_pre_pmul_k9_", $nt, $t.ks > 1),
            (3, _) => pre_k2_entry!(@pair "dtr_pre_pmul_k8_", $nt, $t.ks > 1),
            (4, 3) => pre_k2_entry!(@pair "dtr_pre_pmul1x_k3_", $nt, $t.ks > 1),
            (4, _) => pre_k2_entry!(@pair "dtr_pre_pmul1x_k5_", $nt, $t.ks > 1),
            (_, 3) => pre_k2_entry!(@pair "dtr_pre_pmcgx_k3_", $nt, $t.ks > 1),
            (_, _) => pre_k2_entry!(@pair "dtr_pre_pmcgx_k5_", $nt, $t.ks > 1),
        }
    };
}

fn dtr_pre_entry(t: &TrellisPreMma) -> &'static str {
    if is_k2_form(t.bits, t.book) {
        return match t.tile {
            128 => pre_k2_entry!(16, t),
            64 => pre_k2_entry!(8, t),
            _ => pre_k2_entry!(4, t),
        };
    }
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1, t.rot_out) {
        (128, 8, 0, true, false, true) => "dtr_pre_k4_t16r",
        (128, 8, 0, true, true, _) => "dtr_pre_k4_t16s",
        (128, 8, 0, true, false, false) => "dtr_pre_k4_t16",
        (64, 8, 0, true, false, true) => "dtr_pre_k4_t8r",
        (64, 8, 0, true, true, _) => "dtr_pre_k4_t8s",
        (64, 8, 0, true, false, false) => "dtr_pre_k4_t8",
        (32, 8, 0, true, false, true) => "dtr_pre_k4_t4r",
        (32, 8, 0, true, true, _) => "dtr_pre_k4_t4s",
        (32, 8, 0, true, false, false) => "dtr_pre_k4_t4",
        (tile, ..) => {
            let (k2, book) = pgen_branch(t);
            let at = PGEN_BOOKS
                .iter()
                .position(|&b| b == book)
                .expect("gen book");
            PGEN[usize::from(t.ks > 1)][pre_nt(tile).ilog2() as usize - 2][k2 as usize / 2 - 2][at]
        }
    }
}

/// Rows of one prefill tile thread group.
fn pre_nt(tile: usize) -> usize {
    match tile {
        128 => 16,
        64 => 8,
        _ => 4,
    }
}

/// The `k2` and `book` gen branch for `t`.
fn pgen_branch(t: &TrellisPreMma) -> (u32, u32) {
    let k2 = if matches!(t.bits, 4 | 6) { t.bits } else { 8 };
    let book = if matches!(t.book, 1 | 2 | 4) {
        t.book
    } else {
        0
    };
    (k2, book)
}

/// Gen entry names in `prefill.cu`, by `nt`, `k2` and `book`.
macro_rules! pgen_names {
    ($sfx:literal; $($nt:literal),*) => { [$(pgen_names!(@k2 $sfx; $nt, 4, 6, 8)),*] };
    (@k2 $sfx:literal; $nt:literal, $($k:literal),*) => { [$(pgen_names!(@book $sfx; $nt, $k, 0, 1, 2, 4)),*] };
    (@book $sfx:literal; $nt:literal, $k:literal, $($b:literal),*) => {
        [$(concat!("dtr_pre_gen", $nt, "_k", $k, "_b", $b, $sfx)),*]
    };
}

const PGEN: [[[[&str; 4]; 3]; 3]; 2] = [pgen_names!(""; 4, 8, 16), pgen_names!("s"; 4, 8, 16)];

/// The books of `PGEN`'s last index.
const PGEN_BOOKS: [u32; 4] = [0, 1, 2, 4];

macro_rules! rocm_pre_set {
    ($p:literal) => { rocm_pre_set!($p; "t4", "t4s", "t4r", "t8", "t8s", "t8r", "t16") };
    ($p:literal; $($s:literal),*) => { [$(concat!($p, $s)),*, "rocm_dtr_pre_gen16", concat!($p, "t16r")] };
}

fn rocm_pre_entry(t: &TrellisPreMma) -> &'static str {
    let ti = usize::from(t.tile == 128) + 2 * usize::from(t.tile == 256);
    let generic = [
        "rocm_dtr_pre_gen4",
        "rocm_dtr_pre_gen8",
        "rocm_dtr_pre_gen16",
    ];
    let set = match (t.bits, t.book, t.turned, t.tile) {
        (4, 0, true, 64 | 128 | 256) => rocm_pre_set!("rocm_dtr_pre_k4_"),
        (4, 1, true, 64 | 128 | 256) => rocm_pre_set!("rocm_dtr_pre_k4_mul1_"),
        (3, 1, true, 64 | 128 | 256) => rocm_pre_set!("rocm_dtr_pre_k3_mul1_"),
        (2, 1, true, 64 | 128 | 256) => rocm_pre_set!("rocm_dtr_pre_k2_mul1_"),
        _ => return generic[ti],
    };
    set[3 * ti + usize::from(t.ks > 1) + 2 * usize::from(t.ks <= 1 && t.rot_out)]
}

fn dtr_pre_source(t: &TrellisPreMma) -> Source {
    let entry = dtr_pre_entry(t);
    let k2 = is_k2_form(t.bits, t.book);
    let only_k4 = !k2 && !entry.contains("_gen");
    let def = match (only_k4, t.tile) {
        (true, 128) => "DTR_T16_BLK",
        (true, 64) => "DTR_T8_BLK",
        (true, _) => "DTR_T4_BLK",
        (false, 128) => "DTR_GEN16_BLK",
        (false, 64) => "DTR_GEN8_BLK",
        (false, _) => "DTR_GEN4_BLK",
    };
    let mut defs = prefill_defs(
        false,
        t.mx8,
        only_k4,
        t.min_blocks.map(|v| (def, v)),
        [false, t.y_bf16, t.o_bf16],
    );
    if !only_k4 {
        let (bits, book) = if k2 { (t.bits, t.book) } else { pgen_branch(t) };
        defs.extend([
            ("PRE_ONLY_DTR_GEN", 1),
            ("PRE_ONLY_NT", pre_nt(t.tile)),
            ("PRE_ONLY_BOOK", book as usize),
            ("PRE_ONLY_K2", bits as usize),
        ]);
        if t.ks > 1 {
            defs.push(("PRE_ONLY_SPLIT", 1));
        }
        if k2 {
            defs.push(("PRE_ONLY_K2_GEN", 1));
        }
        if k2 && t.ks == 1 && matches!(bits, 3 | 4) {
            defs.push(("PRE_ONLY_TURNED", usize::from(t.turned)));
        }
    }
    prefill_source_with(entry, defs)
}

dtr_mma_kernel! {
    /// Prefill dense trellis matmul from pre-rotated input blocks.
    struct TrellisPreMma {
        name: |t: &TrellisPreMma| trellis_name(t.form, t.rocm.is_some(), t.turned, Some(t.mx8)),
        accepts: pre_mma_accepts,
        emits: pre_mma_emits,
        rocm_needs: |_: &TrellisPreMma| rocm_needs(ROCM_SMEM_PRE, THREADS, true),
        cuda_smem: |t: &TrellisPreMma| match (t.tile, t.mx8) {
            (128, _) if t.bits > 8 => 45_056,
            _ if t.bits > 8 => 40_960,
            (32, true) => 25_088,
            (32, false) if is_k2_form(t.bits, t.book) && matches!(t.bits, 3 | 4) => 24_576,
            (32, false) => 32_768,
            (_, true) => 33_792,
            (_, false) if is_k2_form(t.bits, t.book) && matches!(t.bits, 3 | 4) => {
                32_768 + 2 * 256 * t.bits as usize * 4
            }
            (_, false) => 49_152,
        },
        rocm_entry: rocm_pre_entry,
        cuda_source: dtr_pre_source,
        launches: pre_mma_launches,
        load: pre_mma_load,
        extra: {
            mx8: bool,
            mode: u32,
            o_bf16: bool,
            rot_out: bool,
        }
    }
}

fn pre_mma_accepts(k: &TrellisPreMma, input: usize, form: &dyn Stored) -> bool {
    let other_at = 2 + usize::from(k.turned && k.ks == 1);
    if k.ks == 1 && input >= other_at {
        return epi_accepts(k.mode, input, other_at, k.o_bf16, form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn pre_mma_load(t: &TrellisPreMma, _: usize) -> Option<Load> {
    let scales: &[usize] = match (t.turned, t.ks) {
        (true, 1) => &[t.n],
        _ => &[],
    };
    let x_elem = if t.mx8 { 1 } else { 2 };
    let y_elem = if t.rot_out { x_elem } else { elem(t.y_bf16) };
    let mut load = trellis_mma_load(
        t.form,
        [t.m, t.n, t.k, t.ks],
        t.tile,
        x_elem,
        y_elem,
        scales,
    )?;
    if t.ks == 1 {
        push_epi_reads(&mut load.reads, t.mode, t.o_bf16, t.m, t.n);
        if t.rot_out {
            load.reads.push((4 * t.n) as f64);
        }
    }
    Some(load)
}

fn pre_mma_launches(t: &TrellisPreMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (t.n / BLOCK) * t.ks,
        down: t.m.div_ceil(t.tile),
        threads: THREADS,
    };
    let has_svh = t.turned && t.ks == 1;
    let svh = if has_svh { step.read(2) } else { step.read(0) };
    let (other, bias) = epi_args(step, 2 + usize::from(has_svh), t.mode, t.ks == 1, t.rot_out);
    let arg_bits = if t.rocm.is_some() || is_k2_form(t.bits, t.book) {
        t.bits
    } else {
        t.bits / 2
    };
    let args = vec![
        step.read(0),
        step.read(1),
        svh,
        other,
        bias,
        step.out(),
        Arg::count(t.m),
        Arg::count(t.n),
        Arg::count(t.k),
        Arg::value(&arg_bits),
        Arg::value(&t.book),
        Arg::count(usize::from(t.turned)),
        Arg::value(&t.mode),
        Arg::count(t.ks),
    ];
    vec![Launch { args, shape }]
}
