//! Intel Xe2 XMX BF16 DPAS matmul lowering rule.

use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("mm.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const BK: usize = 32;

tessera_lower::knob_table! {
    kernel "intel_mm";
    min_m = 9, knob 1..=64;
    min_n = 64, knob 1..=256;
    min_k = 64, knob 16..=256;
    band = 8, knob 1..=64;
    block_m, knob 16..=128, unset;
    block_n, knob 64..=128, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MmForm {
    Bf16,
    F16,
    Fp8,
    Int4,
    Q4_0,
    Q8_0,
    Mxfp8,
}

impl MmForm {
    fn meta(self) -> (&'static str, &'static str, &'static str) {
        match self {
            MmForm::Bf16 => ("bf16", "FORM_BF16", "intel_mm_bf16"),
            MmForm::F16 => ("f16", "FORM_F16", "intel_mm_f16"),
            MmForm::Fp8 => ("fp8", "FORM_FP8", "intel_mm_fp8"),
            MmForm::Int4 => ("int4", "FORM_INT4", "intel_mm_int4_g32"),
            MmForm::Q4_0 => ("q4_0", "FORM_Q4_0", "intel_mm_q4_0"),
            MmForm::Q8_0 => ("q8_0", "FORM_Q8_0", "intel_mm_q8_0"),
            MmForm::Mxfp8 => ("mxfp8", "FORM_MXFP8", "intel_mm_mxfp8"),
        }
    }

    fn tag(self) -> &'static str {
        self.meta().0
    }

    fn define(self) -> &'static str {
        self.meta().1
    }

    fn name(self) -> &'static str {
        self.meta().2
    }

    fn scaled(self) -> bool {
        matches!(self, MmForm::Q4_0 | MmForm::Q8_0 | MmForm::Mxfp8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    R16,
    R32,
    R64,
    R64x128,
    R128x128,
}

impl Tile {
    fn dims(self) -> (usize, usize) {
        match self {
            Tile::R16 => (16, 64),
            Tile::R32 => (32, 64),
            Tile::R64 => (64, 64),
            Tile::R64x128 => (64, 128),
            Tile::R128x128 => (128, 128),
        }
    }

    fn threads(self) -> usize {
        match self {
            Tile::R128x128 => 512,
            Tile::R64x128 => 256,
            _ => 128,
        }
    }

    fn define(self) -> &'static str {
        match self {
            Tile::R16 => "TILE_R16",
            Tile::R32 => "TILE_R32",
            Tile::R64 => "TILE_R64",
            Tile::R64x128 => "TILE_R64X128",
            Tile::R128x128 => "TILE_R128X128",
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Tile::R16 => "r16",
            Tile::R32 => "r32",
            Tile::R64 => "r64",
            Tile::R64x128 => "r64x128",
            Tile::R128x128 => "r128x128",
        }
    }

    fn bk(self, form: MmForm) -> usize {
        if self == Tile::R128x128 && !form.scaled() {
            64
        } else {
            BK
        }
    }

    fn smem(self, form: MmForm) -> usize {
        let (bm, bn) = self.dims();
        let ksteps = self.bk(form) / 16;
        ksteps * bm * 16 * 2 + ksteps * 8 * bn * 4 + bn * 4
    }
}

fn pick_tile(m: usize, n: usize, bm_opt: Option<usize>, bn_opt: Option<usize>) -> Tile {
    if let (Some(bm), Some(bn)) = (bm_opt, bn_opt) {
        return match (bm, bn) {
            (16, _) => Tile::R16,
            (32, _) => Tile::R32,
            (128, _) => Tile::R128x128,
            (_, 128) => Tile::R64x128,
            _ => Tile::R64,
        };
    }
    if m <= 16 {
        Tile::R16
    } else if m <= 32 {
        Tile::R32
    } else if m >= 128 && n >= 128 && m.div_ceil(128) * n.div_ceil(128) >= 32 {
        Tile::R128x128
    } else if n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
        Tile::R64x128
    } else {
        Tile::R64
    }
}

fn entry_name(form: MmForm, tile: Tile) -> &'static str {
    let key = format!("intel_mm_{}_{}", form.tag(), tile.tag());
    Box::leak(key.into_boxed_str())
}

type SourceCache =
    std::sync::Mutex<std::collections::HashMap<(u8, u8), (&'static str, &'static str)>>;

fn mm_source(form: MmForm, tile: Tile) -> Source {
    // Cache one specialized source per (form, tile) pair.
    static CACHE: std::sync::OnceLock<SourceCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (form as u8, tile as u8);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let entry = entry_name(form, tile);
        let prefix = format!(
            "#define {} 1\n#define {} 1\n#define INTEL_MM_ENTRY {entry}\n",
            form.define(),
            tile.define(),
        );
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 BF16 DPAS tiled matmul with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = mm_accepts,
    emits = f32_only,
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = mm_source(self.kind, self.tile),
    launches = mm_launches,
    shape = mm_shape(self),
    load = mm_load,
)]
struct IntelMm {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    band: usize,
    tile: Tile,
    kind: MmForm,
    form: &'static dyn Stored,
}

fn mm_needs(k: &IntelMm) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.tile.smem(k.kind),
        group_threads: k.tile.threads(),
        compiler: true,
        lacks: INTEL_LACKS,
        bf16_tile: true,
        ..Needs::default()
    }
}

fn mm_shape(k: &IntelMm) -> Shape {
    let (bm, bn) = k.tile.dims();
    let tiles = k.m.div_ceil(bm) * k.n.div_ceil(bn);
    Shape::grid((tiles, 1), k.tile.threads())
}

fn mm_accepts(k: &IntelMm, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn mm_load(k: &IntelMm, _: usize) -> Option<Load> {
    let (bm, bn) = k.tile.dims();
    let tiles = k.m.div_ceil(bm) * k.n.div_ceil(bn);
    let threads = k.tile.threads();
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.m * k.k) as f64];
    push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    let mut load = Load {
        threads: tiles * threads,
        group: threads,
        trips: k.k.div_ceil(k.tile.bk(k.kind)) as f64,
        reads,
        written: (4 * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.tile.smem(k.kind) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &IntelMm, step: &Step) -> Vec<Launch> {
    let other = if has_other(k.mode) {
        step.read(2)
    } else {
        step.read(0)
    };
    let bias = if has_bias2(k.mode) {
        step.read(3)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        other,
        bias,
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
        Arg::count(k.band),
    ];
    vec![Launch {
        args,
        shape: mm_shape(k),
    }]
}

struct IntelSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    band: usize,
    tile: Tile,
    kind: MmForm,
    form: &'static dyn Stored,
}

impl MmDims for IntelSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<IntelSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = match check_mm_base(tree, mat, false)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    if m < tune.min_m() {
        return Some(Err(format!("m={m} is below min_m={}", tune.min_m())));
    }
    if n < tune.min_n() {
        return Some(Err(format!("n={n} is below min_n={}", tune.min_n())));
    }
    if k < tune.min_k() {
        return Some(Err(format!("k={k} is below min_k={}", tune.min_k())));
    }
    let kind = match form.name() {
        "bf16" => MmForm::Bf16,
        "f16" => MmForm::F16,
        "fp8" => MmForm::Fp8,
        "int4_g32" if k.is_multiple_of(32) => MmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => MmForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "q8_0" if k.is_multiple_of(32) => MmForm::Q8_0,
        "q8_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q8_0"))),
        "mxfp8" if k.is_multiple_of(32) => MmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, f16, fp8, int4_g32, q4_0, q8_0, mxfp8)"
            )));
        }
    };
    let tile = pick_tile(m, n, tune.block_m(), tune.block_n());
    Some(Ok(IntelSite {
        x,
        w,
        m,
        n,
        k,
        band: tune.band(),
        tile,
        kind,
        form,
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<IntelSite> {
    check_mm(tree, mat)?.ok()
}

fn propose_intel_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_epi_site(tree, at, mm_site)?;
    let kernel = IntelMm {
        m: site.m,
        n: site.n,
        k: site.k,
        mode: epi.mode,
        band: site.band,
        tile: site.tile,
        kind: site.kind,
        form: site.form,
    };
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    if let Some(other) = epi.other {
        reads.push(Read::Node(other));
    }
    if let Some(bias2) = epi.bias2 {
        reads.push(Read::Node(bias2));
    }
    Some(vec![Draft::new(kernel, reads, site.m * site.n)])
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mm", propose_intel_mm, why = why_mm);
