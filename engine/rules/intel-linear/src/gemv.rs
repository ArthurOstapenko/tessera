//! Intel Xe2 SIMD16 decode GEMV lowering rule.

use tessera_device::epilogue::rocm_o_bf16;
use tessera_device::f32_only;
use tessera_graph::{Op, Order};
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts};
use tessera_linear::{MmDims, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("gemv.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const SG_LANES: usize = 16;
const SG_COUNT: usize = 8;
const SG_MAX: usize = 16;
const COLS_MAX: usize = 8;
const R2_COLS_SCALED: usize = 4;

tessera_registry::knob_table! {
    kernel "intel_gemv";
    max_m = 8, knob 1..=16;
    narrow_max_n = 512, knob 0..=2048;
    r2_min_n = 2048, knob 512..=32768;
    split_k = 4, knob 1..=4;
    reg_dot = 1, knob 0..=1;
    resident_sgs = 2048, knob 256..=8192;
    coop_sg = 0, knob 0..=16;
    r2_cols = 0, knob 0..=8;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GemvForm {
    Bf16,
    F16,
    Fp8,
    F32,
    Int4,
    Q4_0,
    Q8_0,
    Mxfp8,
}

impl GemvForm {
    pub(crate) fn info(self) -> (&'static str, &'static str, &'static str, usize) {
        match self {
            GemvForm::Bf16 => ("bf16", "FORM_BF16", "intel_gemv_bf16", 0),
            GemvForm::F16 => ("f16", "FORM_F16", "intel_gemv_f16", 0),
            GemvForm::Fp8 => ("fp8", "FORM_FP8", "intel_gemv_fp8", 0),
            GemvForm::F32 => ("f32", "FORM_F32", "intel_gemv_f32", 0),
            GemvForm::Int4 => ("int4", "FORM_INT4", "intel_gemv_int4_g32", 72),
            GemvForm::Q4_0 => ("q4_0", "FORM_Q4_0", "intel_gemv_q4_0", 72),
            GemvForm::Q8_0 => ("q8_0", "FORM_Q8_0", "intel_gemv_q8_0", 136),
            GemvForm::Mxfp8 => ("mxfp8", "FORM_MXFP8", "intel_gemv_mxfp8", 132),
        }
    }

    fn scaled(self) -> bool {
        self.info().3 > 0
    }

    #[cfg(any(test, feature = "testutil"))]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [
            Self::Bf16,
            Self::F16,
            Self::Fp8,
            Self::F32,
            Self::Int4,
            Self::Q4_0,
            Self::Q8_0,
            Self::Mxfp8,
        ]
        .into_iter()
        .find(|form| form.info().0 == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sched {
    WideR1,
    WideR2,
    Coop,
    WideM,
    SplitK,
}

impl Sched {
    fn info(self) -> (&'static str, &'static str) {
        match self {
            Sched::WideR1 => ("r1", "SCHED_WIDE_R1"),
            Sched::WideR2 => ("r2", "SCHED_WIDE_R2"),
            Sched::Coop => ("coop", "SCHED_COOP"),
            Sched::WideM => ("m", "SCHED_WIDE_M"),
            Sched::SplitK => ("sk", "SCHED_SPLIT_K"),
        }
    }

    /// Sub-groups per work-group, wave-budget sized or `coop_sg`-pinned.
    fn sg(self, kind: GemvForm, n: usize, tune: &Tune) -> usize {
        match self {
            Sched::Coop => match tune.coop_sg() {
                0 => (tune.resident_sgs() / n.max(1)).clamp(2, SG_COUNT),
                v => v.clamp(2, SG_MAX),
            },
            Sched::WideR2 | Sched::SplitK if kind.scaled() => SG_MAX,
            _ => SG_COUNT,
        }
    }

    /// Columns per sub-group, wave-budget sized or `r2_cols`-pinned.
    fn cols(self, kind: GemvForm, n: usize, tune: &Tune) -> usize {
        match self {
            Sched::WideR2 | Sched::SplitK => {
                if kind.scaled() {
                    R2_COLS_SCALED
                } else if kind == GemvForm::Fp8 {
                    4
                } else if self == Sched::SplitK {
                    2
                } else {
                    match tune.r2_cols() {
                        0 => n.div_ceil(tune.resident_sgs()).clamp(1, COLS_MAX),
                        v => v.clamp(1, COLS_MAX),
                    }
                }
            }
            _ => 1,
        }
    }

    fn groups(self, n: usize, sg: usize, cols: usize, split: usize) -> usize {
        match self {
            Sched::Coop => n,
            Sched::WideR2 => n.div_ceil(sg * cols),
            Sched::SplitK => n.div_ceil((sg / split.max(1)).max(1) * cols),
            Sched::WideR1 | Sched::WideM => n.div_ceil(sg),
        }
    }

    fn threads(self, sg: usize) -> usize {
        sg * SG_LANES
    }

    fn smem(self, kind: GemvForm, reg: bool, sg: usize, cols: usize) -> usize {
        let sbuf = if kind.scaled() && !reg {
            sg * kind.info().3 * 4
        } else {
            0
        };
        match self {
            Sched::Coop => sbuf + sg * 4,
            Sched::SplitK => sbuf + sg * cols * 4,
            _ => sbuf,
        }
    }
}

type GemvCache = std::sync::Mutex<
    std::collections::HashMap<
        (u8, u8, usize, bool, usize, usize, usize),
        (&'static str, &'static str),
    >,
>;

fn gemv_source(
    form: GemvForm,
    sched: Sched,
    split: usize,
    reg: bool,
    maxm: usize,
    sg: usize,
    cols: usize,
) -> Source {
    // Cache one specialized source per (form, sched, knobs) tuple.
    static CACHE: std::sync::OnceLock<GemvCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (form as u8, sched as u8, split, reg, maxm, sg, cols);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let (ftag, fdef, _, _) = form.info();
        let (stag, sdef) = sched.info();
        let tag = match sched {
            Sched::SplitK => format!("sk{split}"),
            Sched::WideR2 => format!("r2_{sg}x{cols}"),
            Sched::Coop => format!("coop_{sg}x1"),
            Sched::WideR1 | Sched::WideM => stag.to_string(),
        };
        let entry: &'static str = Box::leak(format!("intel_gemv_{ftag}_{tag}").into_boxed_str());
        let mut prefix = format!(
            "#define {fdef} 1\n#define {sdef} 1\n#define SG_COUNT {sg}u\n\
             #define INTEL_GEMV_ENTRY {entry}\n#define MAX_M {maxm}\n"
        );
        if sched == Sched::SplitK {
            prefix.push_str(&format!("#define SPLIT_K {split}u\n"));
        }
        if sched == Sched::WideR2 && !form.scaled() && form != GemvForm::Fp8 {
            prefix.push_str(&format!("#define R2_COLS {cols}u\n"));
        }
        if form.scaled() && reg {
            prefix.push_str("#define REG_DOT 1\n");
        }
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 SIMD16 decode GEMV with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.info().2,
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    accepts = gemv_accepts,
    emits = f32_only,
    needs = gemv_needs(self),
    order = Order::PerConfig,
    source = gemv_source(self.kind, self.sched, self.split, self.reg, self.maxm, self.sg, self.cols),
    launches = gemv_launches,
    shape = gemv_shape(self),
    load = gemv_load,
)]
struct IntelGemv {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    sched: Sched,
    kind: GemvForm,
    form: &'static dyn Stored,
    split: usize,
    reg: bool,
    maxm: usize,
    sg: usize,
    cols: usize,
}

fn gemv_needs(k: &IntelGemv) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: k.sched.smem(k.kind, k.reg, k.sg, k.cols),
        group_threads: k.sched.threads(k.sg),
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn gemv_shape(k: &IntelGemv) -> Shape {
    Shape::grid(
        (k.sched.groups(k.n, k.sg, k.cols, k.split), 1),
        k.sched.threads(k.sg),
    )
}

fn gemv_accepts(k: &IntelGemv, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn gemv_load(k: &IntelGemv, _: usize) -> Option<Load> {
    let groups = k.sched.groups(k.n, k.sg, k.cols, k.split);
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.m * k.k) as f64];
    push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    let step_k = if k.kind.scaled() { 512 } else { 128 };
    let trip = Ops {
        float: 8.0,
        int: if k.kind == GemvForm::F32 { 0.0 } else { 1.0 },
        loads: 1.0,
        width: if k.kind == GemvForm::F32 { 32.0 } else { 16.0 },
        fresh: 1.0,
        ..Ops::default()
    };
    let threads = k.sched.threads(k.sg);
    let div = match k.sched {
        Sched::Coop => k.sg,
        Sched::SplitK => k.split.max(1),
        _ => 1,
    };
    let base_trips = (k.k.div_ceil(step_k) as f64 / div as f64).max(1.0);
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: base_trips,
        reads,
        written: (4 * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.sched.smem(k.kind, k.reg, k.sg, k.cols) as f64,
        trip,
    })
}

fn gemv_launches(k: &IntelGemv, step: &Step) -> Vec<Launch> {
    let args = crate::linear_args(step, k.mode, [k.m, k.n, k.k]);
    vec![Launch {
        args,
        shape: gemv_shape(k),
    }]
}

struct GemvSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    sched: Sched,
    kind: GemvForm,
    form: &'static dyn Stored,
    split: usize,
    reg: bool,
    maxm: usize,
    sg: usize,
    cols: usize,
}

impl MmDims for GemvSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

fn check_gemv(tree: &Tree, mat: T) -> Option<Result<GemvSite, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let elems = tree.elements(x);
    if !elems.is_multiple_of(k) {
        return None;
    }
    let m = elems / k;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let (split, reg, maxm) = (tune.split_k(), tune.reg_dot() == 1, tune.max_m());
    if m == 0 || m > maxm {
        return None;
    }
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" || !tree.leaf(w) {
        return Some(Err("intel_gemv requires f32 io and leaf weight".into()));
    }
    let form = tree.node(w).form;
    let kind = match form.name() {
        "bf16" => GemvForm::Bf16,
        "f16" => GemvForm::F16,
        "fp8" => GemvForm::Fp8,
        "f32" => GemvForm::F32,
        "int4_g32" if k.is_multiple_of(32) => GemvForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => GemvForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "q8_0" if k.is_multiple_of(32) => GemvForm::Q8_0,
        "q8_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q8_0"))),
        "mxfp8" if k.is_multiple_of(32) => GemvForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} unsupported by intel_gemv"
            )));
        }
    };
    let strips = split >= 2 && Sched::SplitK.sg(kind, n, &tune).is_multiple_of(split);
    let wide = n >= tune.r2_min_n() || (kind.scaled() && n >= 2048);
    let sched = if m > 1 {
        Sched::WideM
    } else if n <= tune.narrow_max_n() && k >= 256 {
        Sched::Coop
    } else if wide && strips {
        Sched::SplitK
    } else if wide {
        Sched::WideR2
    } else {
        Sched::WideR1
    };
    let (sg, cols) = (sched.sg(kind, n, &tune), sched.cols(kind, n, &tune));
    Some(Ok(GemvSite {
        x,
        w,
        m,
        n,
        k,
        sched,
        kind,
        form,
        split,
        reg,
        maxm,
        sg,
        cols,
    }))
}

fn gemv_site(tree: &Tree, mat: T) -> Option<GemvSite> {
    check_gemv(tree, mat)?.ok()
}

fn propose_intel_gemv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_epi_site(tree, at, gemv_site)?;
    let kernel = IntelGemv {
        m: site.m,
        n: site.n,
        k: site.k,
        mode: epi.mode,
        sched: site.sched,
        kind: site.kind,
        form: site.form,
        split: site.split,
        reg: site.reg,
        maxm: site.maxm,
        sg: site.sg,
        cols: site.cols,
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

fn why_gemv(tree: &Tree, at: T) -> Option<String> {
    check_gemv(tree, at)?.err()
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_gemv",
    propose_intel_gemv,
    why = why_gemv
);
