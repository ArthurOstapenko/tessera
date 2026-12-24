//! Intel Xe2 SIMD16 split-K listed attention (width 256).

use std::sync::OnceLock;
use tessera_attention::listed;
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, Backend, Draft, Extent, GUESS, Kernel, Lanes, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Tree,
};

tessera_lower::knob_table! {
    kernel "intel_listed_split";
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
    row_cap = 32, knob 2..=128;
    min_keys = 256, knob 32..=4096;
    warps = 8, knob 4..=8;
    splits = 8, knob 2..=32;
}

/// Head width handled by this rule.
pub(crate) const LISTED_WIDTH: usize = 256;
/// Lanes per Intel Xe2 subgroup.
const LANES: usize = 16;
/// Threads per merge work-group.
pub(crate) const MERGE_THREADS: usize = 256;
/// SLM bytes per merge work-group.
pub(crate) const MERGE_SLM: usize = 4 * 32;
/// Runtime kill switch restoring generic listed_split.
pub(crate) const LISTED_KILL: &str = "TESSERA_DISABLE_INTEL_LISTED_FAST";

const SOURCE: &str = include_str!("listed_split.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const SPLIT_GUESS: f64 = GUESS * 0.25;
const MERGE_GUESS: f64 = GUESS * 0.25;

/// True when the exact `"1"` kill switch is set.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for intel_listed_split"
)]
fn killed() -> bool {
    std::env::var_os(LISTED_KILL).as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// SLM bytes for `warps` SIMD16 subgroups.
pub(crate) const fn split_slm(warps: usize) -> usize {
    4 * warps * (LISTED_WIDTH + 2)
}

#[derive(Clone, Copy, Debug)]
struct SplitSpec {
    len: usize,
    lists: usize,
    seqs: usize,
    queries: usize,
    keys: Extent,
    seen: usize,
    heads: usize,
    kv_heads: usize,
    picks: usize,
    warps: usize,
    splits: usize,
    ragged: bool,
    from_list: bool,
    scale: f32,
    window: (usize, usize),
    kept: &'static dyn Layout,
    paged: bool,
    kept_param: usize,
    page_shift: usize,
    page_mask: usize,
}

#[derive(Clone, Copy, Debug)]
struct MergeSpec {
    len: usize,
    lists: usize,
    heads: usize,
    splits: usize,
    sink_mode: usize,
    out_form: &'static dyn Stored,
}

impl MergeSpec {
    fn out_bf16(&self) -> bool {
        self.out_form.name() == BF16_FORM.name()
    }
}

fn kept_geom(layout: &dyn Layout, context: usize) -> Option<(bool, usize, usize, usize)> {
    match layout.page() {
        Some(page) if page.is_power_of_two() => Some((
            true,
            context.div_ceil(page),
            page.trailing_zeros() as usize,
            page - 1,
        )),
        Some(_) => None,
        None if layout.name() == "dense" => Some((false, context, 0, 0)),
        None => None,
    }
}

fn split_source(s: &SplitSpec) -> Source {
    static CACHE: [OnceLock<(&'static str, &'static str)>; 10] = [const { OnceLock::new() }; 10];
    let slot = (s.warps - 4) * 2 + usize::from(s.paged);
    let (text, entry) = *CACHE[slot].get_or_init(|| {
        let kind = if s.paged { "paged" } else { "dense" };
        let raw_entry = if s.warps == 8 {
            format!("intel_listed_split_{kind}_256")
        } else {
            format!("intel_listed_split_{kind}_256_w{}", s.warps)
        };
        let entry: &'static str = Box::leak(raw_entry.into_boxed_str());
        let prefix = format!(
            "#define ILS_BUILD_SPLIT 1\n#define ILS_WARPS {}u\n\
             #define ILS_PAGED {}u\n#define ILS_ENTRY {entry}\n",
            s.warps,
            usize::from(s.paged)
        );
        let text: &'static str = Box::leak(format!("{prefix}{SOURCE}").into_boxed_str());
        (text, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

fn merge_source(s: &MergeSpec) -> Source {
    static CACHE: [OnceLock<(&'static str, &'static str)>; 2] = [const { OnceLock::new() }; 2];
    let slot = usize::from(s.out_bf16());
    let (text, entry) = *CACHE[slot].get_or_init(|| {
        let entry = if s.out_bf16() {
            "intel_listed_merge_bf16"
        } else {
            "intel_listed_merge_f32"
        };
        let prefix = format!(
            "#define ILS_BUILD_MERGE 1\n#define ILM_OBF {}u\n#define ILM_ENTRY {entry}\n",
            usize::from(s.out_bf16())
        );
        let text: &'static str = Box::leak(format!("{prefix}{SOURCE}").into_boxed_str());
        (text, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

fn split_accepts(k: &IntelListedSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=2 => form.name() == BF16_FORM.name(),
        3 if !k.0.from_list => true,
        4 | 5 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn split_emits(_: &IntelListedSplit, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn split_needs(s: &SplitSpec) -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes: split_slm(s.warps),
        group_threads: s.warps * LANES,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn split_launches(k: &IntelListedSplit, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let mut args = Vec::with_capacity(25);
    for i in 0..6 {
        args.push(step.read(i));
    }
    if s.paged {
        args.push(Arg::KeptHost(step.reads[1]));
        args.push(Arg::KeptHost(step.reads[2]));
        args.push(
            step.kept_for(s.kept, !s.from_list)
                .expect("paged kept layout carries a table"),
        );
    }
    args.push(step.out());
    args.push(Arg::value(&s.scale));
    args.push(Arg::count(s.lists));
    args.push(Arg::count(s.queries));
    args.push(Arg::size(s.keys));
    let counts = [
        s.heads,
        s.kv_heads,
        s.picks,
        s.splits,
        usize::from(s.ragged),
        usize::from(s.from_list),
        s.window.0.min(u32::MAX as usize),
        s.window.1.min(u32::MAX as usize),
        s.kept_param,
        s.page_shift,
        s.page_mask,
    ];
    args.extend(counts.into_iter().map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::grid((s.lists * s.splits, 1), s.warps * LANES),
    }]
}

fn split_load(k: &IntelListedSplit, _: usize) -> Option<Load> {
    let s = &k.0;
    let group = s.warps * LANES;
    let keys = s.seen as f64;
    let slots = (s.lists / s.heads).min(s.seqs.max(1)) as f64;
    let kv = 4.0 * keys * (slots * (s.kv_heads * LISTED_WIDTH) as f64);
    Some(Load {
        threads: s.lists * s.splits * group,
        group,
        trips: (keys / (s.warps * s.splits) as f64).max(1.0),
        trip: Ops {
            float: 80.0,
            special: 1.0,
            loads: 2.0,
            fresh: 1.0,
            width: 32.0,
            ..Ops::default()
        },
        reads: vec![2.0 * s.len as f64, kv],
        written: (4 * s.lists * s.splits * (LISTED_WIDTH + 2)) as f64,
        flight: 64.0,
        group_bytes: split_slm(s.warps) as f64,
    })
}

fn merge_accepts(k: &IntelListedMerge, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 if k.0.sink_mode == 0 => true,
        _ => !form.narrow(),
    }
}

fn merge_emits(k: &IntelListedMerge, form: &dyn Stored) -> bool {
    form.name() == k.0.out_form.name()
}

fn merge_needs() -> Needs {
    Needs {
        lanes: Lanes::Any,
        group_bytes: MERGE_SLM,
        group_threads: MERGE_THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn merge_launches(k: &IntelListedMerge, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(s.lists),
        Arg::count(s.heads),
        Arg::count(s.splits),
        Arg::count(s.sink_mode),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((s.lists, 1), MERGE_THREADS),
    }]
}

fn merge_load(k: &IntelListedMerge, _: usize) -> Option<Load> {
    let s = &k.0;
    let parts = (4 * s.lists * s.splits * (LISTED_WIDTH + 2)) as f64;
    let out_elem = if s.out_bf16() { 2.0 } else { 4.0 };
    Some(Load {
        threads: s.lists * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: s.splits as f64,
        trip: Ops {
            float: 2.0,
            loads: 1.0,
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![parts],
        written: out_elem * s.len as f64,
        flight: 16.0,
        group_bytes: MERGE_SLM as f64,
    })
}

/// Xe2 SIMD16 split-K listed attention pass.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_split",
    sizes = [self.0.len, self.0.keys.most(), self.0.picks, self.0.splits],
    work = self.0.lists * self.0.picks * LISTED_WIDTH,
    guess = SPLIT_GUESS,
    accepts = split_accepts,
    emits = split_emits,
    needs = split_needs(&self.0),
    order = Order::PerConfig,
    source = split_source(&self.0),
    launches = split_launches,
    load = split_load,
    load_key = tessera_lower::load_key((
        self.0.len,
        self.0.lists,
        self.0.heads,
        self.0.kv_heads,
        self.0.seqs,
        self.0.seen,
        self.0.warps,
        self.0.splits,
    )),
)]
struct IntelListedSplit(SplitSpec);

/// Xe2 SIMD16 split-K merge pass with sinks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_listed_merge",
    sizes = [self.0.len, self.0.splits],
    work = self.0.len * self.0.splits,
    guess = MERGE_GUESS,
    accepts = merge_accepts,
    emits = merge_emits,
    needs = merge_needs(),
    order = Order::PerConfig,
    source = merge_source(&self.0),
    launches = merge_launches,
    load = merge_load,
    load_key = tessera_lower::load_key((self.0.len, self.0.lists, self.0.splits, self.0.out_bf16())),
)]
struct IntelListedMerge(MergeSpec);

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if killed() {
        return None;
    }
    let (s, reads) = listed::site(tree, at)?;
    if s.width != LISTED_WIDTH || s.rel_win != 0 || s.bias_stride.is_some() {
        return None;
    }
    if s.heads == 0 || s.kv_heads == 0 || !s.heads.is_multiple_of(s.kv_heads) {
        return None;
    }
    if [s.q_form, s.k_form, s.v_form]
        .iter()
        .any(|f| f.name() != BF16_FORM.name())
    {
        return None;
    }
    if !matches!(s.out_form.name(), "bf16" | "f32") {
        return None;
    }
    let (paged, kept_param, page_shift, page_mask) = kept_geom(s.kept, s.context)?;
    let lists = s.len / LISTED_WIDTH;
    let rows = lists / s.heads;
    let target = tessera_lower::plan_target(tree, rows);
    let tune = Tune::at(&tree.knobs, target);
    if tune.on() != 1 || rows >= tune.row_cap() || s.keys.most() < tune.min_keys() {
        return None;
    }
    let warps = tune.warps();
    let splits = tune.splits();
    let seen = if s.from_list {
        s.picks.min(s.seen())
    } else {
        s.seen()
    };
    let split = SplitSpec {
        len: s.len,
        lists,
        seqs: s.seqs,
        queries: s.queries,
        keys: s.keys,
        seen,
        heads: s.heads,
        kv_heads: s.kv_heads,
        picks: s.picks,
        warps,
        splits,
        ragged: s.ragged,
        from_list: s.from_list,
        scale: s.scale,
        window: s.window,
        kept: s.kept,
        paged,
        kept_param,
        page_shift,
        page_mask,
    };
    let merge = MergeSpec {
        len: s.len,
        lists,
        heads: s.heads,
        splits,
        sink_mode: s.sink_mode,
        out_form: s.out_form,
    };
    let split_reads = [
        Read::Node(reads[0]),
        Read::Node(reads[1]),
        Read::Node(reads[2]),
        Read::Node(reads[3]),
        Read::Node(reads[4]),
        Read::Node(reads[5]),
    ];
    let merge_reads = [Read::Draft(0), Read::Node(reads[6])];
    let parts = lists * splits * (LISTED_WIDTH + 2);
    Some(vec![
        Draft::new(IntelListedSplit(split), split_reads, parts),
        Draft::new(IntelListedMerge(merge), merge_reads, s.len),
    ])
}

tessera_lower::rule!("intel_listed_split", propose, lacks = INTEL_LACKS);
