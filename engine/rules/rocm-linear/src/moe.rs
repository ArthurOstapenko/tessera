//! RDNA 3/3.5 ROCm picked trellis matmul for MoE experts.

use tessera_device::{f32_only, rocm_rule};
use tessera_device_linear::{BLOCK, PickedTrellis, RocmSource, THREADS, rocm_needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Coded, group_launch, group_load};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const MAX_GROUP_EXPERTS: usize = 2047;
const GROUP_SMEM: usize = (MAX_GROUP_EXPERTS + 1) * 2 * 4;
const ROCM_MOE: &str = include_str!("moe.cu");

tessera_device::device_module!(pub(crate) rocm_moe_source = Rocm("rocm_moe.kernel", ROCM_MOE));

fn max_pick_tiles(rows: usize, count: usize, bm: usize) -> usize {
    rows / bm + count + 1
}

fn prefill_entry(k: &RocmPickedPrefill) -> &'static str {
    match (k.site.turned && k.book == 2, k.bm) {
        (true, 16) => "rocm_pick_pf16_pmcgx",
        (true, 32) => "rocm_pick_pf32_pmcgx",
        (true, _) => "rocm_pick_pf64_pmcgx",
        (false, 16) => "rocm_pick_pf16_gen",
        (false, 32) => "rocm_pick_pf32_gen",
        (false, _) => "rocm_pick_pf64_gen",
    }
}

fn prefill_smem(bm: usize) -> usize {
    20 * 1024 + 4 * bm
}

fn prep_entry(bm: usize) -> &'static str {
    match bm {
        16 => "rocm_pick_prep16",
        32 => "rocm_pick_prep32",
        _ => "rocm_pick_prep64",
    }
}

fn prep_smem(bm: usize) -> usize {
    256 * bm
}

/// Grouped-expert WMMA picked trellis matmul for prefill.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(if self.site.turned { "rocm_picked_pf_t" } else { "rocm_picked_pf" }),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = prefill_accepts,
    emits = self.site.emits(form),
    needs = rocm_needs(prefill_smem(self.bm), THREADS, true),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), prefill_entry(self)),
    launches = prefill_launches,
    load = prefill_load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        self.bm,
    )),
    unproven,
)]
struct RocmPickedPrefill {
    site: Coded,
    bits: u32,
    book: u32,
    bm: usize,
}

fn prefill_accepts(k: &RocmPickedPrefill, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.site.form.name(),
        _ => form.name() == "f32",
    }
}

fn prefill_load(k: &RocmPickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let tiles = max_pick_tiles(s.rows, s.count, k.bm);
    let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
    let out = s.rows * s.n;
    let mut reads = vec![
        s.form.bytes(s.count * passes * s.n * s.k) as f64,
        (2 * s.rows * s.k) as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        reads.push((4 * s.count * s.n) as f64);
    }
    if s.post == 1 {
        reads.push((4 * s.n) as f64);
    } else if s.post == 2 || s.post == 4 {
        reads.push((4 * out) as f64);
    }
    Some(Load {
        threads: (s.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (s.k / BLOCK) as f64,
        reads,
        written: (4 * out) as f64,
        flight: 1024.0,
        group_bytes: prefill_smem(k.bm) as f64,
        ..Load::default()
    })
}

fn prefill_launches(k: &RocmPickedPrefill, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down: max_pick_tiles(k.site.rows, k.site.count, k.bm),
        threads: THREADS,
    };
    let s = k.site;
    let read = |on: bool, i: usize| step.read(if on { i } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        read(s.turned, 3),
        read(matches!(s.post, 1 | 2 | 4), 4),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::value(&k.bits),
        Arg::value(&k.book),
        Arg::count(usize::from(s.turned)),
        Arg::value(&s.post),
        Arg::value(&s.cap),
    ];
    vec![Launch { args, shape }]
}

/// Pre-rotates grouped expert inputs into WMMA f16 layout.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_prep",
    sizes = [self.rows, self.k, self.count, self.bm],
    work = self.rows * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = rocm_needs(prep_smem(self.bm), THREADS, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), prep_entry(self.bm)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.k,
        self.count,
        self.repeat,
        self.bm,
        self.turned,
    )),
    shared,
    unproven,
)]
struct RocmPickPrep {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
    turned: bool,
}

fn prep_accepts(_: &RocmPickPrep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_load(p: &RocmPickPrep, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(p.rows, p.count, p.bm);
    let mut reads = vec![
        (4 * (p.rows / p.repeat) * p.k) as f64,
        (4 * (1 + 3 * tiles + p.rows)) as f64,
    ];
    if p.turned {
        reads.push((4 * p.count * p.k) as f64);
    }
    Some(Load {
        threads: (p.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (p.bm / 8) as f64,
        reads,
        written: (2 * p.rows * p.k) as f64,
        flight: 512.0,
        group_bytes: prep_smem(p.bm) as f64,
        ..Load::default()
    })
}

fn prep_launches(p: &RocmPickPrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: p.k / BLOCK,
        down: max_pick_tiles(p.rows, p.count, p.bm),
        threads: THREADS,
    };
    let su = step.read(if p.turned { 2 } else { 0 });
    let args = vec![
        step.read(0),
        step.read(1),
        su,
        step.out(),
        Arg::count(p.rows),
        Arg::count(p.k),
        Arg::count(p.count),
        Arg::count(p.repeat),
        Arg::count(usize::from(p.turned)),
    ];
    vec![Launch { args, shape }]
}

/// Groups routed row indices by expert into WMMA work tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_group",
    sizes = [self.rows, self.count, self.bm],
    work = self.rows + self.count,
    accepts = group_accepts,
    emits = f32_only,
    needs = rocm_needs(GROUP_SMEM, THREADS, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_source(), "rocm_pick_group"),
    launches = pick_group_launches,
    load = pick_group_load,
    shared,
    unproven,
)]
struct RocmPickGroup {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
}

fn group_accepts(_: &RocmPickGroup, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn pick_group_load(g: &RocmPickGroup, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(g.rows, g.count, g.bm);
    Some(group_load(g.rows, tiles, THREADS, GROUP_SMEM))
}

fn pick_group_launches(g: &RocmPickGroup, step: &Step) -> Vec<Launch> {
    group_launch(step, [g.rows, g.count, g.first, g.bm], THREADS)
}

/// Grouped prefill tile height, if the grouped path fits.
fn prefill_bm(site: &Coded) -> Option<usize> {
    if site.count > MAX_GROUP_EXPERTS || site.rows < 64 || site.rows < site.count * 2 {
        return None;
    }
    Some(if site.rows > site.count * 12 { 32 } else { 16 })
}

/// Matches rotated or plain picked trellis matmuls on ROCm.
fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    if site.any_bf16() {
        return None;
    }
    let name = site.form.name();
    let (bits, book) = parse_form(name).or_else(|| parse_mix_form(name).map(|b| (0, b)))?;
    if let Some(bm) = prefill_bm(&site) {
        let tiles = max_pick_tiles(site.rows, site.count, bm);
        let group = RocmPickGroup {
            rows: site.rows,
            count: site.count,
            first: site.first,
            bm,
        };
        let kernel = RocmPickedPrefill {
            site,
            bits,
            book,
            bm,
        };
        let prep = RocmPickPrep {
            rows: site.rows,
            k: site.k,
            count: site.count,
            repeat: site.repeat,
            bm,
            turned: site.turned,
        };
        let mut prep_reads = vec![Read::Node(reads[0]), Read::Draft(0)];
        if site.turned {
            prep_reads.push(Read::Node(reads[3]));
        }
        let mut pf_reads = vec![Read::Draft(1), Read::Node(reads[1]), Read::Draft(0)];
        if site.turned {
            pf_reads.push(Read::Node(reads[4]));
        }
        if matches!(site.post, 1 | 2 | 4) {
            pf_reads.push(Read::Node(reads[5]));
        }
        return Some(vec![
            Draft::new(group, [Read::Node(reads[2])], 1 + 3 * tiles + site.rows),
            Draft::new(prep, prep_reads, tiles * site.k * bm / 2),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: RocmSource(Some(rocm_moe_source())),
        bm: None,
        chunk: None,
        min_blocks: None,
        gen_min_blocks: None,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
