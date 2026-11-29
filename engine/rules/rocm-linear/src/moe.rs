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
    match bm {
        16 => 16 * 1024 + 64,
        32 => 20 * 1024 + 128,
        _ => 28 * 1024 + 256,
    }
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
    if input == 2 {
        return form.name() == "f32";
    }
    k.site.accepts(input, form)
}

fn prefill_load(k: &RocmPickedPrefill, _: usize) -> Option<Load> {
    let s = k.site;
    let tiles = max_pick_tiles(s.rows, s.count, k.bm);
    let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
    let out = s.rows * s.n;
    let mut reads = vec![
        s.form.bytes(s.count * passes * s.n * s.k) as f64,
        (4 * (s.rows / s.repeat) * s.k) as f64,
        (4 * (1 + 3 * tiles + s.rows)) as f64,
    ];
    if s.turned {
        reads.extend([(4 * s.count * s.k) as f64, (4 * s.count * s.n) as f64]);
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
    let mut args = k.site.args(step, k.bits, k.book);
    args.push(Arg::value(&k.site.cap));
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
    Some(if site.rows > site.count * 32 {
        64
    } else if site.rows > site.count * 12 {
        32
    } else {
        16
    })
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
        let mut pf_reads: Vec<Read> = reads.iter().copied().map(Read::Node).collect();
        pf_reads[2] = Read::Draft(0);
        return Some(vec![
            Draft::new(group, [Read::Node(reads[2])], 1 + 3 * tiles + site.rows),
            Draft::new(kernel, pf_reads, site.rows * site.n),
        ]);
    }
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: RocmSource(Some(rocm_moe_source())),
        chunk: None,
        min_blocks: None,
        gen_min_blocks: None,
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

rocm_rule!("rocm_picked_trellis", propose_rocm);
