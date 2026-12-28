//! Intel Xe2 top-k of narrow rows, one SIMD32 thread each.

use tessera_lower::form::bf16_flag;
use tessera_lower::{
    Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
    load_key, plan_target, sites,
};

const KERNEL: &str = include_str!("top_k.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
/// Exact `"1"` disables the kernel at runtime.
pub(crate) const KILL: &str = "TESSERA_DISABLE_INTEL_TOP_K";
/// Each lane holds 16 keys and writes one pick.
const LANES: usize = 32;
const SLOTS: usize = 16;

tessera_lower::knob_table! {
    kernel "intel_top_k" as TopKTune;
    // The generic top-k keeps every plan while off.
    on = 0, knob 0..=1;
    on = 1, chip "0xe223";
}

/// Indices of each row's `k` largest entries, best first.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_top_k",
    sizes = [self.rows, self.width, self.k],
    work = self.rows * self.width * self.k,
    guess = GUESS * 0.25,
    accepts = bf16_flag(form) == Some(self.bf16),
    emits = form.name() == "u32",
    needs = Needs {
        group_threads: LANES,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    },
    source = Source::only(Backend::Intel, KERNEL, "intel_top_k"),
    launches = top_launches,
    load = top_load,
    load_key = load_key((self.rows, self.width, self.k, self.bf16)),
)]
struct IntelTopK {
    rows: usize,
    width: usize,
    k: usize,
    first: usize,
    whole: usize,
    bf16: bool,
}

fn top_launches(t: &IntelTopK, step: &Step) -> Vec<Launch> {
    let counts = [t.rows, t.width, t.k, t.first, t.whole, usize::from(t.bf16)];
    vec![Launch::plain(
        step,
        &counts,
        Shape::grid((t.rows, 1), LANES),
    )]
}

fn top_load(t: &IntelTopK, _: usize) -> Option<Load> {
    let word = if t.bf16 { 2 } else { 4 };
    // One pass fills the slots, then one a pick.
    let passes = (1 + t.k) as f64;
    let trips = passes * SLOTS as f64;
    Some(Load {
        threads: t.rows * LANES,
        group: LANES,
        trips,
        // A slot: two compares, two selects, a maximum, its index.
        trip: Ops {
            int: 6.0,
            // The first pass loads, in one overlapping burst.
            loads: 1.0 / passes,
            fresh: 1.0 / trips,
            width: word as f64,
            ..Ops::default()
        },
        reads: vec![(word * t.rows * t.width) as f64],
        written: (4 * t.rows * t.k) as f64,
        flight: LANES as f64,
        ..Load::default()
    })
}

fn propose_top_k(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let top: sites::Top = tree.site(at)?;
    let on = TopKTune::at(&tree.knobs, plan_target(tree, top.rows)).on() == 1;
    // One pick stays with the argmax kernels.
    let fits = top.width <= LANES * SLOTS && (2..=LANES).contains(&top.k);
    if !on || !fits || !crate::mm::env_on(KILL) {
        return None;
    }
    let kernel = IntelTopK {
        rows: top.rows,
        width: top.width,
        k: top.k,
        first: top.first,
        whole: top.whole,
        bf16: bf16_flag(tree.node(top.x).form)?,
    };
    Some(vec![Draft::new(kernel, [top.x], top.rows * top.k)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_top_k", propose_top_k);
