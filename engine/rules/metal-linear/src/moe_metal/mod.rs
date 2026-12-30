//! Native Metal coalesced matmul for picked MoE experts.

mod tensor;

pub use tensor::{MoeTxShape, moe_active_tiles, moe_grouped_load, pick_moe_bm};
use tensor::{mxfp4_pf_way, tensor_way};
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, load_key, plan_target,
};

pub(crate) const THREADS: usize = 128;
const COLS_PER_TG: usize = 16;
const BLOCK: usize = 32;
const LACKS: &[Backend] = Backend::Metal.others();
pub(crate) const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("../mxfp4.metal"),
    include_str!("../mma.metal"),
    include_str!("moe_metal.metal")
);
/// Low default guess so Metal prefers coalesced MoE matmul.
const GUESS: f64 = 1.0e-12;

tessera_lower::knob_table! {
    kernel "moe_metal" as MoeTune;
    pf_min_rows, knob 4..=4096, unset;
    pf_min_rpe_x10, knob 1..=1000, dynamic;
    bm8_max_rpe = 6, knob 1..=64;
    bm16_max_rpe = 14, knob 1..=128;
    bm32_max_rpe = 28, knob 1..=256;
    force_bm, knob 8..=64, unset;
}

const ENTRIES: &[(&str, &str, bool)] = &[
    ("f32", "pm_f32", false),
    ("bf16", "pm_bf16", false),
    ("f16", "pm_f16", false),
    ("fp8", "pm_fp8", false),
    ("mxfp8", "pm_mxfp8", true),
    ("mxfp4", "pm_mxfp4", true),
    ("q8_0", "pm_q8_0", true),
    ("int4_g32", "pm_int4_g32", true),
    ("q4_0", "pm_q4_0", true),
    ("rocmfp4", "pm_rocmfp4", true),
    ("rocmfp4_fast", "pm_rocmfp4_fast", true),
    ("rocmfp2", "pm_rocmfp2", true),
];

fn lookup(form: &str) -> Option<(&'static str, bool)> {
    ENTRIES.iter().find(|e| e.0 == form).map(|e| (e.1, e.2))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = moe_accepts,
    emits = tessera_linear::f32_only,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = moe_launches,
    load = moe_load,
    load_key = load_key((self.shape, self.form.name(), self.entry)),
)]
struct MetalMoe {
    shape: MoeTxShape,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn moe_accepts(k: &MetalMoe, input: usize, form: &dyn Stored) -> bool {
    (input == 0 && form.name() == "f32")
        || (input == 1 && form.name() == k.form.name())
        || (input == 2 && !form.narrow())
}

fn moe_load(k: &MetalMoe, _: usize) -> Option<Load> {
    let s = k.shape;
    let groups = s.n.div_ceil(COLS_PER_TG) * s.rows;
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: s.k.div_ceil(128) as f64,
        reads: vec![
            k.form.bytes(s.rows * s.n * s.k) as f64,
            (4 * s.rows * s.k) as f64,
        ],
        written: (4 * s.rows * s.n) as f64,
        flight: 512.0,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous stretches along `k`.
    l.trip.fresh = 1.0;
    Some(l)
}

fn moe_launches(k: &MetalMoe, step: &Step) -> Vec<Launch> {
    let s = k.shape;
    let shape = Shape::grid((s.n.div_ceil(COLS_PER_TG), s.rows), THREADS);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

fn has_tx_rule() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| {
        tessera_lower::rules()
            .iter()
            .any(|r| r.name == "moe_mxfp4_metal")
    })
}

fn grp_claims(tree: &Tree, s: MoeTxShape, tune: MoeTune<'_>) -> bool {
    let tgt = plan_target(tree, s.rows / s.repeat.max(1));
    let k = |nm| tree.knobs.at("moe_metal", nm, &tgt);
    let max = k("grp_max_rpe_x10").unwrap_or(0);
    let off = max == 0 || s.count == 0 || tune.force_bm().is_some() || k("tx_splits").is_some();
    if off || k("tx_fast_nr").unwrap_or(0) > 0 {
        return false;
    }
    let def = [4096, 12][usize::from(crate::is_g17_plus(&tree.chip))];
    let min = k("grp_min_rows")
        .or_else(|| k("down_pf_min_rows"))
        .or_else(|| tune.pf_min_rows())
        .unwrap_or(def);
    s.rows >= min && s.rows.saturating_mul(10) <= s.count.saturating_mul(max)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    let (mat, post, cap) = crate::post::match_relu2(tree, at).unwrap_or((at, 0, 0.0));
    let site: Matmul = tree.site(mat)?;
    let p: Picked = site.picked?;
    if [site.m, site.n, site.k].contains(&0)
        || tree.node(site.x).form.name() != "f32"
        || tree.node(mat).form.name() != "f32"
    {
        return None;
    }
    let (entry, block) = lookup(site.form.name())?;
    if block && !site.k.is_multiple_of(BLOCK) {
        return None;
    }
    let shape = MoeTxShape {
        rows: site.m,
        n: site.n,
        k: site.k,
        count: p.count,
        stride: p.stride,
        offset: p.offset,
        repeat: p.repeat,
        first: p.first.unwrap_or(0),
        post,
        cap_bits: cap.to_bits(),
    };
    let kernel = MetalMoe {
        shape,
        form: site.form,
        entry,
    };
    let reads = site.reads();
    let tune = MoeTune::at(&tree.knobs, plan_target(tree, site.m / p.repeat.max(1)));
    let mut drafts = vec![Draft::new(kernel, reads.clone(), site.m * site.n).choice(0)];
    let compute = tree.compute_at(mat);
    if site.form.name() == "mxfp4" {
        let tx = has_tx_rule();
        if !tx || !grp_claims(tree, shape, tune) {
            drafts.extend(mxfp4_pf_way(shape, site.form, &reads, tune, 1));
        }
        if !tx && compute == Compute::Bf16 {
            drafts.extend(tensor_way(shape, site.form, &reads, tune, 2));
        }
    } else if site.form.name() == BF16_FORM.name() && compute == Compute::Bf16 {
        drafts.extend(tensor_way(shape, site.form, &reads, tune, 1));
    }
    Some(drafts)
}

tessera_lower::rule!("moe_metal", propose, lacks = LACKS);
