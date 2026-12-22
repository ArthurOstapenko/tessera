//! Group the routed picks before either projection.
use super::PfDims;
use tessera_device::{Backend, needs, trellis_form::meta_len};
use tessera_graph::Order;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Read, Shape, Source, Step, form::Load as Stored, load_key,
    prefixed,
};

const MOE_RELU2_GROUP: &str = include_str!("group.cu");
tessera_device::device_module!(
    pub(crate) moe_relu2_group_source,
    pub(crate) moe_relu2_group_source_with = Cuda("moe_relu2_group.kernel", MOE_RELU2_GROUP)
);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_group",
    order = Order::PerConfig,
    source = group_source(self),
    launches = pf_group_launches,
    load = pf_group_load,
    load_key = load_key((self.d.rows, self.d.count, self.d.first, self.d.bm, self.threads, self.min_blocks)),
    needs = needs(Backend::Cuda, (2048 + 2 * (self.threads / 32)) * 4, self.threads),
    accepts = pf_group_accepts,
    emits = pf_group_emits,
    sizes = [self.d.rows, self.d.count, self.d.bm],
    work = self.d.rows + self.d.count,
    shared,
    unproven,
    pdl,
)]
struct Relu2PfGroup {
    d: PfDims,
    threads: usize,
    min_blocks: Option<usize>,
}

fn pf_group_load(g: &Relu2PfGroup, _: usize) -> Option<Load> {
    let d = g.d;
    Some(Load {
        threads: g.threads,
        group: g.threads,
        trips: d.rows.div_ceil(g.threads) as f64,
        reads: vec![(d.rows * 4) as f64],
        written: (meta_len(d.rows, d.count, d.bm) * 4) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn pf_group_accepts(_: &Relu2PfGroup, input: usize, form: &dyn Stored) -> bool {
    matches!((input, form.name()), (0, "u32"))
}

fn pf_group_emits(_: &Relu2PfGroup, form: &dyn Stored) -> bool {
    matches!(form.name(), "u32")
}

fn pf_group_launches(g: &Relu2PfGroup, step: &Step) -> Vec<Launch> {
    let d = g.d;
    let counts = [d.rows, d.count, d.first, d.bm];
    vec![Launch::plain(step, &counts, Shape::grid((1, 1), g.threads))]
}

/// Builds a shared tile-grouping draft for routed ReLU^2 MoE picks.
pub(crate) fn group_draft(
    dims: [usize; 4],
    ids: Read,
    min_blocks: Option<usize>,
    warps: usize,
    chip: &str,
) -> Draft {
    let [rows, count, first, bm] = dims;
    let d = PfDims {
        rows,
        k: 0,
        n: 0,
        count,
        whole: count,
        first,
        bm,
    };
    let threads = warps * 32;
    let sm_threads = match tessera_device::sm_arch(chip) {
        Some(75) => 1024,
        Some(86 | 87 | 89 | 120 | 121) => 1536,
        _ => 2048,
    };
    Draft::new(
        Relu2PfGroup {
            d,
            threads,
            min_blocks: min_blocks.map(|b| b.min(sm_threads / threads)),
        },
        [ids],
        meta_len(rows, count, bm),
    )
}

fn group_source(g: &Relu2PfGroup) -> Source {
    let defs = g.min_blocks.map(|v| ("R2_PF_GROUP_BLK", v));
    let base = "r2_pf_group";
    if g.threads == 256 {
        return moe_relu2_group_source_with(base, defs);
    }
    let entry = prefixed(&format!("t{}_", g.threads), base);
    moe_relu2_group_source_with(
        entry,
        defs.into_iter().chain([("R2_GROUP_THREADS", g.threads)]),
    )
}
