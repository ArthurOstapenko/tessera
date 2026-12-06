//! Native ROCm wave32 Gated DeltaNet ragged recurrence and WY rules.

use crate::{plan_target, rocm_source};
use tessera_attention::hand::{DeltaKernels, propose_delta_with};
use tessera_device::{ROCM_LACKS, f32_only, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, sites,
};

const KERNEL: &str = include_str!("delta.cu");
const DELTA_LOCAL: &[(&str, &str)] = &[("delta_wy.cuh", include_str!("delta_wy.cuh"))];
const THREADS: usize = 128;
const WY_THREADS: usize = 256;
const WY_MIN_ROWS: usize = 32;
const WY128_SMEM: usize = 60_096;

tessera_device::device_module!(
    pub(crate) rocm_delta_source = Rocm("rocm_delta.kernel", KERNEL, DELTA_LOCAL)
);

tessera_registry::knob_table! {
    kernel "rocm_delta_rows";
    dec_max_rows = 16, knob 0..=16;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
    waves_per_eu, knob 1..=7, unset;
}

fn rocm_delta_waves_cap(chip: &str) -> usize {
    if chip.starts_with("gfx11") { 7 } else { 5 }
}

fn rocm_delta(entry: &'static str) -> Source {
    Source::rocm(rocm_delta_source(), entry)
}

fn rocm_delta_with(entry: &'static str, waves: Option<usize>) -> Source {
    rocm_source(rocm_delta_source(), "ROCM_DELTA_WAVES", waves, entry)
}

static ROCM_DELTA: DeltaKernels = DeltaKernels {
    name: "rocm_delta_rows",
    source: rocm_delta,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    entries: ["rocm_delta_dec_128", "rocm_delta_128", "rocm_delta_64"],
    groups: [[THREADS, 64], [THREADS, 32]],
};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.125,
    accepts = wy_accepts,
    emits = f32_only,
    needs = wy_needs(),
    order = Order::PerConfig,
    source = rocm_delta("rocm_delta_wy128"),
    launches = wy_launches,
    commit = wy_commit,
    no_spare,
)]
struct RocmDeltaWy {
    site: sites::Delta,
    keeping: Keeping,
}

fn wy_accepts(_: &RocmDeltaWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn wy_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: WY128_SMEM,
        group_threads: WY_THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn wy_launches(k: &RocmDeltaWy, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let mut args = Vec::with_capacity(17);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for dim in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(k.keeping.rows(site.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    let shape = Shape::Grid {
        across: site.seqs * site.heads * (site.width / 128),
        down: 1,
        threads: WY_THREADS,
    };
    vec![Launch { args, shape }]
}

fn wy_commit(k: &RocmDeltaWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaWy { keeping, ..*k })
}

fn propose_rocm_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_with(
        &ROCM_DELTA,
        tree,
        at,
        |rows| {
            let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
            let waves = tune
                .waves_per_eu()
                .map(|w| w.min(rocm_delta_waves_cap(&tree.chip)));
            (tune.dec_max_rows(), waves)
        },
        Some(rocm_delta_with),
    )
}

fn propose_rocm_delta_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.key_width != 128 || site.width == 0 || site.kv_heads == 0 {
        return None;
    }
    if !site.width.is_multiple_of(128) {
        return None;
    }
    let plan = plan_target(tree, site.rows.most());
    let wy_min = Tune::at(&tree.knobs, plan).wy_min_rows();
    if site.rows.most() < wy_min {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = RocmDeltaWy {
        site,
        keeping: tree.keeping(),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

rocm_rule!("rocm_delta", propose_rocm_delta);
rocm_rule!("rocm_delta_wy", propose_rocm_delta_wy);
