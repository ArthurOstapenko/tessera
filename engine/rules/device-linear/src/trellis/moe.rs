//! CUDA and ROCm picked trellis matmul for MoE experts.

use super::trellis_source_with;
use crate::{Backend, RocmSource, cuda_rule, io_defs, needs, rocm_needs};
use tessera_graph::Order;
use tessera_lower::sites::Coded;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::parse_form;

const BLOCK: usize = 128;
const THREADS: usize = 256;
const SMEM: usize = 4096 * 4;
const ROCM_SMEM: usize = 10 * 1024;

tessera_lower::knob!("picked_trellis", "chunk", 1, 4);
tessera_lower::knob!("picked_trellis", "min_blocks", 1, 16);
tessera_lower::knob!("picked_trellis", "gen_min_blocks", 1, 16);

fn picked_name(rocm: bool, turned: bool) -> &'static str {
    match (rocm, turned) {
        (true, true) => "rocm_picked_trellis_t",
        (true, false) => "rocm_picked_trellis",
        (false, true) => "picked_trellis_t",
        (false, false) => "picked_trellis",
    }
}

fn rocm_entry(k: &PickedTrellis) -> &'static str {
    if k.site.turned && k.book == 2 {
        "rocm_pick_pmcgx_t"
    } else {
        "rocm_pick_gen"
    }
}

fn entry_name(k: &PickedTrellis) -> &'static str {
    if k.site.turned && k.bits == 3 && k.book == 2 {
        "ptr_k3_pmcgx_t"
    } else {
        "ptr_gen"
    }
}

fn picked_source(k: &PickedTrellis) -> Source {
    let entry = entry_name(k);
    let mut defs = Vec::new();
    if let Some(c) = k.chunk {
        defs.push(("PTR_CHUNK", c as usize));
    }
    if entry == "ptr_k3_pmcgx_t" {
        if let Some(mb) = k.min_blocks {
            defs.push(("PTR_K3_MIN_BLOCKS", mb as usize));
        }
    } else if let Some(mb) = k.gen_min_blocks {
        defs.push(("PTR_GEN_MIN_BLOCKS", mb as usize));
    }
    let s = &k.site;
    trellis_source_with(entry, io_defs(defs, s.x_bf16, s.y_bf16, s.o_bf16))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.site.form.suffixed(picked_name(self.rocm.is_some(), self.site.turned)),
    sizes = [self.site.rows, self.site.n, self.site.k],
    work = self.site.rows * self.site.n * self.site.k,
    accepts = self.site.accepts(input, form),
    emits = self.site.emits(form),
    needs = if self.rocm.is_some() { rocm_needs(ROCM_SMEM, THREADS, false) } else { picked_needs() },
    order = Order::PerConfig,
    source = if let Some(src) = self.rocm.0 {
        Source::rocm(src, rocm_entry(self))
    } else {
        picked_source(self)
    },
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.site.rows,
        self.site.n,
        self.site.k,
        self.site.repeat,
        self.site.turned,
        self.site.post,
        self.site.form.name(),
        (self.site.x_bf16, self.site.y_bf16, self.site.o_bf16, self.rocm.is_some()),
    )),
    unproven,
)]
/// Picked trellis matmul over the experts each row selects.
pub struct PickedTrellis {
    pub site: Coded,
    pub bits: u32,
    pub book: u32,
    pub rocm: RocmSource,
    pub chunk: Option<u32>,
    pub min_blocks: Option<u32>,
    pub gen_min_blocks: Option<u32>,
}

fn picked_needs() -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, SMEM, THREADS)
    }
}

fn load(k: &PickedTrellis, _: usize) -> Option<Load> {
    Some(k.site.load(BLOCK, THREADS))
}

fn launches(k: &PickedTrellis, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.site.n / BLOCK,
        down: k.site.rows,
        threads: THREADS,
    };
    let args = k.site.args(step, k.bits, k.book);
    vec![Launch { args, shape }]
}

/// Matches rotated or plain picked trellis MoE matmuls.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find(tree, at, BLOCK)?;
    let (bits, book) = parse_form(site.form.name())?;
    let kernel = PickedTrellis {
        site,
        bits,
        book,
        rocm: RocmSource(None),
        chunk: tree.knobs.get("picked_trellis", "chunk").map(|v| v as u32),
        min_blocks: tree
            .knobs
            .get("picked_trellis", "min_blocks")
            .map(|v| v as u32),
        gen_min_blocks: tree
            .knobs
            .get("picked_trellis", "gen_min_blocks")
            .map(|v| v as u32),
    };
    Some(vec![Draft::new(kernel, reads, site.rows * site.n)])
}

cuda_rule!("picked_trellis", propose);
