//! Fused Metal rule for partial-RoPE tails.

use tessera_composites::rope_tail::{RopeTailCore, match_rope_tail};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, bf16_flag};
use tessera_lower::module::{Module, included_text};
use tessera_lower::{Backend, Draft, Kernel, Launch, Load, Needs, Source, Step, T, Tree, load_key};

const THREADS: usize = 256;
const LACKS: &[Backend] = Backend::Metal.others();

static ROPE_TAIL_MODULE: Module = Module {
    krate: "metal-ds41",
    file: "rope_tail_metal.metal",
    rule: "metal_rope_tail",
    raw: include_str!("rope_tail_metal.metal"),
    flat: included_text,
    needs: Needs::NONE,
    defines: &[],
    entries: [&[], &[]],
};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_rope_tail_inplace",
    sizes = self.0.sizes(),
    work = self.0.work(false),
    accepts = MetalRopeTailInPlace::accepts,
    emits = MetalRopeTailInPlace::emits,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(ROPE_TAIL_MODULE.text(), "rope_tail_inplace"),
    launches = MetalRopeTailInPlace::launches,
    load = MetalRopeTailInPlace::load,
    load_key = load_key(self.0.key()),
    overwrites,
    unproven,
)]
struct MetalRopeTailInPlace(RopeTailCore);

impl MetalRopeTailInPlace {
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.0.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        bf16_flag(form) == Some(self.0.x_bf16)
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        self.0.grid_launch(step, None, THREADS)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.0.load(None, THREADS))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_rope_tail_copy",
    sizes = self.core.sizes(),
    work = self.core.work(true),
    accepts = MetalRopeTailCopy::accepts,
    emits = MetalRopeTailCopy::emits,
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(ROPE_TAIL_MODULE.text(), "rope_tail_copy"),
    launches = MetalRopeTailCopy::launches,
    load = MetalRopeTailCopy::load,
    load_key = load_key((self.core.key(), self.out_bf16)),
    unproven,
)]
struct MetalRopeTailCopy {
    core: RopeTailCore,
    out_bf16: bool,
}

impl MetalRopeTailCopy {
    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        self.core.accepts(input, form)
    }
    fn emits(&self, form: &dyn Stored) -> bool {
        bf16_flag(form) == Some(self.out_bf16)
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        self.core.grid_launch(step, Some(self.out_bf16), THREADS)
    }
    fn load(&self, _: usize) -> Option<Load> {
        Some(self.core.load(Some(self.out_bf16), THREADS))
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let draft =
        match_rope_tail(tree, at)?.into_draft(tree, MetalRopeTailInPlace, |core, out_bf16| {
            MetalRopeTailCopy { core, out_bf16 }
        });
    Some(vec![draft])
}

tessera_lower::rule!("metal_rope_tail", propose, lacks = LACKS);
