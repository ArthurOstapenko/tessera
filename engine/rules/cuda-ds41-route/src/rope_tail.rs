//! CUDA Blackwell fused rule for partial-RoPE tails (`rope_tail_at` and `rope_heads`).

use tessera_composites::rope_tail::RopeTailCore;
use tessera_cuda_attention::io_match;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{ByBackend, Draft, Kernel, Launch, Load, Source, Step, T, Tree, load_key};

const ROPE_SRC: &str = include_str!("rope_tail.cu");
const THREADS: usize = 256;

tessera_device::device_module!(ds41_rope_mod = Cuda("ds41_rope_tail.cu", ROPE_SRC));

fn rt_source(entry: &'static str) -> Source {
    let text = ds41_rope_mod();
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_rope_tail_inplace",
    sizes = self.0.sizes(),
    work = self.0.work(false),
    accepts = rti_accepts,
    emits = rti_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = rt_source("tessera_ds41_rope_tail_inplace"),
    launches = rti_launches,
    load = rti_load,
    load_key = load_key(self.0.key()),
    overwrites,
    unproven,
    pdl,
)]
struct Ds41RopeTailInPlace(RopeTailCore);

fn rti_accepts(k: &Ds41RopeTailInPlace, input: usize, form: &dyn Stored) -> bool {
    k.0.accepts(input, form)
}

fn rti_emits(k: &Ds41RopeTailInPlace, form: &dyn Stored) -> bool {
    io_match(k.0.x_bf16, form)
}

fn rti_launches(k: &Ds41RopeTailInPlace, step: &Step) -> Vec<Launch> {
    k.0.grid_launch(step, None, THREADS)
}

fn rti_load(k: &Ds41RopeTailInPlace, _: usize) -> Option<Load> {
    Some(k.0.load(None, THREADS))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_rope_tail_copy",
    sizes = self.core.sizes(),
    work = self.core.work(true),
    accepts = rtc_accepts,
    emits = rtc_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = rt_source("tessera_ds41_rope_tail_copy"),
    launches = rtc_launches,
    load = rtc_load,
    load_key = load_key((self.core.key(), self.out_bf16)),
    unproven,
    pdl,
)]
struct Ds41RopeTailCopy {
    core: RopeTailCore,
    out_bf16: bool,
}

fn rtc_accepts(k: &Ds41RopeTailCopy, input: usize, form: &dyn Stored) -> bool {
    k.core.accepts(input, form)
}

fn rtc_emits(k: &Ds41RopeTailCopy, form: &dyn Stored) -> bool {
    io_match(k.out_bf16, form)
}

fn rtc_launches(k: &Ds41RopeTailCopy, step: &Step) -> Vec<Launch> {
    k.core.grid_launch(step, Some(k.out_bf16), THREADS)
}

fn rtc_load(k: &Ds41RopeTailCopy, _: usize) -> Option<Load> {
    Some(k.core.load(Some(k.out_bf16), THREADS))
}

pub(crate) use tessera_composites::rope_tail::lead_extent;
pub use tessera_composites::rope_tail::match_rope_tail;

fn check_rope_tail(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let draft =
        match_rope_tail(tree, at)?.into_draft(tree, Ds41RopeTailInPlace, |core, out_bf16| {
            Ds41RopeTailCopy { core, out_bf16 }
        });
    Some(Ok(vec![draft]))
}

cuda_rule!("fast_ds41_rope_tail", check = check_rope_tail);
