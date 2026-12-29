//! CUDA Blackwell fused rule for partial-RoPE tails (`rope_tail_at` and `rope_heads`).

use tessera_composites::rope_tail::RopeTailCore;
use tessera_cuda_attention::io_match;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    ByBackend, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree, load_key,
};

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
    sizes = [self.0.rows.most(), self.0.heads, self.0.nope, self.0.half],
    work = self.0.rows.most() * self.0.heads * self.0.half * 2,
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
    let (args, total) = k.0.launch_args(step, None);
    vec![Launch {
        args,
        shape: Shape::grid((total.div_ceil(THREADS), 1), THREADS),
    }]
}

fn rti_load(k: &Ds41RopeTailInPlace, _: usize) -> Option<Load> {
    Some(k.0.load(None, THREADS))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_ds41_rope_tail_copy",
    sizes = [self.core.rows.most(), self.core.heads, self.core.nope, self.core.half],
    work = self.core.rows.most() * self.core.heads * (self.core.nope + self.core.half * 2),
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
    let (args, total) = k.core.launch_args(step, Some(k.out_bf16));
    vec![Launch {
        args,
        shape: Shape::grid((total.div_ceil(THREADS), 1), THREADS),
    }]
}

fn rtc_load(k: &Ds41RopeTailCopy, _: usize) -> Option<Load> {
    Some(k.core.load(Some(k.out_bf16), THREADS))
}

pub(crate) use tessera_composites::rope_tail::lead_extent;
pub use tessera_composites::rope_tail::match_rope_tail;

fn check_rope_tail(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = match_rope_tail(tree, at)?;
    let reads = vec![Read::Node(m.x_t), Read::Node(m.cos), Read::Node(m.sin)];
    let out_elems = m.rows.most() * m.heads * (m.nope + m.half * 2);
    let core = RopeTailCore {
        rows: m.rows,
        heads: m.heads,
        nope: m.nope,
        half: m.half,
        cos_off: m.cos_off,
        inv: m.inv,
        x_bf16: m.x_bf16,
        c_bf16: m.c_bf16,
        s_bf16: m.s_bf16,
    };
    let can_inplace = m.base_unshared && !tree.leaf(m.base) && m.x_bf16 == m.out_bf16;
    if can_inplace {
        Some(Ok(vec![Draft::new(
            Ds41RopeTailInPlace(core),
            reads,
            out_elems,
        )]))
    } else {
        let k = Ds41RopeTailCopy {
            core,
            out_bf16: m.out_bf16,
        };
        Some(Ok(vec![Draft::new(k, reads, out_elems)]))
    }
}

cuda_rule!("fast_ds41_rope_tail", check = check_rope_tail);
