//! Zero-spill CUDA tree-topology KDA/GDN lowering rule.

use crate::{io_match, match_kda};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Shape, Source, Step,
    T, Tree,
};

const TKDA_THREADS: usize = 32;
const TKDA_SMEM: usize = 22_528;

tessera_device::device_module!(kda_text = Cuda("tree_kda.cu", include_str!("tree_kda.cu"), &[]));

fn kda_source() -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| kda_text()),
        entry: "tessera_tree_kda_rows",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_kda_rows",
    sizes = [self.seqs, self.rows.most(), self.heads, self.width],
    work = self.out() * self.key_width * 4,
    guess = GUESS * 0.25,
    order = if self.fast_math { Order::PerConfig } else { Order::Fixed },
    accepts = kda_accepts,
    emits = kda_emits,
    needs = needs(Backend::Cuda, TKDA_SMEM, TKDA_THREADS),
    source = kda_source(),
    launches = kda_launches,
    commit = kda_commit,
    no_spare,
)]
struct CudaTreeKda {
    scale: f32,
    seqs: usize,
    rows: Extent,
    heads: usize,
    kv_heads: usize,
    key_width: usize,
    width: usize,
    vector_decay: bool,
    fast_math: bool,
    keeping: Keeping,
    bf16_mask: u32,
}

impl CudaTreeKda {
    fn out(&self) -> usize {
        self.rows.most() * self.heads * self.width
    }
}

fn kda_accepts(k: &CudaTreeKda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.bf16_mask >> input) & 1) != 0, form),
        5..=7 => form.name() == "u32",
        8 => form.name() == "f32",
        _ => false,
    }
}

fn kda_emits(k: &CudaTreeKda, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn kda_commit(k: &CudaTreeKda) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaTreeKda { keeping, ..*k })
}

fn kda_launches(k: &CudaTreeKda, step: &Step) -> Vec<Launch> {
    let (ds, st) = if k.vector_decay {
        (k.key_width, 1)
    } else {
        (1, 0)
    };
    let store_flags = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.fast_math) << 1)
        | ((k.bf16_mask as usize) << 8);
    let mut args: Vec<Arg> = (0..9).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.key_width),
        Arg::count(k.width),
        Arg::count(ds),
        Arg::count(st),
        Arg::count(store_flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (k.seqs * k.heads).max(1),
            down: k.width.div_ceil(8).clamp(1, 65_535),
            threads: TKDA_THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_kda(tree, at, false)?;
    let kernel = CudaTreeKda {
        scale: sp.scale,
        seqs: sp.seqs,
        rows: sp.rows,
        heads: sp.heads,
        kv_heads: sp.kv_heads,
        key_width: sp.key_width,
        width: sp.width,
        vector_decay: sp.vector_decay,
        fast_math: sp.fast_math,
        keeping: sp.keeping,
        bf16_mask: sp.bf16_mask,
    };
    Some(vec![Draft::new(kernel, sp.reads, kernel.out())])
}

cuda_rule!("cuda_tree_kda_rows", propose);
