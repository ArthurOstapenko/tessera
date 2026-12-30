//! Zero-spill CUDA tree-topology depthwise causal conv lowering rule.

use crate::{io_match, match_conv};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Read, Shape, Source,
    Step, T, Tree,
};

const TCONV_THREADS: usize = 32;

tessera_lower::knob_table! {
    kernel "cuda_tree_conv" as TreeConvTune;
    fast_math = 0, knob 0..=1;
}

tessera_device::device_module!(conv_text = Cuda("tree_conv.cu", include_str!("tree_conv.cu"), &[]));

fn conv_source() -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| conv_text()),
        entry: "tessera_tree_conv_rows",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_conv_rows",
    sizes = [self.seqs, self.rows.most(), self.width, self.taps],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = GUESS * 0.25,
    order = Order::Fixed,
    accepts = conv_accepts,
    emits = conv_emits,
    needs = needs(Backend::Cuda, 3584, TCONV_THREADS),
    source = conv_source(),
    launches = conv_launches,
    commit = conv_commit,
    no_spare,
    pdl,
)]
struct CudaTreeConv {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    fast_math: bool,
    early: bool,
    keeping: Keeping,
    bf16_mask: u32,
}

fn conv_accepts(k: &CudaTreeConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match((k.bf16_mask & 1) != 0, form),
        1 => io_match(((k.bf16_mask >> 1) & 1) != 0, form),
        2..=4 => form.name() == "u32",
        5 => form.name() == "f32",
        _ => false,
    }
}

fn conv_emits(k: &CudaTreeConv, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 2) & 1) != 0, form)
}

fn conv_commit(k: &CudaTreeConv) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaTreeConv { keeping, ..*k })
}

fn conv_launches(k: &CudaTreeConv, step: &Step) -> Vec<Launch> {
    let vec4 = k.width.is_multiple_of(4) && k.taps == 4;
    let cols = if vec4 { k.width / 4 } else { k.width };
    let col_blocks = cols.div_ceil(TCONV_THREADS).max(1);
    let r_chunks = if k.keeping == Keeping::Commits || k.seqs >= 4 || k.rows.most() < 4 {
        1
    } else {
        let target = if k.rows.most() >= 32 { 1536 } else { 768 };
        let cap = (target / (k.seqs * col_blocks).max(1)).clamp(1, 16);
        cap.min(k.rows.most()).min(65_535 / k.seqs.max(1)).max(1)
    };
    let store_flags = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.fast_math) << 1)
        | (usize::from(k.keeping == Keeping::Commits) << 2)
        | (usize::from(k.early) << 3)
        | (usize::from(vec4) << 4)
        | ((k.bf16_mask as usize) << 8)
        | (r_chunks << 16);
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.width),
        Arg::count(k.taps),
        Arg::count(store_flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: col_blocks,
            down: (k.seqs * r_chunks).clamp(1, 65_535),
            threads: TCONV_THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sp = match_conv(tree, at, false)?;
    let tune = TreeConvTune::at(
        &tree.knobs,
        Target {
            rows: sp.rows.most() as u64,
            chip: &tree.chip,
        },
    );
    let early = matches!(sp.reads.get(1), Some(&Read::Node(w)) if tree.weighed(w));
    let kernel = CudaTreeConv {
        seqs: sp.seqs,
        rows: sp.rows,
        width: sp.width,
        taps: sp.taps,
        fast_math: sp.fast_math && tune.fast_math() != 0,
        early,
        keeping: sp.keeping,
        bf16_mask: sp.bf16_mask,
    };
    Some(vec![Draft::new(
        kernel,
        sp.reads,
        sp.rows.most() * sp.width,
    )])
}

cuda_rule!("cuda_tree_conv_rows", propose);
