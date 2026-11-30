//! Vectorized CUDA ragged causal convolution span rule.

use crate::conv::match_site;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, load_key,
};

const KERNEL: &str = include_str!("cuda_conv.cu");
const SPAN_ROWS: usize = 32;
const MAX_HIST: usize = 16;
const THREADS: usize = 128;
const RTILE: usize = 16;
const SMEM: usize = 1220;

tessera_device::device_module!(pub cuda_conv_source = Cuda("cuda_conv.kernel", KERNEL));

fn out_entry(bf16: bool, dynamic: bool) -> &'static str {
    match (bf16, dynamic) {
        (false, false) => "cuda_conv_span_f32_s",
        (true, false) => "cuda_conv_span_bf16_s",
        (false, true) => "cuda_conv_span_f32_d",
        (true, true) => "cuda_conv_span_bf16_d",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed("conv_span_cuda"),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        usize::from(self.dynamic),
        usize::from(self.post),
    ],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = conv_needs(),
    accepts = conv_accepts,
    emits = f32_only,
    source = Source::cuda(cuda_conv_source(), out_entry(self.w_form.name() == "bf16", self.dynamic)),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.dynamic,
        self.post,
        self.w_form.name(),
    )),
    commit = conv_commit,
)]
struct CudaConvSpan {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    dynamic: bool,
    post: u8,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
}

fn conv_needs() -> Needs {
    needs(Backend::Cuda, SMEM, THREADS)
}

fn conv_accepts(k: &CudaConvSpan, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn conv_commit(k: &CudaConvSpan) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaConvSpan { keeping, ..*k })
}

fn conv_load(k: &CudaConvSpan, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let c_blocks = k.width.div_ceil(THREADS * 4);
    let groups = rows.div_ceil(RTILE) * c_blocks;
    let row_bytes = (4 * rows * k.width) as f64;
    let w_elems = if k.dynamic {
        rows * k.width * k.taps
    } else {
        k.width * k.taps
    };
    let mut reads = vec![row_bytes, k.w_form.bytes(w_elems) as f64];
    if k.post == 2 {
        reads.push(row_bytes);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: RTILE as f64,
        reads,
        written: row_bytes,
        flight: 1024.0,
        group_bytes: SMEM as f64,
        ..Load::default()
    })
}

fn conv_launches(k: &CudaConvSpan, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let res = if k.post == 2 {
        step.read(4)
    } else {
        step.read(0)
    };
    let state = step.read(step.reads.len() - 1);
    let c_blocks = k.width.div_ceil(THREADS * 4);
    let mut base = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        res,
        state,
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::size(rows),
        Arg::count(k.seqs),
        Arg::count(k.width),
        Arg::count(k.taps),
        Arg::count(k.dilation),
        Arg::count(usize::from(k.post)),
    ];
    let mut state_args = base.clone();
    base.push(Arg::count(0));
    state_args.push(Arg::count(1));
    let out_launch = Launch {
        args: base,
        shape: Shape::Grid {
            across: rows.most().div_ceil(RTILE) * c_blocks,
            down: 1,
            threads: THREADS,
        },
    };
    let state_launch = Launch {
        args: state_args,
        shape: Shape::Grid {
            across: k.seqs * c_blocks,
            down: 1,
            threads: THREADS,
        },
    };
    if k.keeping == Keeping::Commits {
        return vec![state_launch];
    }
    vec![out_launch, state_launch]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = node.args[..] else {
        return None;
    };
    let rows = tree.node(x).extents[0];
    if rows.most() < SPAN_ROWS {
        return None;
    }
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let w_form = plain(tree.node(w).form);
    if !matches!(w_form.name(), "f32" | "bf16") {
        return None;
    }
    let width = *node.shape.last()?;
    if !width.is_multiple_of(4) {
        return None;
    }
    let taps = *tree.node(w).shape.last()?;
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)? * dilation;
    if hist == 0 || hist > MAX_HIST || taps > MAX_HIST {
        return None;
    }
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let dynamic = tree.node(w).shape.len() > 2;
    let mut reads = vec![
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(res) = site.res {
        reads.push(Read::Node(res));
    }
    reads.push(Read::Kept(idx));
    let k = CudaConvSpan {
        seqs,
        rows,
        width,
        taps,
        dilation,
        dynamic,
        post: site.post,
        scale: site.scale,
        keeping: tree.keeping(),
        w_form,
    };
    Some(vec![Draft::new(k, reads, rows.most() * width)])
}

cuda_rule!("conv_span_cuda", propose);
