//! CUDA fused packed E4M3 + BF16-scale slice and RMSNorm rule.

use crate::rope_tail::lead_extent;
use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term,
    Tree, load_key, plan_target,
};

const FP8_ROW_RMS_SRC: &str = include_str!("fp8_row_rms.cu");
const THREADS: usize = 256;

const F_W_BF16: u32 = 1 << 0;
const F_OUT_BF16: u32 = 1 << 1;
const F_W_PER_HEAD: u32 = 1 << 2;

tessera_device::device_module!(fp8_row_rms_mod = Cuda("fp8_row_rms.cu", FP8_ROW_RMS_SRC));

fn form_bf16(tree: &Tree, id: T) -> Option<bool> {
    let form = tree.node(id).form;
    plain_io(form).then(|| form.name() == "bf16")
}

fn pack_flags<const N: usize>(bits: [bool; N]) -> u32 {
    bits.into_iter()
        .enumerate()
        .fold(0u32, |acc, (i, on)| acc | (u32::from(on) << i))
}

fn pick_source(text: &'static str, fast: bool, entries: [&'static str; 2]) -> Source {
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: entries[usize::from(!fast)],
    }
}

fn shape_matches(shape: &[usize], want: &[usize]) -> bool {
    shape
        .iter()
        .copied()
        .skip_while(|&d| d == 1)
        .eq(want.iter().copied())
}

tessera_lower::knob_table! {
    kernel "cuda_fp8_row_rms" as Fp8RowRmsTune;
    enabled = 1, knob 0..=1;
}

fn fp8_row_dim(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "fp8_row4_bf16" | "fp8_row64_bf16" | "fp8_row96_bf16" | "fp8_row128_bf16" => {
            Some(form.block())
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fp8_row_rms",
    sizes = [self.rows.most(), self.heads, self.head_dim],
    work = self.rows.most() * self.heads * self.head_dim,
    guess = GUESS * 0.05,
    accepts = rms_accepts,
    emits = rms_emits,
    needs = needs(Backend::Cuda, 0, THREADS),
    order = Order::PerConfig,
    source = pick_source(
        fp8_row_rms_mod(),
        self.fast(),
        ["tessera_fp8_row96_rms", "tessera_fp8_row_rms_generic"],
    ),
    launches = rms_launches,
    load = rms_load,
    load_key = load_key((
        self.rows,
        self.heads,
        self.head_dim,
        self.total_heads,
        self.head_off,
        self.row_elem_off,
        self.flags,
        self.in_form.name(),
    )),
    pdl,
)]
struct Fp8RowRms {
    rows: Extent,
    heads: usize,
    head_dim: usize,
    total_heads: usize,
    head_off: usize,
    row_elem_off: usize,
    eps: f32,
    flags: u32,
    in_form: &'static dyn Stored,
}

impl Fp8RowRms {
    fn has(&self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }

    fn fast(&self) -> bool {
        self.head_dim == 96
    }
}

fn rms_accepts(k: &Fp8RowRms, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.in_form.name(),
        1 => io_match(k.has(F_W_BF16), form),
        _ => false,
    }
}

fn rms_emits(k: &Fp8RowRms, form: &dyn Stored) -> bool {
    io_match(k.has(F_OUT_BF16), form)
}

fn rms_launches(k: &Fp8RowRms, step: &Step) -> Vec<Launch> {
    let input = if k.row_elem_off == 0 {
        step.read(0)
    } else {
        Arg::at(step.reads[0], k.row_elem_off)
    };
    let args = vec![
        input,
        step.read(1),
        step.out(),
        Arg::value(&k.eps),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::count(k.head_dim),
        Arg::count(k.total_heads),
        Arg::count(k.head_off),
        Arg::count(k.flags as usize),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.rows.most().max(1), 1), THREADS),
    }]
}

fn rms_load(k: &Fp8RowRms, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let wb = if k.has(F_W_BF16) { 2usize } else { 4 };
    let ob = if k.has(F_OUT_BF16) { 2usize } else { 4 };
    let in_bytes = rows * k.heads * (k.head_dim + 2);
    let w_elems = if k.has(F_W_PER_HEAD) {
        k.heads * k.head_dim
    } else {
        k.head_dim
    };
    let out_bytes = rows * k.heads * k.head_dim * ob;
    Some(Load {
        threads: rows * THREADS,
        group: THREADS,
        trips: k.heads.div_ceil(if k.fast() { 16 } else { 8 }) as f64,
        reads: vec![in_bytes as f64, (w_elems * wb) as f64],
        written: out_bytes as f64,
        flight: THREADS as f64,
        ..Load::default()
    })
}

/// Peels an axis-0 slice, even when shared across layers.
fn peel_axis0(tree: &Tree, t: T) -> Option<(T, usize)> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis: 0, start, .. })) = &n.term else {
        return None;
    };
    let st = usize::try_from(tree.eval(start)?).ok()?;
    let inner = n.args[0];
    let in_sh = &tree.node(inner).shape;
    if in_sh.len() != n.shape.len() || in_sh[1..] != n.shape[1..] || st + n.shape[0] > in_sh[0] {
        return None;
    }
    let rest: usize = n.shape[1..].iter().product();
    Some((inner, st * rest))
}

fn match_packed_src(
    tree: &Tree,
    rms_in: T,
    row_cnt: usize,
    heads: usize,
    head_dim: usize,
) -> Option<(T, usize, usize, usize, &'static dyn Stored)> {
    let cur = tree.strip_reshapes(rms_in);
    let (mut src, head_off, total_heads) = if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(cur).term
        && *axis as usize + 1 == tree.node(cur).shape.len()
    {
        let start_elem = usize::try_from(tree.eval(start)?).ok()?;
        let base = tree.node(cur).args[0];
        let total_cols = *tree.node(base).shape.last()?;
        if !start_elem.is_multiple_of(head_dim)
            || !total_cols.is_multiple_of(head_dim)
            || start_elem + heads * head_dim > total_cols
            || tree.elements(base) != row_cnt * total_cols
        {
            return None;
        }
        (base, start_elem / head_dim, total_cols / head_dim)
    } else {
        if tree.elements(cur) != row_cnt * heads * head_dim {
            return None;
        }
        (cur, 0, heads)
    };
    let mut row_elem_off = 0usize;
    if let Some((inner, off)) = peel_axis0(tree, src)
        && off.is_multiple_of(head_dim)
    {
        (src, row_elem_off) = (inner, off);
    }
    let in_form = tree.node(src).form;
    (fp8_row_dim(in_form) == Some(head_dim)).then_some((
        src,
        head_off,
        total_heads,
        row_elem_off,
        in_form,
    ))
}

fn match_root_rms(tree: &Tree, at: T, want: &[usize]) -> Option<(T, T, f32)> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Mul) || end.args.len() != 2 {
        return None;
    }
    for (rms_id, w_id) in [(end.args[0], end.args[1]), (end.args[1], end.args[0])] {
        if tree.root(rms_id) {
            continue;
        }
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if eps.is_finite() && eps >= 0.0 && shape_matches(&tree.node(w_id).shape, want) {
            return Some((tree.node(rms_id).args[0], w_id, eps));
        }
    }
    None
}

fn check_fp8_rms(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Mul) || end.args.len() != 2 {
        return None;
    }
    let out_form = writable(end.form);
    if !plain_io(out_form) {
        return None;
    }
    let out_bf = out_form.name() == "bf16";
    let rank = end.shape.len();
    if rank < 2 {
        return None;
    }
    let head_dim = end.shape[rank - 1];
    if head_dim == 0 {
        return None;
    }
    let (rows, heads, w_per_head, rms_in, w_id, eps) = if rank >= 3
        && let Some((r_in, w, eps)) = match_root_rms(tree, at, &[end.shape[rank - 2], head_dim])
    {
        let rows = lead_extent(&end.extents[..rank - 2])?;
        (rows, end.shape[rank - 2], true, r_in, w, eps)
    } else if let Some((r_in, w, eps)) = match_root_rms(tree, at, &[head_dim]) {
        let (rows, heads) = if rank >= 3 {
            (lead_extent(&end.extents[..rank - 2])?, end.shape[rank - 2])
        } else {
            (lead_extent(&end.extents[..1])?, 1)
        };
        (rows, heads, false, r_in, w, eps)
    } else {
        return None;
    };
    let row_cnt = rows.most();
    if row_cnt == 0
        || heads == 0
        || row_cnt > i32::MAX as usize
        || u32::try_from(heads).is_err()
        || u32::try_from(head_dim).is_err()
    {
        return None;
    }
    let w_shape = &tree.node(w_id).shape;
    if (w_per_head && !shape_matches(w_shape, &[heads, head_dim]))
        || (!w_per_head && !shape_matches(w_shape, &[head_dim]))
    {
        return None;
    }
    let tune = Fp8RowRmsTune::at(&tree.knobs, plan_target(tree, row_cnt));
    if tune.enabled() == 0 {
        return None;
    }
    let w_bf = form_bf16(tree, w_id)?;
    let (src, head_off, total_heads, row_elem_off, in_form) =
        match_packed_src(tree, rms_in, row_cnt, heads, head_dim)?;
    let flags = pack_flags([w_bf, out_bf, w_per_head]);
    let kernel = Fp8RowRms {
        rows,
        heads,
        head_dim,
        total_heads,
        head_off,
        row_elem_off,
        eps,
        flags,
        in_form,
    };
    let reads = vec![Read::Node(src), Read::Node(w_id)];
    Some(Ok(vec![Draft::new(
        kernel,
        reads,
        row_cnt * heads * head_dim,
    )]))
}

cuda_rule!("cuda_fp8_row_rms", check = check_fp8_rms);
