//! Stacked trellis matmul with rotations and strided I/O.

use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
use tessera_graph::{Op, Order, View};
use tessera_linear::io::{BLOCK, THREADS, pick_divisor};
use tessera_linear::trellis_form::{is_k2_form, is_q7x};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Rotated;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};
use tessera_mem::trellis::{MUL1_F16_BOOK, Q7X_BOOK, parse_form_any};

const KERNEL: &str = include_str!("stacked_trellis.cu");

tessera_device::device_module!(
    sttr_source,
    sttr_source_with = Cuda("stacked_trellis.cu", KERNEL)
);

tessera_lower::knob_table! {
    kernel "cuda_stacked_trellis" as SttrTune;
    enabled = 1, knob 0..=1;
    prefill_fp8 = 0, knob 0..=1;
    prefill_fp8_min_rows = 2048, knob 128..=16384;
    splits, knob 1..=16, unset;
    tile_rows, knob 8..=32, unset;
    tile8_max_rows = 8, knob 1..=32;
    tile16_max_rows = 16, knob 1..=64;
    split_max_rows = 32, knob 0..=256;
    target_small = 256, knob 32..=1024;
    target_mid = 128, knob 32..=1024;
    split_cap = 8, knob 1..=16;
    min_blocks, knob 1..=8, unset;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.turned {
        "ds41_stacked_trellis_turned"
    } else {
        "ds41_stacked_trellis"
    }),
    sizes = [
        self.batches, self.rows, self.n, self.k,
        self.x_stride[0], self.x_stride[1], self.o_stride[0], self.o_stride[1],
    ],
    work = self.len * self.k,
    accepts = sttr_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = sttr_needs(self),
    order = Order::PerConfig,
    source = sttr_source_for(self),
    launches = sttr_launches,
    load = sttr_load,
    load_key = load_key((
        (self.len, self.batches, self.rows, self.n, self.k, self.total_n),
        (self.block_rows, self.first_row, self.x_stride, self.o_stride),
        (self.ks, self.tile, self.k2, self.book, self.turned, self.min_blocks, self.early),
        (self.x_bf16, self.y_bf16, self.form.name()),
    )),
    unproven,
    pdl,
)]
pub(crate) struct StackedTrellis {
    pub(crate) len: usize,
    pub(crate) batches: usize,
    pub(crate) rows: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) total_n: usize,
    pub(crate) block_rows: usize,
    pub(crate) first_row: usize,
    pub(crate) x_stride: [usize; 2],
    pub(crate) o_stride: [usize; 2],
    pub(crate) ks: usize,
    pub(crate) tile: usize,
    pub(crate) k2: u32,
    pub(crate) book: u32,
    pub(crate) turned: bool,
    pub(crate) early: bool,
    pub(crate) min_blocks: Option<u32>,
    pub(crate) x_bf16: bool,
    pub(crate) y_bf16: bool,
    pub(crate) form: &'static dyn Stored,
}

impl StackedTrellis {
    fn nt(&self) -> usize {
        self.tile / 8
    }

    fn blk_words(&self) -> usize {
        if self.book == Q7X_BOOK {
            128 * self.k2 as usize
        } else {
            256 * self.k2 as usize
        }
    }

    fn use_db(&self) -> bool {
        self.tile <= 16
            && self.book != MUL1_F16_BOOK
            && (self.book == Q7X_BOOK || matches!(self.k2, 3..=8))
    }

    fn smem_bytes(&self) -> usize {
        let w_words = if self.use_db() {
            2 * self.blk_words()
        } else {
            self.blk_words()
        };
        let k_bytes = (2048 + w_words) * 4;
        let out_bytes = self.tile * BLOCK * 4;
        k_bytes.max(out_bytes) + 4
    }

    fn default_blk(&self) -> usize {
        match self.nt() {
            1 => {
                if self.book == MUL1_F16_BOOK && self.k2 >= 10 {
                    2
                } else {
                    3
                }
            }
            _ => 2,
        }
    }
}

fn sttr_accepts(k: &StackedTrellis, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        2 | 3 if k.turned => form.name() == "f32",
        _ => false,
    }
}

fn sttr_needs(k: &StackedTrellis) -> Needs {
    Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, k.smem_bytes(), THREADS)
    }
}

fn sttr_source_for(k: &StackedTrellis) -> Source {
    let entry = match (k.nt(), k.ks > 1) {
        (1, false) => "ds41_sttr_t1",
        (1, true) => "ds41_sttr_t1s",
        (2, false) => "ds41_sttr_t2",
        (2, true) => "ds41_sttr_t2s",
        (_, false) => "ds41_sttr_t4",
        (_, true) => "ds41_sttr_t4s",
    };
    let blk = k.min_blocks.map_or(k.default_blk(), |v| v as usize);
    let extra = [
        ("STTR_K2", k.k2 as usize),
        ("STTR_BOOK", k.book as usize),
        ("STTR_NT", k.nt()),
        ("STTR_TURNED", usize::from(k.turned)),
        ("STTR_SPLIT", usize::from(k.ks > 1)),
        ("STTR_DB", usize::from(k.use_db())),
        ("STTR_BLK", blk),
        ("STTR_EARLY_PDL", usize::from(k.early)),
    ];
    sttr_source_with(entry, io_defs(extra, k.x_bf16, k.y_bf16, false))
}

fn sttr_load(k: &StackedTrellis, _: usize) -> Option<Load> {
    let elem = |bf16| if bf16 { 2 } else { 4 };
    let rtiles = k.rows.div_ceil(k.tile);
    let groups = k.batches * (k.n / BLOCK) * k.ks * rtiles;
    let w_bytes = k.form.bytes(k.batches * rtiles * k.n * k.k) as f64;
    let x_bytes = (elem(k.x_bf16) * k.batches * k.rows * k.k) as f64;
    let mut reads = vec![w_bytes, x_bytes];
    if k.turned {
        reads.push((4 * k.k) as f64);
        reads.push((4 * k.batches * k.n) as f64);
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK / k.ks) as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: (elem(k.y_bf16) * k.ks * k.len) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn sttr_launches(k: &StackedTrellis, step: &Step) -> Vec<Launch> {
    let ([xb, xr], [ob, or]) = (k.x_stride, k.o_stride);
    let suh = if k.turned { step.read(2) } else { step.read(0) };
    let svh = if k.turned { step.read(3) } else { step.read(0) };
    let (part, cnt) = if k.ks > 1 {
        (step.out_at(1), step.out_at(2))
    } else {
        (step.out(), step.out())
    };
    let dims = [
        k.batches,
        k.rows,
        k.n,
        k.k,
        k.total_n,
        k.block_rows,
        k.first_row,
        xb,
        xr,
        ob,
        or,
        k.ks,
    ];
    let mut args = vec![step.read(0), step.read(1), suh, svh, step.out()];
    args.extend(dims.map(Arg::count));
    args.extend([part, cnt]);
    let shape = Shape::grid(
        (k.batches * (k.n / BLOCK) * k.ks, k.rows.div_ceil(k.tile)),
        THREADS,
    );
    vec![Launch { args, shape }]
}

fn peel_svh(
    tree: &Tree,
    mut t: T,
    batches: usize,
    block_rows: usize,
    first_row: usize,
    n: usize,
    sliced: bool,
) -> Option<T> {
    if let Term::Op(Op::View(View::Expand { axis: 1, .. })) = &tree.node(t).term {
        t = tree.node(t).args[0];
    }
    if sliced {
        let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &tree.node(t).term else {
            return None;
        };
        let s = start.value(&tree.g.dims, &|d| tree.size(d))? as usize;
        if s != first_row || tree.node(t).shape.as_slice() != [batches, 1, n] {
            return None;
        }
        t = tree.node(t).args[0];
    }
    if !matches!(&tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    if tree.node(t).shape.as_slice() != [batches, 1, block_rows] {
        return None;
    }
    let leaf = tree.node(t).args[0];
    (tree.leaf(leaf)
        && tree.node(leaf).form.name() == "f32"
        && tree.elements(leaf) == batches * block_rows)
        .then_some(leaf)
}

fn pick_ks(batches: usize, rows: usize, n: usize, k: usize, tile: usize, tune: &SttrTune) -> usize {
    let ibs = k / BLOCK;
    if let Some(want) = tune.splits() {
        if want <= 16 && ibs.is_multiple_of(want) {
            return want;
        }
        return 1;
    }
    if rows > tune.split_max_rows() || ibs <= 1 {
        return 1;
    }
    let base = batches * (n / BLOCK) * rows.div_ceil(tile);
    let target = if rows <= 8 {
        tune.target_small()
    } else {
        tune.target_mid()
    };
    if base >= target {
        return 1;
    }
    let cap = tune.split_cap().min(ibs);
    let want = target.div_ceil(base).clamp(1, cap);
    pick_divisor(ibs, want, cap)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let outer = tree.node(at);
    let (inner_t, out_swap) = if matches!(&outer.term, Term::Op(Op::View(View::Permute(o))) if o == &[1, 0, 2])
    {
        let inner = outer.args[0];
        if tree.root(inner) {
            return None;
        }
        (inner, true)
    } else {
        (at, false)
    };
    let inner = tree.node(inner_t);
    let (x, mut w, turn, mat_t) = match tree.site::<Rotated>(inner_t) {
        Some(r) if r.block as usize == BLOCK => {
            let mm = tree.node(inner.args[0]).args[0];
            (r.x, r.w, Some([r.suh, r.svh]), mm)
        }
        _ if inner.term == Term::Op(Op::Matmul) => (inner.args[0], inner.args[1], None, inner_t),
        _ => return None,
    };
    let (&[batches, n, k], &[xb, rows, xk]) =
        (tree.node(w).shape.as_slice(), tree.node(x).shape.as_slice())
    else {
        return None;
    };
    if xb != batches
        || xk != k
        || rows == 0
        || n == 0
        || k == 0
        || !n.is_multiple_of(BLOCK)
        || !k.is_multiple_of(BLOCK)
    {
        return None;
    }
    let y_bf16 = form_bf16(outer.form)?;
    form_bf16(inner.form)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let (mut first_row, mut sliced) = (0usize, false);
    if let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &tree.node(w).term {
        first_row = start.value(&tree.g.dims, &|d| tree.size(d))? as usize;
        sliced = true;
        w = tree.node(w).args[0];
    }
    if !first_row.is_multiple_of(BLOCK) {
        return None;
    }
    if !matches!(&tree.node(w).term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let leaf = tree.node(w).args[0];
    let (&[_, block_rows, width], &[total_n, stored_w]) = (
        tree.node(w).shape.as_slice(),
        tree.node(leaf).shape.as_slice(),
    ) else {
        return None;
    };
    if !tree.leaf(leaf)
        || stored_w != width
        || width != k
        || batches * block_rows != total_n
        || !block_rows.is_multiple_of(BLOCK)
    {
        return None;
    }
    let form = tree.node(leaf).form;
    let (k2, book) = parse_form_any(form.name())?;
    if tree.compute_at(mat_t) == Compute::Exact && (is_k2_form(k2, book) || is_q7x(book)) {
        return None;
    }
    let turn_leaves = match turn {
        Some([suh, svh]) => {
            if !tree.leaf(suh) || tree.node(suh).form.name() != "f32" || tree.elements(suh) != k {
                return None;
            }
            let svh_leaf = peel_svh(tree, svh, batches, block_rows, first_row, n, sliced)?;
            Some([suh, svh_leaf])
        }
        None => None,
    };
    let target = plan_target(tree, rows);
    let tune = SttrTune::at(&tree.knobs, target);
    if tune.enabled() == 0 {
        return None;
    }
    let (x, x_stride) = match &tree.node(x).term {
        Term::Op(Op::View(View::Permute(o)))
            if o == &[1, 0, 2]
                && !tree.root(x)
                && tree.node(tree.node(x).args[0]).form == tree.node(x).form =>
        {
            (tree.node(x).args[0], [k, batches * k])
        }
        _ => (x, [rows * k, k]),
    };
    let o_stride = if out_swap {
        [n, batches * n]
    } else {
        [rows * n, n]
    };
    let tile = match tune.tile_rows() {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        Some(_) => return None,
        None if rows <= tune.tile8_max_rows() => 8,
        None if rows <= tune.tile16_max_rows() => 16,
        None => 32,
    };
    let ks = pick_ks(batches, rows, n, k, tile, &tune);
    let len = batches * rows * n;
    let early = tree.weighed(leaf)
        && turn_leaves.is_none_or(|[suh, svh]| tree.weighed(suh) && tree.weighed(svh));
    let kern = StackedTrellis {
        len,
        batches,
        rows,
        n,
        k,
        total_n,
        block_rows,
        first_row,
        x_stride,
        o_stride,
        ks,
        tile,
        k2,
        book,
        turned: turn_leaves.is_some(),
        early,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        x_bf16,
        y_bf16,
        form,
    };
    let mut reads = vec![x, leaf];
    if let Some([suh, svh]) = turn_leaves {
        reads.push(suh);
        reads.push(svh);
    }
    if tune.prefill_fp8() != 0
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        && crate::stacked_trellis_fp8::eligible(
            &kern,
            tree.compute_at(mat_t),
            tune.prefill_fp8_min_rows(),
        )
    {
        return Some(crate::stacked_trellis_fp8::drafts(kern, reads));
    }
    let mut draft = Draft::new(kern, reads, len);
    if ks > 1 {
        draft = draft
            .scratch(ks * len)
            .counters(batches * (n / BLOCK) * rows.div_ceil(tile));
    }
    Some(vec![draft])
}

cuda_rule!("cuda_stacked_trellis", propose);
