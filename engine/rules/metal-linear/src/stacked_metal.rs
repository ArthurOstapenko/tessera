//! Native Metal decode and simdgroup_matrix prefill kernels for stacked matmuls.

use tessera_graph::{Op, Order, View};
use tessera_linear::blocks;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::names;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
    plan_target,
};

const LACKS: &[Backend] = Backend::Metal.others();
const I8_MAX_K: usize = (i32::MAX as usize) / (127 * 127);

fn act_fmt(form: &dyn Stored) -> Option<usize> {
    tessera_lower::form::metal_code(form, false)
}

fn weight_fmt(form: &dyn Stored) -> Option<usize> {
    tessera_lower::form::metal_code(form, true)
}

/// Metal stacked kernel entry and tile shape.
#[derive(Clone, Copy)]
pub struct Entry {
    /// Metal kernel function name.
    pub name: &'static str,
    /// Threadgroup thread count.
    pub threads: usize,
    /// Threadgroup memory bytes.
    pub smem: usize,
    /// Tile row count.
    pub tile_m: usize,
    /// Tile column count.
    pub tile_n: usize,
    /// Whether simdgroup matrix tiles are needed.
    pub tile: bool,
}

impl Entry {
    /// Device needs for a Metal stacked kernel entry.
    pub fn needs(self, tensor: bool) -> Needs {
        Needs {
            tile: self.tile,
            msl_bfloat: tensor,
            tensor_ops: tensor,
            ..Needs::metal(self.threads, self.smem)
        }
    }

    /// Modeled tensor FLOPs per thread per K-step.
    pub fn tensor_flops(self, k_step: usize, slow_f32: bool) -> f64 {
        let flops = (2 * self.tile_m * self.tile_n * k_step / self.threads) as f64;
        if slow_f32 { 1.44 * flops } else { flops }
    }

    /// Builds a launch for a Metal stacked matmul step.
    pub fn launch(
        self,
        step: &Step,
        dims: [usize; 7],
        flags: usize,
        strides: ([usize; 2], [usize; 2]),
        splits: usize,
    ) -> Launch {
        let [batches, rows, n, k, block, first, stride_step] = dims;
        let mut args = vec![step.read(0), step.read(1), step.out()];
        args.extend([batches, rows, n, k, block, first, stride_step, flags].map(Arg::count));
        args.extend(strides.0.into_iter().chain(strides.1).map(Arg::count));
        let grid = (
            n.div_ceil(self.tile_n),
            batches * rows.div_ceil(self.tile_m) * splits,
        );
        Launch {
            args,
            shape: Shape::grid(grid, self.threads),
        }
    }
}

macro_rules! st_row {
    ($p:literal) => {
        names!([$p] "_f32" "_bf16" "_f16" "_fp8")
    };
}

const ENTRIES: [[&str; 4]; 6] = [
    st_row!("st_dec_nt"),
    st_row!("st_dec_t"),
    st_row!("st_pf16_nt"),
    st_row!("st_pf16_t"),
    st_row!("st_pf32_nt"),
    st_row!("st_pf32_t"),
];

fn pick_entry(k: &MetalStacked) -> Entry {
    let sw = usize::from(k.swapped);
    if k.tensor {
        return Entry {
            name: ["st_tx_nt_bf16", "st_tx_t_bf16"][sw],
            threads: 128,
            smem: 0,
            tile_m: 64,
            tile_n: 64,
            tile: false,
        };
    }
    let fi = weight_fmt(k.w_form).expect("verified weight form");
    if k.rows <= 4 {
        return Entry {
            name: ENTRIES[sw][fi],
            threads: 128,
            smem: if k.swapped { 2_048 } else { 0 },
            tile_m: k.rows,
            tile_n: if k.swapped { 256 } else { 8 },
            tile: false,
        };
    }
    let big = k.rows > 16;
    let family = if big { 4 } else { 2 } + sw;
    Entry {
        name: ENTRIES[family][fi],
        threads: if big { 256 } else { 128 },
        smem: if big { 13_824 } else { 6_912 },
        tile_m: if big { 32 } else { 16 },
        tile_n: if big { 64 } else { 32 },
        tile: true,
    }
}

/// Native Metal decode and MMA kernel for stacked matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.swapped { "stacked_metal_t" } else { "stacked_metal" }),
    order = Order::PerConfig,
    sizes = [
        self.batches, self.rows, self.n, self.k, self.x_stride[0], self.x_stride[1],
        self.o_stride[0], self.o_stride[1], usize::from(self.tensor) + 1,
    ],
    work = self.batches * self.rows * self.n * self.k,
    needs = metal_needs(self),
    accepts = metal_accepts,
    emits = metal_emits,
    source = metal_source(self),
    launches = metal_launches,
    load = metal_load,
    unproven,
)]
struct MetalStacked {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    swapped: bool,
    tensor: bool,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn metal_needs(k: &MetalStacked) -> Needs {
    pick_entry(k).needs(k.tensor)
}

fn metal_accepts(k: &MetalStacked, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.x_form.name(),
        1 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn metal_emits(k: &MetalStacked, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn metal_source(k: &MetalStacked) -> Source {
    let e = pick_entry(k);
    let src = if k.tensor {
        tessera_lower::metal_source!(concat!(
            include_str!("metal4.metal"),
            include_str!("mma.metal"),
            include_str!("stacked_metal.metal")
        ))
    } else {
        tessera_lower::metal_source!(concat!(
            include_str!("mma.metal"),
            include_str!("stacked_metal.metal")
        ))
    };
    Source::metal(src, e.name)
}

fn metal_load(k: &MetalStacked, _: usize) -> Option<Load> {
    let e = pick_entry(k);
    let r_tiles = k.rows.div_ceil(e.tile_m);
    let n_tiles = k.n.div_ceil(e.tile_n);
    let groups = k.batches * r_tiles * n_tiles;
    let mut load = Load {
        threads: groups * e.threads,
        group: e.threads,
        trips: k.k.div_ceil(if k.tensor { 64 } else { 32 }) as f64,
        reads: vec![
            k.x_form.bytes(k.batches * k.rows * k.k) as f64,
            k.w_form.bytes(k.batches * k.n * k.k) as f64,
        ],
        written: k.out_form.bytes(k.batches * k.rows * k.n) as f64,
        flight: 512.0,
        group_bytes: e.smem as f64,
        ..Load::default()
    };
    if k.tensor {
        load.trip.tensor_flops = e.tensor_flops(64, k.x_form.name() == "f32");
    } else if e.tile {
        load.trip.tile_flops = (2 * e.tile_m * e.tile_n * 32 / e.threads) as f64;
        load.trip.shared = (2 * (e.tile_m + e.tile_n) * 32 / e.threads) as f64;
    }
    Some(load)
}

fn metal_launches(k: &MetalStacked, step: &Step) -> Vec<Launch> {
    let flags = act_fmt(k.x_form).expect("verified x_form")
        | (act_fmt(k.out_form).expect("verified out_form") << 2);
    let dims = [k.batches, k.rows, k.n, k.k, k.block, k.first, k.step];
    vec![pick_entry(k).launch(step, dims, flags, (k.x_stride, k.o_stride), 1)]
}

/// Peels input swap permute and optional leading last-axis slice.
fn peel_input(tree: &Tree, x: T, batches: usize, rows: usize, k: usize) -> (T, [usize; 2]) {
    let is_swap = |t: T| matches!(&tree.node(t).term, Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2]);
    if !is_swap(x) || tree.root(x) || act_fmt(tree.node(tree.node(x).args[0]).form).is_none() {
        return (x, [rows * k, k]);
    }
    let inner = tree.node(x).args[0];
    let slice_zero = matches!(
        &tree.node(inner).term,
        Term::Op(Op::View(View::Slice { axis: 2, start, .. }))
            if start.value(&tree.g.dims, &|d| tree.size(d)) == Some(0)
    );
    if slice_zero && !tree.root(inner) {
        let base = tree.node(inner).args[0];
        let base_node = tree.node(base);
        if let &[r, b, fk] = base_node.shape.as_slice()
            && (r, b) == (rows, batches)
            && act_fmt(base_node.form).is_some()
            && !matches!(base_node.term, Term::Op(Op::Attend(_)))
        {
            return (base, [fk, batches * fk]);
        }
    }
    (inner, [k, batches * k])
}

/// Returns whether opt-in `stacked_i8_metal` claims this site.
pub fn stacked_i8_active(
    tree: &Tree,
    mm_t: T,
    dims: [usize; 7],
    swapped: bool,
    strides: ([usize; 2], [usize; 2]),
    forms: [&'static dyn Stored; 3],
) -> bool {
    let ([batches, rows, n, k, br, bf, bw], [xf, lf, of]) = (dims, forms);
    let mx = lf.name() == "mxfp8";
    let w_ok = (mx && bf == 0 && br == n && bw == k) || (!mx && plain(lf).name() == "bf16");
    let ok = tree.tensor_ops
        && tree.compute_at(mm_t) == Compute::Bf16
        && !swapped
        && k.is_multiple_of(32)
        && k <= I8_MAX_K
        && of.name() == "f32"
        && matches!(xf.name(), "f32" | "bf16")
        && w_ok;
    if !ok {
        return false;
    }
    let tgt = plan_target(tree, rows);
    let kget = |nm, def| tree.knobs.at("stacked_i8_metal", nm, &tgt).unwrap_or(def);
    if kget("a8", 0) == 0 || rows < kget("a8_min_rows", 128) {
        return false;
    }
    let (tm, tn) = match kget("a8_tile", 0) {
        1 => (64usize, 128usize),
        2 => (128, 128),
        _ => (64, 64),
    };
    let u32_ok = [
        batches.saturating_mul(rows),
        batches.saturating_mul(n),
        br.saturating_mul(bw),
        strides.0[0],
        strides.0[1],
        strides.1[0],
        strides.1[1],
    ]
    .into_iter()
    .all(|v| u32::try_from(v).is_ok());
    u32_ok
        && i32::try_from(tm.max(tn).saturating_mul(k)).is_ok()
        && i32::try_from(tm.saturating_mul(strides.1[1])).is_ok()
}

/// Matched stacked site: `([mm_t, x, leaf], dims, swapped, strides)`.
pub type StackedRaw = ([T; 3], [usize; 7], bool, ([usize; 2], [usize; 2]));

/// Matches a stacked matmul with optional output swap permute.
pub fn match_stacked_raw(tree: &Tree, at: T) -> Option<StackedRaw> {
    let outer = tree.node(at);
    let (mm_t, node, out_swap) = match &outer.term {
        Term::Op(Op::View(View::Permute(p))) if p[..] == [1, 0, 2] => {
            let inner = outer.args[0];
            if tree.root(inner) || tree.node(inner).term != Term::Op(Op::Matmul) {
                return None;
            }
            (inner, tree.node(inner), true)
        }
        Term::Op(Op::Matmul) => (at, outer, false),
        _ => return None,
    };
    let (x, w) = (node.args[0], node.args[1]);
    let b = blocks(tree, w)?;
    let (&[batches, n, k], xs) = (&tree.node(w).shape[..], &tree.node(x).shape[..]) else {
        return None;
    };
    if xs.len() != 3 || xs[0] != batches || xs[2] != k || [batches, xs[1], n, k].contains(&0) {
        return None;
    }
    let rows = xs[1];
    let (x, x_stride) = peel_input(tree, x, batches, rows, k);
    let o_stride = if out_swap {
        [n, batches * n]
    } else {
        [rows * n, n]
    };
    let dims = [batches, rows, n, k, b.rows, b.first, b.width];
    Some(([mm_t, x, b.leaf], dims, b.swapped, (x_stride, o_stride)))
}

/// Proposes a Metal draft when the stacked site fits.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let ([mm_t, x, b_leaf], dims, swapped, (x_stride, o_stride)) = match_stacked_raw(tree, at)?;
    let [batches, rows, n, k, b_rows, b_first, b_width] = dims;
    let x_form = plain(tree.node(x).form);
    let leaf_form = tree.node(b_leaf).form;
    let w_form = plain(leaf_form);
    let out_form = writable(tree.node(at).form);
    if act_fmt(x_form).is_none() || weight_fmt(w_form).is_none() || act_fmt(out_form).is_none() {
        return None;
    }
    let forms = [x_form, leaf_form, out_form];
    if stacked_i8_active(tree, mm_t, dims, swapped, (x_stride, o_stride), forms) {
        return None;
    }
    let kernel = MetalStacked {
        batches,
        rows,
        n,
        k,
        block: b_rows * b_width,
        first: b_first * b_width,
        step: b_width,
        x_stride,
        o_stride,
        swapped,
        tensor: false,
        x_form,
        w_form,
        out_form,
    };
    let out_len = tree.elements(at);
    let mut drafts = vec![Draft::new(kernel, [x, b_leaf], out_len).choice(0)];
    let tx_ok = tree.compute_at(mm_t) == Compute::Bf16
        && rows >= 64
        && n >= 16
        && k >= 32
        && k.is_multiple_of(8)
        && x_form.name() == F32_FORM.name()
        && w_form.name() == BF16_FORM.name()
        && out_form.name() == F32_FORM.name()
        && i32::try_from(64usize.saturating_mul(x_stride[1])).is_ok()
        && i32::try_from(k.max(64).saturating_mul(b_width)).is_ok()
        && i32::try_from(64usize.saturating_mul(o_stride[1])).is_ok();
    if tx_ok {
        let tx = MetalStacked {
            tensor: true,
            ..kernel
        };
        drafts.push(Draft::new(tx, [x, b_leaf], out_len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("stacked_metal", propose, lacks = LACKS);
