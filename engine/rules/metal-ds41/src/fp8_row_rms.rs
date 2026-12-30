//! Metal fused packed E4M3 + BF16-scale slice and RMSNorm rule.

use crate::idx_score_metal::flat_module;
use tessera_composites::rope_tail::lead_extent;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, bf16_flag, writable};
use tessera_lower::module::Module;
use tessera_lower::{
    Arg, Backend, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key, plan_target,
};

const FP8_ROW_RMS_SRC: &str = include_str!("fp8_row_rms.metal");
const LACKS: &[Backend] = Backend::Metal.others();
const THREADS: usize = 256;

const F_W_BF16: u32 = 1 << 0;
const F_OUT_BF16: u32 = 1 << 1;
const F_W_PER_HEAD: u32 = 1 << 2;

static FP8_ROW_RMS_MODULE: Module =
    flat_module("fp8_row_rms.metal", "metal_fp8_row_rms", FP8_ROW_RMS_SRC);

tessera_lower::knob_table! {
    kernel "metal_fp8_row_rms" as Fp8RowRmsTune;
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

fn trim_unit_eq(shape: &[usize], target: &[usize]) -> bool {
    let lead = shape.iter().take_while(|&&d| d == 1).count();
    &shape[lead..] == target
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_fp8_row_rms",
    sizes = [self.rows.most(), self.heads, self.head_dim],
    work = self.rows.most() * self.heads * self.head_dim,
    guess = GUESS * 0.05,
    accepts = self.accepts_input(input, form),
    emits = bf16_flag(form) == Some(self.has_flag(F_OUT_BF16)),
    needs = Needs::metal(THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(FP8_ROW_RMS_MODULE.text(), self.entry_name()),
    launches = MetalFp8RowRms::build_launches,
    load = MetalFp8RowRms::estimate_load,
    load_key = load_key((
        self.rows,
        self.heads,
        self.head_dim,
        self.total_heads,
        self.base_head_off,
        self.flags,
        self.in_form.name(),
    )),
)]
struct MetalFp8RowRms {
    rows: Extent,
    heads: usize,
    head_dim: usize,
    total_heads: usize,
    base_head_off: u64,
    eps: f32,
    flags: u32,
    in_form: &'static dyn Stored,
}

impl MetalFp8RowRms {
    fn has_flag(&self, bit: u32) -> bool {
        (self.flags & bit) != 0
    }

    fn entry_name(&self) -> &'static str {
        if self.head_dim == 96 {
            "metal_fp8_row96_rms"
        } else {
            "metal_fp8_rms_generic"
        }
    }

    fn accepts_input(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => form.name() == self.in_form.name(),
            1 => bf16_flag(form) == Some(self.has_flag(F_W_BF16)),
            _ => false,
        }
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let rows = self.rows.most().max(1);
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.out(),
                Arg::value(&self.eps),
                Arg::size(self.rows),
                Arg::count(self.heads),
                Arg::count(self.head_dim),
                Arg::count(self.total_heads),
                Arg::value(&self.base_head_off),
                Arg::count(self.flags as usize),
            ],
            shape: Shape::grid((rows, 1), THREADS),
        }]
    }

    fn estimate_load(&self, _: usize) -> Option<Load> {
        let rows = self.rows.most().max(1);
        let heads_per_wave = if self.head_dim == 96 { 16 } else { 8 };
        let w_scale = if self.has_flag(F_W_PER_HEAD) {
            self.heads
        } else {
            1
        };
        let w_width = 4usize >> usize::from(self.has_flag(F_W_BF16));
        let o_width = 4usize >> usize::from(self.has_flag(F_OUT_BF16));
        Some(Load {
            threads: rows * THREADS,
            group: THREADS,
            trips: self.heads.div_ceil(heads_per_wave) as f64,
            reads: vec![
                (rows * self.heads * (self.head_dim + 2)) as f64,
                (w_scale * self.head_dim * w_width) as f64,
            ],
            written: (rows * self.heads * self.head_dim * o_width) as f64,
            flight: THREADS as f64,
            ..Load::default()
        })
    }
}

struct MatchedRms {
    rows: Extent,
    heads: usize,
    head_dim: usize,
    w_per_head: bool,
    rms_in: T,
    w_id: T,
    eps: f32,
}

fn extract_rms_site(tree: &Tree, at: T) -> Option<MatchedRms> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Mul) || end.args.len() != 2 || end.shape.len() < 2 {
        return None;
    }
    let rank = end.shape.len();
    let head_dim = end.shape[rank - 1];
    if head_dim == 0 {
        return None;
    }
    let (rms_id, w_id, eps) = [(end.args[0], end.args[1]), (end.args[1], end.args[0])]
        .into_iter()
        .find_map(|(r, w)| {
            if tree.root(r) {
                return None;
            }
            let Term::Stage(Stage::Rms { eps }) = tree.node(r).term else {
                return None;
            };
            (eps.is_finite() && eps >= 0.0).then_some((r, w, eps))
        })?;
    let w_shape = &tree.node(w_id).shape;
    let (rows, heads, w_per_head) =
        if rank >= 3 && trim_unit_eq(w_shape, &[end.shape[rank - 2], head_dim]) {
            (
                lead_extent(&end.extents[..rank - 2])?,
                end.shape[rank - 2],
                true,
            )
        } else if trim_unit_eq(w_shape, &[head_dim]) {
            let (rows, heads) = if rank >= 3 {
                (lead_extent(&end.extents[..rank - 2])?, end.shape[rank - 2])
            } else {
                (lead_extent(&end.extents[..1])?, 1)
            };
            (rows, heads, false)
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
    Some(MatchedRms {
        rows,
        heads,
        head_dim,
        w_per_head,
        rms_in: tree.node(rms_id).args[0],
        w_id,
        eps,
    })
}

fn resolve_packed_input(
    tree: &Tree,
    site: &MatchedRms,
) -> Option<(T, u64, usize, &'static dyn Stored)> {
    let row_cnt = site.rows.most();
    let cur = tree.strip_reshapes(site.rms_in);
    let cur_node = tree.node(cur);
    let (mut src, head_off, total_heads) = if !tree.root(cur)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &cur_node.term
        && *axis as usize + 1 == cur_node.shape.len()
    {
        let start_elem = usize::try_from(tree.eval(start)?).ok()?;
        let base = cur_node.args[0];
        let total_cols = *tree.node(base).shape.last()?;
        if !start_elem.is_multiple_of(site.head_dim)
            || !total_cols.is_multiple_of(site.head_dim)
            || start_elem + site.heads * site.head_dim > total_cols
            || tree.elements(base) != row_cnt * total_cols
        {
            return None;
        }
        (base, start_elem / site.head_dim, total_cols / site.head_dim)
    } else {
        if tree.elements(cur) != row_cnt * site.heads * site.head_dim {
            return None;
        }
        (cur, 0, site.heads)
    };
    let mut row_head_off = 0usize;
    let src_node = tree.node(src);
    if let Term::Op(Op::View(View::Slice { axis: 0, start, .. })) = &src_node.term
        && let Some(st_i64) = tree.eval(start)
        && let Ok(st) = usize::try_from(st_i64)
    {
        let inner = src_node.args[0];
        let in_sh = &tree.node(inner).shape;
        let rest: usize = src_node.shape[1..].iter().product();
        let off = st * rest;
        if in_sh.len() == src_node.shape.len()
            && in_sh[1..] == src_node.shape[1..]
            && st + src_node.shape[0] <= in_sh[0]
            && off.is_multiple_of(site.head_dim)
        {
            src = inner;
            row_head_off = off / site.head_dim;
        }
    }
    let in_form = tree.node(src).form;
    let base_head_off = (row_head_off as u64).checked_add(head_off as u64)?;
    (fp8_row_dim(in_form) == Some(site.head_dim)).then_some((
        src,
        base_head_off,
        total_heads,
        in_form,
    ))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let out_bf = bf16_flag(writable(tree.node(at).form))?;
    let site = extract_rms_site(tree, at)?;
    let row_cnt = site.rows.most();
    if Fp8RowRmsTune::at(&tree.knobs, plan_target(tree, row_cnt)).enabled() == 0 {
        return None;
    }
    let w_bf = bf16_flag(tree.node(site.w_id).form)?;
    let (src, base_head_off, total_heads, in_form) = resolve_packed_input(tree, &site)?;
    let flags = u32::from(w_bf) | (u32::from(out_bf) << 1) | (u32::from(site.w_per_head) << 2);
    let kernel = MetalFp8RowRms {
        rows: site.rows,
        heads: site.heads,
        head_dim: site.head_dim,
        total_heads,
        base_head_off,
        eps: site.eps,
        flags,
        in_form,
    };
    Some(vec![Draft::new(
        kernel,
        [Read::Node(src), Read::Node(site.w_id)],
        row_cnt * site.heads * site.head_dim,
    )])
}

tessera_lower::rule!("metal_fp8_row_rms", propose, lacks = LACKS);
