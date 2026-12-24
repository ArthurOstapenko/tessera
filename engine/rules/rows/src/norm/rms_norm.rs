//! RMS norm over rows, generated, plus fused pair RMS concat.

use super::lane_norm::{RowSpec, row_body, row_launches, row_load, row_needs, row_shape, row_tag};
use super::{RowCfg, peel_row_slice};
use crate::{WIDE, per_row};
use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, plan_entry, writable};
use tessera_lower::{Draft, Kernel, Launch, Step, T, Term, Tree, sites};

/// One thread per row. Summing in order keeps batches alike.
#[kernel]
fn rms_norm<const WEIGHTED: bool>(
    x: Buf<F32>,
    #[form(w_form)] w: Buf<Dyn>,
    mut out: BufMut<F32>,
    rows: u32,
    width: u32,
    eps: f32,
    #[build] w_form: &'static dyn Stored,
) {
    if gid() >= rows {
        return;
    }
    let at = gid() as u64 * width as u64;
    let mut sum = 0.0f32;
    for i in 0..width {
        sum += x[at + i as u64] * x[at + i as u64];
    }
    let inv = rsqrt(sum / width as f32 + eps);
    for i in 0..width {
        let gain = if WEIGHTED { w[i as u64] } else { 1.0 };
        out[at + i as u64] = x[at + i as u64] * inv * gain;
    }
}

/// One thread scales each row by its root mean square.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    rms_norm(self.w_form),
    variant = self.weighted,
    name = self.w_form.suffixed(match self.weighted {
        true => "rms_norm",
        false => "rms",
    }),
    threads = self.rows,
    accepts = rms_accepts,
    // The gains are read once per row.
    load = Some(per_row(
        self.rows,
        self.width,
        body.trip(),
        self.w_form.bytes(self.width) as f64 * f64::from(self.weighted),
    )),
    load_key = tessera_lower::load_key((self.rows, self.width, self.eps.to_bits(), self.weighted)),
)]
pub struct RmsNorm {
    pub rows: usize,
    pub width: usize,
    pub eps: f32,
    pub weighted: bool,
    pub w_form: &'static dyn Stored,
}

fn rms_accepts(k: &RmsNorm, input: usize, form: &dyn Stored) -> bool {
    if k.weighted {
        k.w_form.taken(input, 1, form)
    } else {
        !form.narrow()
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    let (eps, weighted) = site.rms()?;
    let w_form = site
        .operand
        .map_or(F32_FORM, |(o, _)| plain(tree.node(o).form));
    let kernel = RmsNorm {
        rows: site.len.checked_div(site.width)?,
        width: site.width,
        eps,
        weighted,
        w_form,
    };
    Some(vec![Draft::new(kernel, site.padded(), site.len)])
}

tessera_lower::rule!("rms_norm", propose);

/// Fused pair of RMS norms concatenated along the last axis.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.block { "pair_block_rms" } else { "pair_lane_rms" },
    body = pair_body,
    launches = pair_launches,
    shape = row_shape(self.rows * 2, self.block, self.warps, self.lanes),
    work = self.rows * self.width * 2,
    needs = row_needs(self.block, self.warps, self.lanes),
    order = Order::PerConfig,
    accepts = pair_accepts,
    emits = form.name() == self.out_form.name(),
    entry = pair_entry,
    load = row_load(&pair_spec(self), self.rows * 2, 2),
    load_key = tessera_lower::load_key((
        self.rows,
        self.width,
        self.eps_a.to_bits(),
        self.eps_b.to_bits(),
        (self.block, self.strided()),
        self.warps,
        self.cache_trips,
        self.ahead,
        (self.a_form.name(), self.b_form.name(), self.out_form.name()),
    )),
    unproven,
)]
pub(crate) struct PairRmsConcat {
    pub lanes: usize,
    pub rows: usize,
    pub width: usize,
    pub eps_a: f32,
    pub eps_b: f32,
    pub block: bool,
    pub warps: u32,
    pub cache_trips: u32,
    pub ahead: u32,
    pub a_stride: usize,
    pub a_off: usize,
    pub b_stride: usize,
    pub b_off: usize,
    pub a_form: &'static dyn Stored,
    pub b_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

impl PairRmsConcat {
    fn strided(&self) -> bool {
        self.a_stride != self.width
            || self.a_off != 0
            || self.b_stride != self.width
            || self.b_off != 0
    }
}

fn pair_accepts(k: &PairRmsConcat, input: usize, form: &dyn Stored) -> bool {
    let want = [k.a_form, k.b_form];
    want.get(input)
        .map_or(!form.narrow(), |f| form.name() == f.name())
}

fn pair_spec(k: &PairRmsConcat) -> RowSpec {
    RowSpec {
        b_form: k.b_form,
        pair: true,
        ..RowSpec::base(
            k.lanes,
            k.width,
            k.block,
            k.warps,
            k.cache_trips,
            k.ahead,
            k.a_form,
            F32_FORM,
            k.out_form,
            false,
        )
    }
}

fn pair_body(k: &PairRmsConcat) -> tessera_codegen::ir::Body {
    row_body(pair_spec(k))
}

fn pair_launches(k: &PairRmsConcat, step: &Step) -> Vec<Launch> {
    let strides = [(k.a_stride, k.a_off), (k.b_stride, k.b_off)];
    row_launches(
        k,
        pair_spec(k),
        step,
        k.rows * 2,
        [k.eps_a, k.eps_b],
        strides,
    )
}

fn pair_entry(k: &PairRmsConcat) -> String {
    let tag = row_tag(k.width, k.block, k.warps, k.cache_trips, k.ahead, k.lanes);
    let st = if k.strided() { "_strided" } else { "" };
    plan_entry(
        &format!("{}{tag}{st}", k.name()),
        &[k.a_form.name(), k.b_form.name(), k.out_form.name()],
    )
}

fn propose_pair(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::View(View::Concat)) = &node.term else {
        return None;
    };
    let [left, right] = node.args.as_slice() else {
        return None;
    };
    if tree.root(*left) || tree.root(*right) {
        return None;
    }
    let l_node = tree.node(*left);
    let r_node = tree.node(*right);
    let Term::Stage(Stage::Rms { eps: eps_a }) = &l_node.term else {
        return None;
    };
    let Term::Stage(Stage::Rms { eps: eps_b }) = &r_node.term else {
        return None;
    };
    let [a_raw] = l_node.args.as_slice() else {
        return None;
    };
    let [b_raw] = r_node.args.as_slice() else {
        return None;
    };
    let width = *l_node.shape.last()?;
    if *r_node.shape.last()? != width || width == 0 || !width.is_multiple_of(WIDE as usize) {
        return None;
    }
    let side_len = tree.elements(*left);
    let len = tree.elements(at);
    if tree.elements(*right) != side_len || len != 2 * side_len || side_len == 0 {
        return None;
    }
    let rows = side_len / width;
    let a_form = plain(tree.node(*a_raw).form);
    let b_form = plain(tree.node(*b_raw).form);
    let out_form = writable(node.form);
    let cfg = RowCfg::pair_rms_concat(&tree.knobs, crate::plan_target(tree, rows));
    let block = cfg.use_block(rows * 2, width);
    let base = PairRmsConcat {
        lanes: tree.lanes,
        rows,
        width,
        eps_a: *eps_a,
        eps_b: *eps_b,
        block,
        warps: cfg.warps(width),
        cache_trips: cfg.cache_trips,
        ahead: cfg.ahead,
        a_stride: width,
        a_off: 0,
        b_stride: width,
        b_off: 0,
        a_form,
        b_form,
        out_form,
    };
    let mut drafts = vec![Draft::new(base, [*a_raw, *b_raw], len).choice(0)];
    let peel_a = peel_row_slice(tree, *a_raw, rows, width, a_form);
    let peel_b = peel_row_slice(tree, *b_raw, rows, width, b_form);
    if peel_a.is_some() || peel_b.is_some() {
        let (src_a, a_stride, a_off) = peel_a.unwrap_or((*a_raw, width, 0));
        let (src_b, b_stride, b_off) = peel_b.unwrap_or((*b_raw, width, 0));
        let strided = PairRmsConcat {
            a_stride,
            a_off,
            b_stride,
            b_off,
            ..base
        };
        drafts.push(Draft::new(strided, [src_a, src_b], len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("pair_rms_concat", propose_pair);
