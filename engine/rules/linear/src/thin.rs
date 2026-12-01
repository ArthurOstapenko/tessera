//! A matmul with one thread per output column.

use crate::product::{Product, Variant};
use tessera_codegen::ir::{Body, Expr, Intrinsic};
use tessera_codegen::prelude::*;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::kernels::finish;
use tessera_lower::{Backend, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, knob};

/// Its row limit: each thread keeps one sum per row.
pub(crate) const THIN_ROWS: usize = 32;

knob!("thin", "max_rows", 1, 64);

/// The same product as `Matmul`, for few rows.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("thin"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    order = Order::PerConfig,
    // The text holds the stages. The name hashes the text.
    source = self.product.source(self.tree(), "thin"),
    launches = thin_launches,
    shape = Shape::Line(self.product.n),
    load = thin_load,
    load_key = self.product.key_with(self.rows_cap),
    unproven,
)]
pub(crate) struct Thin {
    pub product: Product,
    pub rows_cap: usize,
}

/// One thread per column with one sum per row.
#[kernel]
fn thin(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] m: usize,
    #[build] rows_cap: usize,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= n {
        return;
    }
    let mut sums = local::<f32>(rows_cap);
    for row in 0..m as u32 {
        sums[row as usize] = 0.0;
    }
    for i in 0..k {
        let c = w[gid() as u64 * k as u64 + i as u64];
        for row in 0..m as u32 {
            sums[row as usize] += x[(row * k + i) as u64] * c;
        }
    }
}

impl Thin {
    /// Variant key shared by IR and loop-trip caches.
    fn variant(&self) -> Variant {
        self.product
            .variant("thin", self.product.m, 0, self.rows_cap)
    }

    /// The kernel with the chain's operands and its stores added.
    fn tree(&self) -> Body {
        let Product {
            m,
            x_form,
            form,
            out_form,
            ..
        } = self.product;
        let rows_cap = self.rows_cap;
        let mut body = self.product.tree(self.variant(), || {
            thin_ir(m, rows_cap, x_form, form, out_form)
        });
        let gid = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.push(self.product.rows("row", "sums", gid));
        body
    }
}

/// One thread per column loops over all of `k`.
fn thin_load(k: &Thin, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        out_form,
        ..
    } = k.product;
    Some(Load {
        threads: n,
        group: 256,
        trips: depth as f64,
        trip: k.product.trip(k.variant(), || k.tree()),
        reads: k.product.read_bytes(),
        written: out_form.bytes(m * n) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn thin_launches(k: &Thin, step: &Step) -> Vec<Launch> {
    let Product { n, k: depth, .. } = k.product;
    k.product
        .launch(step, &[n, depth], k.shape().expect("a line"))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let max_rows = tree.knobs.get("thin", "max_rows").unwrap_or(THIN_ROWS);
    let (product, reads) = Product::find_if(tree, at, |m| m.picked.is_none() && m.m <= max_rows)?;
    let len = product.outputs();
    let rows_cap = product.m.max(THIN_ROWS);
    Some(vec![Draft::new(Thin { product, rows_cap }, reads, len)])
}

tessera_lower::rule!("thin", propose);

/// A dot product per output on devices without tile kernels.
#[kernel]
fn row_dot(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    len: u32,
    n: u32,
    k: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let row = (gid() / n) as u64 * k as u64;
    let col = (gid() % n) as u64 * k as u64;
    let mut sum = 0.0f32;
    for i in 0..k as u64 {
        sum += x[row + i] * w[col + i];
    }
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.0.form.suffixed("row_dot"),
    sizes = self.0.sizes(),
    work = self.0.work(),
    accepts = self.0.accepts(input, form),
    emits = self.0.emits(form),
    needs = Needs::text(),
    source = self.0.source(self.tree(), "row_dot"),
    launches = row_dot_launches,
    shape = Shape::Line(self.0.outputs()),
    load = row_dot_load,
    load_key = self.0.load_key(),
    unproven,
)]
struct RowDot(Product);

impl RowDot {
    fn variant(&self) -> Variant {
        self.0.variant("row_dot", 0, 0, 0)
    }

    fn tree(&self) -> Body {
        let p = &self.0;
        let mut body = p.tree(self.variant(), || row_dot_ir(p.x_form, p.form, p.out_form));
        let at = Expr::Call(Intrinsic::Gid, Vec::new());
        body.stmts.extend(finish(&p.after, Expr::var("sum"), at));
        body
    }
}

fn row_dot_launches(k: &RowDot, step: &Step) -> Vec<Launch> {
    let p = &k.0;
    p.launch(step, &[p.outputs(), p.n, p.k], k.shape().expect("a line"))
}

fn row_dot_load(k: &RowDot, _: usize) -> Option<Load> {
    let p = &k.0;
    Some(Load {
        threads: p.outputs(),
        group: 256,
        trips: p.k as f64,
        trip: p.trip(k.variant(), || k.tree()),
        reads: p.read_bytes(),
        written: p.out_form.bytes(p.outputs()) as f64,
        ..Load::default()
    })
}

fn propose_row_dot(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find_if(tree, at, |p| {
        p.picked.is_none()
            && p.m
                .checked_mul(p.n)
                .is_some_and(|n| u32::try_from(n).is_ok())
    })?;
    if product.near.is_some() {
        return None;
    }
    let len = product.outputs();
    Some(vec![Draft::new(RowDot(product), reads, len)])
}

const ROW_DOT_LACKS: &[Backend] = Backend::Intel.others();

tessera_device::device_rule!(ROW_DOT_LACKS, "row_dot", propose_row_dot);
