//! A q8_0 twin of the head for screened picks.

use crate::repack::{MatrixDims, repack_weight};
use crate::{Bundle, Failure, Stream, Weights};
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::{DimExpr, Graph, Op, PathSeg, Pins, Reads, TWIN, Weight, WeightShare};

/// Adds a `form` twin of the untied bf16 head.
pub fn screen_head(
    mut bundle: Bundle,
    form: &str,
    ranks: usize,
    cuda: bool,
    reads: Reads,
) -> Result<Bundle, Failure> {
    let target = named(form)
        .filter(|f| f.name() == "q8_0")
        .ok_or_else(|| format!("unsupported --head-screen `{form}` (use q8_0)"))?;
    if !cuda {
        return Err("--head-screen needs the CUDA backend".into());
    }
    // Twins stay whole. A split head cannot match one.
    if ranks > 1 {
        return Err(format!("--head-screen needs one rank, not {ranks}").into());
    }
    let graph = &mut bundle.graph;
    if graph.weights.iter().any(|w| w.is_twin()) {
        return Err("--head-screen found a head twin already".into());
    }
    let head = (graph.weights.iter())
        .position(|w| matches!(&w.path[..], [PathSeg::Field(f)] if f == "head"))
        .ok_or("--head-screen needs an untied head")?;
    let Some([rows, cols]) = head_dims(graph, head) else {
        return Err("--head-screen needs a 2D head of fixed size".into());
    };
    if rows < MIN_ROWS {
        return Err(format!("--head-screen needs {MIN_ROWS} head rows, not {rows}").into());
    }
    // The screen reads eight q8_0 blocks per load span.
    if !cols.is_multiple_of(SPAN) {
        return Err(format!("--head-screen needs {SPAN}-column spans, not {cols}").into());
    }
    let read = (graph.nodes.iter())
        .position(|n| n.op == Op::Weight(head as u32))
        .ok_or("--head-screen needs a graph that reads the head")?;
    let pins = bundle.pins.take().unwrap_or_else(|| Pins::all(BF16_FORM));
    let stored = pins.form(&graph.weights[head].path).name();
    if stored != BF16_FORM.name() {
        return Err(format!("--head-screen needs a bf16 head, not {stored}").into());
    }
    let twin = graph.weights.len() as u32;
    let mut weight = graph.weights[head].clone();
    weight.path.push(PathSeg::Field(TWIN.into()));
    let pattern = PathSeg::dotted(&weight.path);
    graph.weights.push(weight);
    // Nothing reads this leaf. Lowering keeps it for picks.
    let mut leaf = graph.nodes[read].clone();
    leaf.op = Op::Weight(twin);
    graph.nodes.push(leaf);
    bundle.pins = Some(pins.pin(&pattern, target));
    let dims = Some((None, [rows, cols]));
    bundle.weights = match bundle.weights {
        Weights::Held(mut held) => {
            let stub = Weight::Packed(BF16_FORM, Vec::new());
            held[head] = once(std::mem::replace(&mut held[head], stub), reads)?;
            held.push(twin_of(copy(&held[head]), dims, None, target)?);
            Weights::Held(held)
        }
        Weights::Streamed(inner) => Weights::Streamed(Box::new(TwinStream {
            inner,
            head: head as u32,
            twin,
            dims,
            target,
            reads,
        })),
    };
    Ok(bundle)
}

/// Head columns in one span of the screen's loads.
const SPAN: usize = 256;
/// The rule takes vocabularies this wide or more.
const MIN_ROWS: usize = 8192;

/// Fixed `[rows, cols]` of weight `at`, when it is 2D.
fn head_dims(graph: &Graph, at: usize) -> Option<[usize; 2]> {
    let fixed = |d: &DimExpr| d.value(&graph.dims, &|_| None).map(|n| n as usize);
    match &graph.weights[at].ty.shape.0[..] {
        [rows, cols] => Some([fixed(rows)?, fixed(cols)?]),
        _ => None,
    }
}

/// `target` packed from the bf16 slot values of `w`.
fn twin_of(
    w: Weight,
    dims: Option<MatrixDims>,
    share: Option<WeightShare>,
    target: &'static dyn Load,
) -> Result<Weight, Failure> {
    let slot = repack_weight(w, dims, share, BF16_FORM)?;
    repack_weight(slot, dims, share, target)
}

/// `w` read once: the twin and the head share bytes.
fn once(w: Weight, reads: Reads) -> Result<Weight, Failure> {
    Ok(w.held(reads)?.unwrap_or(w))
}

/// A copy of `w` to pack. Filed bytes stay filed.
fn copy(w: &Weight) -> Weight {
    match w {
        Weight::Floats(t) => Weight::Floats(t.clone()),
        Weight::Packed(form, bytes) => Weight::Packed(*form, bytes.clone()),
        Weight::Filed(form, file) => Weight::Filed(*form, file.clone()),
    }
}

/// The inner weights, then the twin packed from the head.
struct TwinStream {
    inner: Box<dyn Stream>,
    head: u32,
    twin: u32,
    dims: Option<MatrixDims>,
    target: &'static dyn Load,
    reads: Reads,
}

impl Stream for TwinStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let mut twin = None;
        self.inner.stream(shares, &mut |at, w| {
            if at != self.head {
                return take(at, w);
            }
            let w = once(w, self.reads)?;
            twin = Some(twin_of(
                copy(&w),
                self.dims,
                shares(self.twin),
                self.target,
            )?);
            take(at, w)
        })?;
        let twin = twin.ok_or("--head-screen found no head in the weights")?;
        take(self.twin, twin)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }
}
