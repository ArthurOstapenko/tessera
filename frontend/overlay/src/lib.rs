//! Generic weight overlays: LoRA, spectral edits, deltas and replacements.

tessera_automod::dir!("src", private, skip = ["adapters", "keys", "merge"]);
pub mod adapters;
mod keys;
pub mod merge;

pub use delta::{Adapter, Axis, Delta, Half};
pub use graph::{GraphOverlay, apply_overlays};
pub use keys::{KEY_MAPPERS, KeyMapper, mapped_targets, register};
pub use names::Modules;
pub use offer::{LoraOffer, OverlayOffer};
pub use spec::{Apply, Block, LoraSpec, Mode, OverlayConfig, OverlaySpec, glob_match};

use alpha::MetaAlpha;
use merge::{LoadedTerm, LowRankData, Side, SliceOp, source_row, transpose_2d};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, File, Offer, Slice, Torch};
use tessera_engine::form::F32_FORM;
use tessera_engine::{Graph, PathSeg, Pins};

pub(crate) type Failure = Box<dyn Error + Send + Sync>;

enum Source {
    Safetensors(File),
    Torch(Torch),
}

impl Source {
    fn open(path: &Path) -> Result<Self, Failure> {
        let ext = path.extension().and_then(|e| e.to_str());
        if matches!(ext, Some("pt" | "pth" | "bin")) {
            Ok(Self::Torch(Torch::open(path)?))
        } else {
            Ok(Self::Safetensors(File::open(path)?))
        }
    }

    fn slices(&self) -> Vec<Slice> {
        match self {
            Self::Safetensors(f) => f.slices(),
            Self::Torch(t) => t.slices(),
        }
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        match self {
            Self::Safetensors(f) => f.shape(name),
            Self::Torch(t) => t.shape(name),
        }
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        match self {
            Self::Safetensors(f) => f.floats(name),
            Self::Torch(t) => t.floats(name),
        }
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, CpError> {
        match self {
            Self::Safetensors(f) => f.i64s(name),
            Self::Torch(t) => t.i64s(name),
        }
    }

    fn scalar(&self, name: &str) -> Option<f64> {
        match self {
            Self::Safetensors(_) => None,
            Self::Torch(t) => t.scalar(name),
        }
    }

    fn meta(&self, key: &str) -> Option<&str> {
        match self {
            Self::Safetensors(f) => f.meta(key),
            Self::Torch(_) => None,
        }
    }
}

/// One parsed operation inside an overlay file.
#[derive(Clone, Debug)]
pub enum EntryKind {
    LowRank {
        a: String,
        b: String,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        scale: f32,
    },
    Spectral {
        q: String,
        dim: usize,
        rank: usize,
        alpha: f32,
    },
    Diff {
        name: String,
        shape: Vec<usize>,
        scale: f32,
    },
    Replace {
        name: String,
        shape: Vec<usize>,
    },
    /// LoKr, LoHa or DoRA.
    Adapter(Adapter),
}

impl EntryKind {
    /// The factor on the delta. Replacements have none.
    pub fn scale(&self) -> Option<f32> {
        match self {
            Self::LowRank { scale, .. } | Self::Diff { scale, .. } => Some(*scale),
            Self::Spectral { alpha, .. } => Some(*alpha),
            Self::Adapter(adapter) => Some(adapter.scale),
            Self::Replace { .. } => None,
        }
    }

    /// The adapter type dynamic LoRA cannot run, if any.
    pub fn needs_merge(&self) -> Option<&'static str> {
        match self {
            Self::LowRank { .. } => None,
            Self::Spectral { .. } => Some("a spectral edit"),
            Self::Diff { .. } => Some("a weight or bias delta"),
            Self::Replace { .. } => Some("a weight replacement"),
            Self::Adapter(adapter) => Some(adapter.kind()),
        }
    }
}

/// One overlay entry targeting a named model stem.
#[derive(Clone, Debug)]
pub struct OverlayEntry {
    pub stem: String,
    pub kind: EntryKind,
}

/// An opened overlay file with parsed entries and tensor reader.
pub struct OverlayFile {
    src: Source,
    entries: Vec<OverlayEntry>,
}

impl OverlayFile {
    /// Opens `spec` and parses all overlay entries.
    pub fn open(spec: &OverlaySpec) -> Result<Self, Failure> {
        Self::named(spec, None)
    }

    /// `open`, with stems renamed to the names of `modules`.
    pub fn named(spec: &OverlaySpec, modules: Option<&Modules>) -> Result<Self, Failure> {
        if !spec.scale.is_finite() {
            return Err(format!("non-finite overlay scale: {}", spec.scale).into());
        }
        let path = spec.resolve()?;
        let src = Source::open(&path)?;
        let meta = MetaAlpha::read(&src, &path, spec.adapter_config)?;
        let entries = parse::parse_entries(&src, &meta, spec, modules)?;
        Ok(Self { src, entries })
    }

    /// The first adapter type here dynamic LoRA cannot run.
    pub fn needs_merge(&self) -> Option<&'static str> {
        self.entries.iter().find_map(|e| e.kind.needs_merge())
    }

    /// Parsed entries in deterministic key order.
    pub fn entries(&self) -> &[OverlayEntry] {
        &self.entries
    }

    /// Reads tensor `name` widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.src.floats(name)
    }
}

/// Validated low-rank term targeting one base weight.
#[derive(Clone, Debug)]
pub struct LowRankTerm {
    pub file: usize,
    pub a: String,
    pub b: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_rows: usize,
    pub scale: f32,
    pub op: SliceOp,
}

/// Validated spectral term targeting one base weight.
#[derive(Clone, Debug)]
pub struct SpectralTerm {
    pub file: usize,
    pub q: String,
    pub dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub side: Side,
}

/// Validated LoKr, LoHa or DoRA term targeting one base weight.
#[derive(Clone, Debug)]
pub struct AdapterTerm {
    pub file: usize,
    pub adapter: Adapter,
    pub op: SliceOp,
}

/// Validated term targeting one base weight tensor.
#[derive(Clone, Debug)]
pub enum Term {
    LowRank(LowRankTerm),
    Spectral(SpectralTerm),
    Adapter(AdapterTerm),
    Diff {
        file: usize,
        name: String,
        scale: f32,
    },
    Replace {
        file: usize,
        name: String,
    },
}

/// Appended graph-level overlay weight source.
#[derive(Clone, Debug)]
pub enum ExtraWeight {
    Direct {
        file: usize,
        name: String,
        shape: Vec<usize>,
    },
    Sliced {
        file: usize,
        name: String,
        rank: usize,
        out_rows: usize,
        op: SliceOp,
    },
    Transposed {
        file: usize,
        name: String,
        dim: usize,
        rank: usize,
    },
}

impl ExtraWeight {
    /// Reads this appended overlay weight as row-major f32 values.
    pub fn load(&self, files: &[OverlayFile]) -> Result<(Vec<usize>, Vec<f32>), CpError> {
        match self {
            Self::Direct { file, name, shape } => Ok((shape.clone(), files[*file].floats(name)?)),
            Self::Transposed {
                file,
                name,
                dim,
                rank,
            } => {
                let q = files[*file].floats(name)?;
                Ok((vec![*rank, *dim], transpose_2d(&q, *dim, *rank)))
            }
            Self::Sliced {
                file,
                name,
                rank,
                out_rows,
                op,
            } => {
                let b = files[*file].floats(name)?;
                let mut out = vec![0.0f32; out_rows * rank];
                if let SliceOp::IntoThird(part) = *op {
                    let third = out_rows / 3;
                    let dst = &mut out[part * third * rank..(part + 1) * third * rank];
                    dst.copy_from_slice(&b[..third * rank]);
                } else {
                    for r in 0..*out_rows {
                        let sr = source_row(*op, r, *out_rows);
                        out[r * rank..(r + 1) * rank]
                            .copy_from_slice(&b[sr * rank..(sr + 1) * rank]);
                    }
                }
                Ok((vec![*out_rows, *rank], out))
            }
        }
    }
}

/// Planned float merges, replacements and quantized graph overlays.
pub struct Plan {
    pub files: Arc<Vec<OverlayFile>>,
    pub shapes: Vec<Vec<usize>>,
    pub float_terms: HashMap<usize, Vec<Term>>,
    pub replaces: HashMap<usize, (usize, String)>,
    pub graph_ops: Vec<GraphOverlay>,
    pub extra: Vec<ExtraWeight>,
    pub pins: Pins,
}

/// Drops a stale calibrated input scale for `path`.
fn drop_scale(pins: &mut Pins, path: &str) {
    if pins.input_scales.contains_key(path) {
        Arc::make_mut(&mut pins.input_scales).remove(path);
    }
}

/// Drops earlier graph overlays targeting `weight` before a replacement.
fn clear_graph_weight(
    weight: u32,
    graph_ops: &mut Vec<GraphOverlay>,
    extra: &mut Vec<ExtraWeight>,
) {
    let mut kept_ops = Vec::with_capacity(graph_ops.len());
    let mut kept_extra = Vec::with_capacity(extra.len());
    for (i, op) in graph_ops.drain(..).enumerate() {
        let w = match op {
            GraphOverlay::LowRank { weight, .. } | GraphOverlay::Spectral { weight, .. } => weight,
        };
        if w != weight {
            kept_ops.push(op);
            kept_extra.push(extra[2 * i].clone());
            kept_extra.push(extra[2 * i + 1].clone());
        }
    }
    *graph_ops = kept_ops;
    *extra = kept_extra;
}

/// Plans overlays against `graph` using `resolve` for stem matching.
pub fn plan(
    graph: &Graph,
    pins: Pins,
    specs: &[OverlaySpec],
    resolve: impl Fn(&str) -> Vec<(usize, SliceOp)>,
) -> Result<Plan, Failure> {
    plan_stage(graph, pins, (specs, None), |_| true, resolve)
}

fn plan_stage(
    graph: &Graph,
    mut pins: Pins,
    (specs, modules): (&[OverlaySpec], Option<&Modules>),
    select: impl Fn(&str) -> bool,
    resolve: impl Fn(&str) -> Vec<(usize, SliceOp)>,
) -> Result<Plan, Failure> {
    let files = Arc::new(
        specs
            .iter()
            .map(|spec| OverlayFile::named(spec, modules))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let matmul_ok = graph.direct_matmul_weights();
    let shapes: Vec<Vec<usize>> = graph
        .weights
        .iter()
        .map(|w| {
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&graph.dims, &|_| None).map(|n| n as usize))
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default()
        })
        .collect();
    let (mut float_terms, mut replaces) = (HashMap::<usize, Vec<Term>>::new(), HashMap::new());
    let (mut graph_ops, mut extra) = (Vec::new(), Vec::new());

    for (file_idx, (file, spec)) in files.iter().zip(specs).enumerate() {
        let mut matched = false;
        let mut eligible = false;
        let single_explicit =
            file.entries().len() == 1 && spec.tensor.as_deref().is_some_and(|t| !t.contains('*'));
        for entry in file.entries() {
            if !select(&entry.stem) {
                continue;
            }
            eligible = true;
            let mut targets = resolve(&entry.stem);
            if let Some(pat) = spec.tensor.as_deref() {
                targets
                    .retain(|(at, _)| glob_match(pat, &PathSeg::dotted(&graph.weights[*at].path)));
                if targets.is_empty() && single_explicit {
                    targets = resolve(pat);
                }
                if targets.is_empty() {
                    continue;
                }
            } else if targets.is_empty() {
                return Err(
                    format!("overlay `{}` did not match a graph weight", entry.stem).into(),
                );
            }
            for (at, op) in targets {
                matched = true;
                let w_path = PathSeg::dotted(&graph.weights[at].path);
                let term = fit_term(file_idx, entry, &w_path, &shapes[at], op, spec.side)?;
                let form = pins.form(&graph.weights[at].path).name();
                let is_float = matches!(form, "f32" | "bf16" | "f16");
                if let Term::Replace { file, name } = term {
                    if spec.apply == Apply::Graph {
                        return Err(format!("replace `{w_path}` cannot use apply=graph").into());
                    }
                    drop_scale(&mut pins, &w_path);
                    clear_graph_weight(at as u32, &mut graph_ops, &mut extra);
                    float_terms.remove(&at);
                    if is_float {
                        float_terms
                            .entry(at)
                            .or_default()
                            .push(Term::Replace { file, name });
                    } else {
                        replaces.insert(at, (file, name));
                        pins = pins.pin(&w_path, F32_FORM);
                    }
                    continue;
                }
                let use_graph = match spec.apply {
                    Apply::Graph => true,
                    Apply::Merge => {
                        if !is_float {
                            return Err(format!(
                                "apply=merge on `{w_path}` needs F32/BF16/F16, got {form}"
                            )
                            .into());
                        }
                        false
                    }
                    Apply::Auto => !is_float,
                };
                if !use_graph {
                    drop_scale(&mut pins, &w_path);
                    float_terms.entry(at).or_default().push(term);
                } else if let Some((g_op, [w1, w2])) = graph_term(at as u32, &term) {
                    if !matmul_ok[at] {
                        return Err(format!("graph overlay `{w_path}` is not a matmul").into());
                    }
                    if matches!(g_op, GraphOverlay::Spectral { right: true, .. }) {
                        drop_scale(&mut pins, &w_path);
                    }
                    graph_ops.push(g_op);
                    extra.extend([w1, w2]);
                } else {
                    let what = entry.kind.needs_merge().unwrap_or("this overlay");
                    return Err(format!("{what} on `{w_path}` ({form}) needs a float merge").into());
                }
            }
        }
        if !matched && (eligible || file.entries().is_empty()) {
            return Err("no matching model weights in overlay file".into());
        }
    }
    if !graph_ops.is_empty() {
        pins = pins.pin("*.overlay.*", F32_FORM);
    }
    Ok(Plan {
        files,
        shapes,
        float_terms,
        replaces,
        graph_ops,
        extra,
        pins,
    })
}

/// Converts a low-rank or spectral `Term` into a graph overlay.
fn graph_term(weight: u32, term: &Term) -> Option<(GraphOverlay, [ExtraWeight; 2])> {
    match term {
        Term::LowRank(lr) => Some((
            GraphOverlay::LowRank {
                weight,
                rank: lr.rank as u32,
                scale: lr.scale,
            },
            [
                ExtraWeight::Direct {
                    file: lr.file,
                    name: lr.a.clone(),
                    shape: vec![lr.rank, lr.in_dim],
                },
                ExtraWeight::Sliced {
                    file: lr.file,
                    name: lr.b.clone(),
                    rank: lr.rank,
                    out_rows: lr.out_rows,
                    op: lr.op,
                },
            ],
        )),
        Term::Spectral(sp) => Some((
            GraphOverlay::Spectral {
                weight,
                rank: sp.rank as u32,
                alpha: sp.alpha,
                right: sp.side == Side::Right,
            },
            [
                ExtraWeight::Transposed {
                    file: sp.file,
                    name: sp.q.clone(),
                    dim: sp.dim,
                    rank: sp.rank,
                },
                ExtraWeight::Direct {
                    file: sp.file,
                    name: sp.q.clone(),
                    shape: vec![sp.dim, sp.rank],
                },
            ],
        )),
        Term::Diff { .. } | Term::Replace { .. } | Term::Adapter(_) => None,
    }
}

/// Whether a delta of `out_dim` rows fits `out_rows` by `op`.
fn rows_fit(op: SliceOp, out_dim: usize, out_rows: usize) -> bool {
    match op {
        SliceOp::Full => out_dim == out_rows,
        SliceOp::Third(_) => out_dim == out_rows * 3,
        SliceOp::IntoThird(_) => out_rows.is_multiple_of(3) && out_dim == out_rows / 3,
        SliceOp::SwapHalves => out_dim == out_rows && out_rows.is_multiple_of(2),
    }
}

/// Validates `entry` against `base_shape` and returns one `Term`.
pub(crate) fn fit_term(
    file: usize,
    entry: &OverlayEntry,
    target: &str,
    base_shape: &[usize],
    op: SliceOp,
    forced_side: Option<Side>,
) -> Result<Term, Failure> {
    match &entry.kind {
        EntryKind::Diff { name, shape, scale } => {
            if op != SliceOp::Full || shape.as_slice() != base_shape {
                return Err(format!(
                    "overlay diff `{name}` shape {shape:?} != `{target}` {base_shape:?}"
                )
                .into());
            }
            Ok(Term::Diff {
                file,
                name: name.clone(),
                scale: *scale,
            })
        }
        EntryKind::Replace { name, shape } => {
            if op != SliceOp::Full || shape.as_slice() != base_shape {
                return Err(format!(
                    "overlay replace `{name}` shape {shape:?} != `{target}` {base_shape:?}"
                )
                .into());
            }
            Ok(Term::Replace {
                file,
                name: name.clone(),
            })
        }
        EntryKind::Spectral {
            q,
            dim,
            rank,
            alpha,
        } => {
            if op != SliceOp::Full || base_shape.len() != 2 {
                return Err(format!("spectral `{q}` targets non-2D `{target}`").into());
            }
            let side = match forced_side {
                Some(Side::Left) if *dim == base_shape[0] => Side::Left,
                Some(Side::Right) if *dim == base_shape[1] => Side::Right,
                Some(side) => {
                    return Err(format!(
                        "spectral `{q}` dim {dim} mismatches `{target}` {base_shape:?} for {side:?}"
                    )
                    .into());
                }
                None if *dim == base_shape[0] => Side::Left,
                None if *dim == base_shape[1] => Side::Right,
                None => {
                    return Err(format!(
                        "spectral `{q}` dim {dim} mismatches `{target}` {base_shape:?}"
                    )
                    .into());
                }
            };
            Ok(Term::Spectral(SpectralTerm {
                file,
                q: q.clone(),
                dim: *dim,
                rank: *rank,
                alpha: *alpha,
                side,
            }))
        }
        EntryKind::LowRank {
            a,
            b,
            rank,
            in_dim,
            out_dim,
            scale,
        } => {
            if base_shape.len() != 2 || base_shape[1] != *in_dim {
                return Err(format!(
                    "overlay `{}` in_dim {in_dim} mismatches `{target}` {base_shape:?}",
                    entry.stem
                )
                .into());
            }
            let out_rows = base_shape[0];
            if !rows_fit(op, *out_dim, out_rows) {
                return Err(format!(
                    "overlay `{}` out_dim {out_dim} mismatches `{target}` {base_shape:?}",
                    entry.stem
                )
                .into());
            }
            Ok(Term::LowRank(LowRankTerm {
                file,
                a: a.clone(),
                b: b.clone(),
                rank: *rank,
                in_dim: *in_dim,
                out_rows,
                scale: *scale,
                op,
            }))
        }
        EntryKind::Adapter(adapter) => {
            let (stem, [out_dim, in_dim]) = (&entry.stem, adapter.dims);
            if base_shape.len() != 2
                || base_shape[1] != in_dim
                || !rows_fit(op, out_dim, base_shape[0])
            {
                let kind = adapter.kind();
                return Err(format!(
                    "{kind} `{stem}` [{out_dim}, {in_dim}] mismatches `{target}` {base_shape:?}"
                )
                .into());
            }
            let columns = matches!(adapter.dora, Some((_, Axis::Cols)));
            if columns && matches!(op, SliceOp::Third(_)) {
                return Err(format!(
                    "column DoRA on `{stem}` needs the fused weight, not part `{target}`"
                )
                .into());
            }
            Ok(Term::Adapter(AdapterTerm {
                file,
                adapter: adapter.clone(),
                op,
            }))
        }
    }
}

/// Fails when a LoRA factor holds NaN or Inf.
pub(crate) fn finite_factor(values: impl IntoIterator<Item = f32>) -> Result<(), Failure> {
    if values.into_iter().any(|v| !v.is_finite()) {
        return Err("non-finite LoRA factor".into());
    }
    Ok(())
}

/// Loads all `terms` from `files` into mergeable f32 buffers.
pub(crate) fn load_terms(
    files: &[OverlayFile],
    terms: &[Term],
) -> Result<Vec<LoadedTerm>, CpError> {
    let mut out = Vec::with_capacity(terms.len());
    for term in terms {
        match term {
            Term::LowRank(lr) => {
                let f = &files[lr.file];
                out.push(LoadedTerm::LowRank(LowRankData {
                    a: f.floats(&lr.a)?,
                    b: f.floats(&lr.b)?,
                    rank: lr.rank,
                    scale: lr.scale,
                    op: lr.op,
                }));
            }
            Term::Spectral(sp) => out.push(LoadedTerm::Spectral {
                q: files[sp.file].floats(&sp.q)?,
                rank: sp.rank,
                alpha: sp.alpha,
                side: sp.side,
            }),
            Term::Diff { file, name, scale } => out.push(LoadedTerm::Diff {
                values: files[*file].floats(name)?,
                scale: *scale,
            }),
            Term::Replace { file, name } => out.push(LoadedTerm::Replace {
                values: files[*file].floats(name)?,
            }),
            Term::Adapter(t) => {
                out.push(LoadedTerm::Adapter(t.adapter.load(&files[t.file], t.op)?))
            }
        }
    }
    Ok(out)
}
