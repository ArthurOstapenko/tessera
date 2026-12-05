//! Generic Pins-driven load-time weight repacking for streamed bundles.

use crate::names::Rule;
use crate::{Bundle, Failure, Stream, Weights, numbered};
use tessera_checkpoint::Offer;
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::mxfp8::{pack_f32_row, pack_mxfp8_scalar, pack_u16_row, widen_f16};
use tessera_engine::{DimExpr, Graph, PathSeg, Pins, Reads, Weight, WeightShare};

/// Target form and 2D matrix alignment for load-time repacking.
#[derive(Clone, Copy)]
pub struct Repack {
    pub form: &'static dyn Load,
    /// Required `[rows, cols]` divisibility for 2D weights.
    pub align: [usize; 2],
    /// Minimum column count for 2D weights.
    pub min_cols: usize,
}

impl Repack {
    fn named(name: &str, align: [usize; 2], min_cols: usize) -> Option<Self> {
        Some(Self {
            form: named(name)?,
            align,
            min_cols,
        })
    }

    /// Repack into MXFP8 with `fast_mm` tile alignment.
    pub fn mxfp8() -> Option<Self> {
        Self::named("mxfp8", [16, 256], 0)
    }

    /// Repack body weights into MXFP8 with 32-element block alignment.
    pub fn mxfp8_body() -> Option<Self> {
        Self::named("mxfp8", [16, 32], 256)
    }

    /// Repack into INT4_G32 with `fast_mm` and `fast_gemv` alignment.
    pub fn int4_g32() -> Option<Self> {
        Self::named("int4_g32", [16, 256], 0)
    }

    /// Repack into Q4_0 with its native 32-element block alignment.
    pub fn q4_0() -> Option<Self> {
        let form = named("q4_0")?;
        Some(Self {
            form,
            align: [1, form.align().max(1)],
            min_cols: 0,
        })
    }

    /// First candidate policy whose alignment fits `dims`.
    pub fn first_fit(candidates: &[Option<Self>], dims: [usize; 2]) -> Option<Self> {
        candidates.iter().flatten().copied().find(|t| t.fits(dims))
    }

    /// Whether a 2D `[rows, cols]` matrix satisfies this policy.
    pub(crate) fn fits(self, [rows, cols]: [usize; 2]) -> bool {
        self.form.packs()
            && cols >= self.min_cols
            && rows.is_multiple_of(self.align[0].max(1))
            && cols.is_multiple_of(self.align[1].max(1))
    }
}

/// Fixed 2D or 3D expert matrix shape.
pub(crate) type MatrixDims = (Option<usize>, [usize; 2]);

fn fixed_shape(graph: &Graph, shape: &[DimExpr]) -> Option<MatrixDims> {
    let val = |d: &DimExpr| d.value(&graph.dims, &|_| None).map(|n| n as usize);
    match shape {
        [r, c] => Some((None, [val(r)?, val(c)?])),
        [e, r, c] => Some((Some(val(e)?), [val(r)?, val(c)?])),
        _ => None,
    }
}

/// Resolves checkpoint pins, upgrading selected float weights.
pub fn pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    pick: impl Fn(&[PathSeg], [usize; 2]) -> Option<Repack>,
) -> Result<Pins, Failure> {
    let slices = offer.slices();
    let claims = crate::names::resolve_offer(graph, offer, &slices, rules)?;
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(claims.len());
    for (c, w) in claims.iter().zip(&graph.weights) {
        let slice = slices.iter().find(|s| s.name == c.name).expect("resolved");
        let name = slice.stored.name();
        let upgrade =
            (matches!(name, "bf16" | "f32" | "f16") && c.parts.is_empty() && c.rows.is_none())
                .then(|| fixed_shape(graph, &w.ty.shape.0).filter(|(e, _)| e.is_none()))
                .flatten()
                .and_then(|(_, d)| pick(&w.path, d).filter(|t| name != t.form.name() && t.fits(d)));
        match upgrade {
            Some(t) => forms.push(t.form),
            None => forms.push(crate::form(slice.stored, !c.parts.is_empty())?),
        }
    }
    let pins = crate::names::pins(graph, &forms, layers);
    Ok(crate::attach_mixed(pins, graph, offer, &claims))
}

/// Streamed weights from any `Offer`, repacking weights to match `pins`.
pub struct Streamed {
    pub graph: Graph,
    pub offer: Box<dyn Offer>,
    pub rules: Vec<Rule>,
    pub pins: Pins,
}

impl Stream for Streamed {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        stream(
            &self.graph,
            &*self.offer,
            &self.rules,
            &self.pins,
            shares,
            take,
        )
    }
}

fn repack_at(
    graph: &Graph,
    pins: &Pins,
    at: usize,
    w: Weight,
    share: Option<tessera_engine::WeightShare>,
) -> Result<Weight, Failure> {
    let weight = &graph.weights[at];
    let dims = fixed_shape(graph, &weight.ty.shape.0);
    repack_weight(w, dims, share, pins.form(&weight.path))
}

/// Streams weights from `offer`, repacking any weight whose pin differs.
pub fn stream(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[Rule],
    pins: &Pins,
    shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    numbered(graph, offer, &[rules], shares, &mut |at, w| {
        take(at, repack_at(graph, pins, at as usize, w, shares(at))?)
    })
}

/// Wraps any weight stream, repacking weights to match `pins`.
struct RepackStream {
    inner: Box<dyn Stream>,
    graph: Graph,
    pins: Pins,
}

impl Stream for RepackStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        self.inner.stream(shares, &mut |at, w| {
            take(
                at,
                repack_at(&self.graph, &self.pins, at as usize, w, shares(at))?,
            )
        })
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }
}

fn keep_float(path: &[PathSeg]) -> bool {
    matches!(path.last(), Some(PathSeg::Field(f)) if f == "router")
        || path
            .iter()
            .any(|seg| matches!(seg, PathSeg::Field(f) if f == "overlay"))
}

fn is_head(path: &[PathSeg]) -> bool {
    matches!(path, [PathSeg::Field(f)] if f == "head")
}

fn weight_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "mxfp8" => Repack::mxfp8_body().ok_or("mxfp8 weight form unavailable".into()),
        "int4_g32" => Repack::int4_g32().ok_or("int4_g32 weight form unavailable".into()),
        other => {
            Err(format!("unsupported --weight-dtype `{other}` (use mxfp8 or int4_g32)").into())
        }
    }
}

fn head_repack(form: &str) -> Result<Repack, Failure> {
    match form {
        "int4_g32" => Repack::int4_g32().ok_or("int4_g32 weight form unavailable".into()),
        "mxfp8" => Repack::mxfp8().ok_or("mxfp8 weight form unavailable".into()),
        other => {
            let form = named(other)
                .filter(|f| f.packs())
                .ok_or_else(|| format!("unsupported --head-dtype `{other}`"))?;
            Ok(Repack {
                form,
                align: [1, form.align().max(1)],
                min_cols: 0,
            })
        }
    }
}

/// Repacks matching float 2D weights using `pick`.
fn repack_matching(
    mut bundle: crate::Bundle,
    ranks: usize,
    pick: impl Fn(usize, &[PathSeg]) -> Option<Repack>,
) -> Result<crate::Bundle, Failure> {
    // A twin keeps the head bytes from before repacks.
    if bundle.graph.weights.iter().any(|w| w.is_twin()) {
        return Err("repacks after --head-screen".into());
    }
    let ranks = ranks.max(1);
    let mut pins = bundle
        .pins
        .unwrap_or_else(|| Pins::all(tessera_engine::form::BF16_FORM));
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(bundle.graph.weights.len());
    let mut layers = 0u64;
    for (idx, w) in bundle.graph.weights.iter().enumerate() {
        for seg in &w.path {
            if let PathSeg::Index(i) = *seg {
                layers = layers.max(u64::from(i) + 1);
            }
        }
        let src = pins.form(&w.path);
        let next = pick(idx, &w.path)
            .filter(|t| {
                matches!(src.name(), "bf16" | "f32" | "f16")
                    && src.name() != t.form.name()
                    && fixed_shape(&bundle.graph, &w.ty.shape.0).is_some_and(|(outer, [r, c])| {
                        let block = t.form.block();
                        (outer.is_none() || t.form.name() == "mxfp8")
                            && t.fits([r, c])
                            && r.is_multiple_of(t.align[0] * ranks)
                            && (block <= 1 || c.is_multiple_of(block * ranks))
                    })
            })
            .map_or(src, |target| target.form);
        forms.push(next);
    }
    let rebuilt = crate::names::pins(&bundle.graph, &forms, layers);
    pins.weights = rebuilt.weights;
    pins.named = rebuilt.named;
    bundle.weights = match bundle.weights {
        crate::Weights::Streamed(inner) => crate::Weights::Streamed(Box::new(RepackStream {
            inner,
            graph: bundle.graph.clone(),
            pins: pins.clone(),
        })),
        crate::Weights::Held(all) => {
            let out = all
                .into_iter()
                .enumerate()
                .map(|(at, w)| repack_at(&bundle.graph, &pins, at, w, None))
                .collect::<Result<Vec<_>, _>>()?;
            crate::Weights::Held(out)
        }
    };
    bundle.pins = Some(pins);
    Ok(bundle)
}

/// Repacks float 2D weights, giving `head` precedence over `weight`.
pub fn repack_weights(
    bundle: crate::Bundle,
    weight: Option<&str>,
    head: Option<&str>,
    ranks: usize,
) -> Result<crate::Bundle, Failure> {
    if weight.is_none() && head.is_none() {
        return Ok(bundle);
    }
    let weight = weight.map(weight_repack).transpose()?;
    let head = head.map(head_repack).transpose()?;
    let matmuls = weight.map(|_| bundle.graph.matmul_weights());
    repack_matching(bundle, ranks, |idx, path| {
        if is_head(path) {
            return head.or_else(|| weight.filter(|_| matmuls.as_ref().is_some_and(|m| m[idx])));
        }
        weight.filter(|_| matmuls.as_ref().is_some_and(|m| m[idx]) && !keep_float(path))
    })
}

/// Repacks an untied float `head` projection of `bundle` into `form`.
pub fn repack_head(
    bundle: crate::Bundle,
    form: &str,
    ranks: usize,
) -> Result<crate::Bundle, Failure> {
    repack_weights(bundle, None, Some(form), ranks)
}

/// Source view for row-parallel unpacking into f32 batches.
#[derive(Clone, Copy)]
enum Source<'a> {
    Bf16(&'a [u8]),
    F16(&'a [u8]),
    Floats(&'a [f32]),
    Form(&'static dyn Load, &'a [u8]),
}

impl Source<'_> {
    /// Copies `count` elements from `row` starting at `col` into `dst`.
    fn row(&self, row: usize, col: usize, stride: usize, dst: &mut [f32]) {
        let first = row * stride + col;
        let widen = |bytes: &[u8], dst: &mut [f32], f: fn(u16) -> f32| {
            let raw = &bytes[first * 2..(first + dst.len()) * 2];
            for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f(u16::from_le_bytes(pair));
            }
        };
        match *self {
            Source::Bf16(b) => widen(b, dst, |h| f32::from_bits(u32::from(h) << 16)),
            Source::F16(b) => widen(b, dst, widen_f16),
            Source::Floats(vals) => dst.copy_from_slice(&vals[first..first + dst.len()]),
            Source::Form(form, bytes) => {
                for (i, o) in dst.iter_mut().enumerate() {
                    *o = form.unpack(bytes, first + i);
                }
            }
        }
    }

    /// Packs `c_cnt` elements of one row directly into MXFP8 blocks.
    fn pack_mxfp8_row(&self, row: usize, col: usize, stride: usize, c_cnt: usize, out: &mut [u8]) {
        let first = row * stride + col;
        let (blocks, _) = out.as_chunks_mut::<33>();
        match *self {
            Source::Bf16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, false),
            Source::F16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, true),
            Source::Floats(vals) => pack_f32_row(&vals[first..first + c_cnt], blocks),
            Source::Form(form, bytes) => {
                let mut vals = [0.0f32; 32];
                for (b, dst) in blocks.iter_mut().enumerate() {
                    for (i, o) in vals.iter_mut().enumerate() {
                        *o = form.unpack(bytes, first + b * 32 + i);
                    }
                    pack_mxfp8_scalar(&vals, dst);
                }
            }
        }
    }
}

/// Repacks a 2D or 3D weight slice across CPU threads.
pub(crate) fn repack_weight(
    w: Weight,
    dims: Option<MatrixDims>,
    share: Option<tessera_engine::WeightShare>,
    target: &'static dyn Load,
) -> Result<Weight, Failure> {
    let same = match &w {
        Weight::Floats(_) => target.name() == "f32",
        Weight::Packed(src, _) | Weight::Filed(src, _) => src.name() == target.name(),
    };
    if !target.packs() || same {
        return Ok(w);
    }
    let held = match w.held(Reads::default())? {
        Some(loaded) => loaded,
        None => w,
    };
    let Some((outer, [rows, cols])) = dims else {
        return Ok(held);
    };
    let (oe, oc) = share
        .and_then(|s| s.outer)
        .unwrap_or((0, outer.unwrap_or(1)));
    let (e0, e_cnt, r0, r_cnt, c0, c_cnt) = match share
        .filter(|s| outer.is_some() || s.outer.is_none())
    {
        Some(s) if outer.is_some() && s.outer.is_none() && s.axis == 0 => {
            (s.first, s.count, 0, rows, 0, cols)
        }
        Some(s) if s.axis + u32::from(outer.is_none()) == 1 => (oe, oc, s.first, s.count, 0, cols),
        Some(s) if s.axis + u32::from(outer.is_none()) == 2 => (oe, oc, 0, rows, s.first, s.count),
        _ => (0, outer.unwrap_or(1), 0, rows, 0, cols),
    };
    let (src, len_elems) = match &held {
        Weight::Packed(f, b) if f.name() == "bf16" => (Source::Bf16(b), b.len() / 2),
        Weight::Packed(f, b) if f.name() == "f16" => (Source::F16(b), b.len() / 2),
        Weight::Packed(f, b) => (Source::Form(*f, b), f.elements(b.len())),
        Weight::Floats(t) => {
            let v = t.floats().map_err(|e| e.to_string())?;
            (Source::Floats(v), v.len())
        }
        Weight::Filed(..) => unreachable!("filed weights materialized above"),
    };
    // Pre-sliced shares already hold only `[e_cnt, r_cnt, c_cnt]`.
    let packed = if share.is_some() && len_elems == e_cnt * r_cnt * c_cnt {
        repack_2d(src, c_cnt, [0, e_cnt * r_cnt, 0, c_cnt], target)
    } else if e_cnt == 1 || (r0 == 0 && r_cnt == rows) {
        repack_2d(
            src,
            cols,
            [e0 * rows + r0, e_cnt * r_cnt, c0, c_cnt],
            target,
        )
    } else {
        (e0..e0 + e_cnt)
            .flat_map(|ei| repack_2d(src, cols, [ei * rows + r0, r_cnt, c0, c_cnt], target))
            .collect()
    };
    Ok(Weight::Packed(target, packed))
}

/// Packs a `[r_cnt, c_cnt]` window into `target` in parallel.
fn repack_2d(
    src: Source<'_>,
    stride: usize,
    [r0, r_cnt, c0, c_cnt]: [usize; 4],
    target: &'static dyn Load,
) -> Vec<u8> {
    if r_cnt == 0 || c_cnt == 0 {
        return Vec::new();
    }
    if target.bytes(0) != 0 || !c_cnt.is_multiple_of(target.block()) {
        let mut all = vec![0.0f32; r_cnt * c_cnt];
        for r in 0..r_cnt {
            src.row(r0 + r, c0, stride, &mut all[r * c_cnt..(r + 1) * c_cnt]);
        }
        return target.pack(&all);
    }
    let row_out = target.bytes(c_cnt);
    let mut out = vec![0u8; r_cnt * row_out];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(r_cnt);
    let direct_mxfp8 = target.name() == "mxfp8" && c_cnt.is_multiple_of(32);
    // Dynamic row chunks keep fast and slow cores balanced.
    let tile = (r_cnt / (threads * 4)).clamp(1, 64);
    let queue = std::sync::Mutex::new(out.chunks_mut(tile * row_out).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let queue = &queue;
            scope.spawn(move || {
                let mut buf = Vec::new();
                while let Some((ci, chunk)) = queue.lock().unwrap().next() {
                    let start_r = r0 + ci * tile;
                    let count_r = chunk.len() / row_out;
                    if direct_mxfp8 {
                        for (dr, row_dst) in chunk.chunks_exact_mut(row_out).enumerate() {
                            src.pack_mxfp8_row(start_r + dr, c0, stride, c_cnt, row_dst);
                        }
                        continue;
                    }
                    let batch = (65_536 / c_cnt.max(1)).clamp(1, count_r);
                    buf.resize(batch * c_cnt, 0.0);
                    for (bi, out_blk) in chunk.chunks_mut(batch * row_out).enumerate() {
                        let take = out_blk.len() / row_out;
                        let floats = &mut buf[..take * c_cnt];
                        for (dr, dst) in floats.chunks_exact_mut(c_cnt).enumerate() {
                            src.row(start_r + bi * batch + dr, c0, stride, dst);
                        }
                        out_blk.copy_from_slice(&target.pack(floats));
                    }
                }
            });
        }
    });
    out
}

struct OverlayStream {
    inner: Box<dyn Stream>,
    orig_count: usize,
    plan: tessera_overlay::Plan,
}

impl Stream for OverlayStream {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let adj = |at: u32| {
            (!self.plan.needs_whole(at as usize))
                .then(|| shares(at))
                .flatten()
        };
        self.inner.stream(&adj, &mut |at, w| {
            let w = self.plan.stream_weight(at as usize, w, shares(at))?;
            take(at, w)
        })?;
        self.plan.stream_extra(self.orig_count, shares, take)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }
}

/// Applies `specs` to `bundle` by float merge or graph rewrite.
pub fn apply_overlays(
    mut bundle: Bundle,
    specs: &[tessera_overlay::OverlaySpec],
) -> Result<Bundle, Failure> {
    if specs.is_empty() {
        return Ok(bundle);
    }
    // A twin keeps the head bytes from before overlays.
    if bundle.graph.weights.iter().any(|w| w.is_twin()) {
        return Err("overlays after --head-screen".into());
    }
    let orig_count = bundle.graph.weights.len();
    let pins = bundle.pins.unwrap_or_else(|| Pins::all(BF16_FORM));
    let planned = tessera_overlay::plan(&bundle.graph, pins, specs, |stem| {
        if let Some(idx) = crate::names::match_weight(&bundle.graph, stem) {
            return vec![(idx, tessera_overlay::merge::SliceOp::Full)];
        }
        tessera_overlay::flux2_targets(stem)
            .into_iter()
            .filter_map(|(t, op)| crate::names::match_weight(&bundle.graph, &t).map(|i| (i, op)))
            .collect()
    })?;
    if !planned.graph_ops.is_empty() {
        bundle.graph = tessera_engine::apply_overlays(&bundle.graph, &planned.graph_ops)?;
    }
    bundle.pins = Some(planned.pins.clone());
    bundle.weights = match bundle.weights {
        Weights::Held(mut held) => {
            planned.apply_held(&mut held)?;
            Weights::Held(held)
        }
        Weights::Streamed(inner) => Weights::Streamed(Box::new(OverlayStream {
            inner,
            orig_count,
            plan: planned,
        })),
    };
    Ok(bundle)
}
