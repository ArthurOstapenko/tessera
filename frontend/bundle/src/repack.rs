//! Generic Pins-driven load-time weight repacking for streamed bundles.

use crate::names::Rule;
use crate::{Failure, Stream, numbered};
use tessera_checkpoint::Offer;
use tessera_engine::form::{Load, named};
use tessera_engine::mxfp8::{
    pack_mxfp8_bf16, pack_mxfp8_f16, pack_mxfp8_f32, pack_mxfp8_scalar, widen_f16,
};
use tessera_engine::{DimExpr, Graph, PathSeg, Pins, Reads, Weight};

/// Target form and 2D matrix alignment for load-time repacking.
#[derive(Clone, Copy)]
pub(crate) struct Repack {
    pub form: &'static dyn Load,
    /// Required `[rows, cols]` divisibility for 2D weights.
    pub align: [usize; 2],
    /// Minimum column count for 2D weights.
    pub min_cols: usize,
}

impl Repack {
    fn new(form: &'static dyn Load, align: [usize; 2], min_cols: usize) -> Self {
        Self {
            form,
            align,
            min_cols,
        }
    }

    fn named(name: &str, align: [usize; 2], min_cols: usize) -> Option<Self> {
        Some(Self::new(named(name)?, align, min_cols))
    }

    /// Repack into `form` using its own storage block alignment.
    #[cfg(test)]
    pub(crate) fn into(form: &'static dyn Load) -> Self {
        Self::new(form, [1, form.align()], 0)
    }

    /// Repack into MXFP8 with `fast_mm` tile alignment.
    pub(crate) fn mxfp8() -> Option<Self> {
        Self::named("mxfp8", [16, 256], 0)
    }

    /// Repack body weights into MXFP8 with 32-element block alignment.
    pub(crate) fn mxfp8_body() -> Option<Self> {
        Self::named("mxfp8", [16, 32], 256)
    }

    /// Repack into INT4_G32 with `fast_mm` and `fast_gemv` alignment.
    pub(crate) fn int4_g32() -> Option<Self> {
        Self::named("int4_g32", [16, 256], 0)
    }

    /// Repack into Q4_0 with its native 32-element block alignment.
    pub(crate) fn q4_0() -> Option<Self> {
        let form = named("q4_0")?;
        Some(Self::new(form, [1, form.align().max(1)], 0))
    }

    /// First candidate policy whose alignment fits `dims`.
    pub(crate) fn first_fit(candidates: &[Option<Self>], dims: [usize; 2]) -> Option<Self> {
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

/// Fixed 2D `[rows, cols]` shape of a weight, if static.
pub(crate) fn fixed_2d(graph: &Graph, shape: &[DimExpr]) -> Option<[usize; 2]> {
    if shape.len() != 2 {
        return None;
    }
    let val = |d: &DimExpr| d.value(&graph.dims, &|_| None).map(|n| n as usize);
    Some([val(&shape[0])?, val(&shape[1])?])
}

/// Resolves checkpoint pins, upgrading selected float weights.
pub(crate) fn pins(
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
        let upgrade = (matches!(name, "bf16" | "f32" | "f16")
            && c.parts.is_empty()
            && c.rows.is_none())
        .then(|| fixed_2d(graph, &w.ty.shape.0))
        .flatten()
        .and_then(|dims| pick(&w.path, dims).filter(|t| name != t.form.name() && t.fits(dims)));
        match upgrade {
            Some(t) => forms.push(t.form),
            None => forms.push(crate::form(slice.stored, !c.parts.is_empty())?),
        }
    }
    Ok(crate::gguf::pins(graph, &forms, layers))
}

/// Streamed weights from any `Offer`, repacking weights to match `pins`.
pub(crate) struct Streamed {
    pub(crate) graph: Graph,
    pub(crate) offer: Box<dyn Offer>,
    pub(crate) rules: Vec<Rule>,
    pub(crate) pins: Pins,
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

/// Streams weights from `offer`, repacking any weight whose pin differs.
pub(crate) fn stream(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[Rule],
    pins: &Pins,
    shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    numbered(graph, offer, &[rules], shares, &mut |at, w| {
        let weight = &graph.weights[at as usize];
        let want = pins.form(&weight.path);
        let dims = fixed_2d(graph, &weight.ty.shape.0);
        let repacked = repack_weight(w, dims, shares(at), want)?;
        take(at, repacked)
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
            let weight = &self.graph.weights[at as usize];
            let want = self.pins.form(&weight.path);
            let dims = fixed_2d(&self.graph, &weight.ty.shape.0);
            take(at, repack_weight(w, dims, shares(at), want)?)
        })
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        self.inner.i64s(name)
    }
}

fn keep_float(path: &[PathSeg]) -> bool {
    matches!(path.last(), Some(PathSeg::Field(f)) if f == "router")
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
            let loaded = named(other)
                .filter(|f| f.packs())
                .ok_or_else(|| format!("unsupported --head-dtype `{other}`"))?;
            Ok(Repack::new(loaded, [1, loaded.align().max(1)], 0))
        }
    }
}

/// Repacks matching float 2D weights using `pick`.
fn repack_matching(
    mut bundle: crate::Bundle,
    ranks: usize,
    pick: impl Fn(usize, &[PathSeg]) -> Option<Repack>,
) -> Result<crate::Bundle, Failure> {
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
            .filter(|target| {
                matches!(src.name(), "bf16" | "f32" | "f16")
                    && src.name() != target.form.name()
                    && fixed_2d(&bundle.graph, &w.ty.shape.0).is_some_and(|[r, c]| {
                        let block = target.form.block();
                        target.fits([r, c])
                            && r.is_multiple_of(target.align[0] * ranks)
                            && (block <= 1 || c.is_multiple_of(block * ranks))
                    })
            })
            .map_or(src, |target| target.form);
        forms.push(next);
    }
    let rebuilt = crate::gguf::pins(&bundle.graph, &forms, layers);
    pins.weights = rebuilt.weights;
    pins.named = rebuilt.named;
    bundle.weights = match bundle.weights {
        crate::Weights::Streamed(inner) => crate::Weights::Streamed(Box::new(RepackStream {
            inner,
            graph: bundle.graph.clone(),
            pins: pins.clone(),
        })),
        crate::Weights::Held(all) => {
            let mut out = Vec::with_capacity(all.len());
            for (at, w) in all.into_iter().enumerate() {
                let weight = &bundle.graph.weights[at];
                let want = pins.form(&weight.path);
                let dims = fixed_2d(&bundle.graph, &weight.ty.shape.0);
                out.push(repack_weight(w, dims, None, want)?);
            }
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
        match *self {
            Source::Bf16(bytes) => {
                let raw = &bytes[first * 2..(first + dst.len()) * 2];
                for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *o = f32::from_bits(u32::from(u16::from_le_bytes(pair)) << 16);
                }
            }
            Source::F16(bytes) => {
                let raw = &bytes[first * 2..(first + dst.len()) * 2];
                for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *o = widen_f16(u16::from_le_bytes(pair));
                }
            }
            Source::Floats(vals) => {
                dst.copy_from_slice(&vals[first..first + dst.len()]);
            }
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
        match *self {
            Source::Bf16(bytes) => pack_mxfp8_bf16(&bytes[first * 2..(first + c_cnt) * 2], out),
            Source::F16(bytes) => pack_mxfp8_f16(&bytes[first * 2..(first + c_cnt) * 2], out),
            Source::Floats(vals) => pack_mxfp8_f32(&vals[first..first + c_cnt], out),
            Source::Form(form, bytes) => {
                let mut vals = [0.0f32; 32];
                for (b, dst) in out.as_chunks_mut::<33>().0.iter_mut().enumerate() {
                    let base = first + b * 32;
                    for (i, o) in vals.iter_mut().enumerate() {
                        *o = form.unpack(bytes, base + i);
                    }
                    pack_mxfp8_scalar(&vals, dst);
                }
            }
        }
    }
}

/// Repacks a 2D weight slice into `target` across CPU threads.
pub(crate) fn repack_weight(
    w: Weight,
    dims: Option<[usize; 2]>,
    share: Option<tessera_engine::WeightShare>,
    target: &'static dyn Load,
) -> Result<Weight, Failure> {
    if !target.packs() {
        return Ok(w);
    }
    let same = match &w {
        Weight::Floats(_) => target.name() == "f32",
        Weight::Packed(src, _) | Weight::Filed(src, _) => src.name() == target.name(),
    };
    if same {
        return Ok(w);
    }
    let held = match w.held(Reads::default())? {
        Some(loaded) => loaded,
        None => w,
    };
    let Some([rows, cols]) = dims else {
        return Ok(held);
    };
    let (r0, r_cnt, c0, c_cnt) = match share {
        Some(s) if s.outer.is_none() && s.axis == 0 => (s.first, s.count, 0, cols),
        Some(s) if s.outer.is_none() && s.axis == 1 => (0, rows, s.first, s.count),
        _ => (0, rows, 0, cols),
    };
    let (src, len_elems) = match &held {
        Weight::Packed(form, bytes) if form.name() == "bf16" => {
            (Source::Bf16(bytes), bytes.len() / 2)
        }
        Weight::Packed(form, bytes) if form.name() == "f16" => {
            (Source::F16(bytes), bytes.len() / 2)
        }
        Weight::Packed(form, bytes) => (Source::Form(*form, bytes), form.elements(bytes.len())),
        Weight::Floats(t) => {
            let vals = t.floats().map_err(|e| e.to_string())?;
            (Source::Floats(vals), vals.len())
        }
        Weight::Filed(..) => unreachable!("filed weights materialized above"),
    };
    // Pre-sliced shares already hold only `[r_cnt, c_cnt]`.
    let (r0, c0, stride) = if share.is_some() && len_elems == r_cnt * c_cnt {
        (0, 0, c_cnt)
    } else {
        (r0, c0, cols)
    };
    Ok(Weight::Packed(
        target,
        repack_2d(src, stride, [r0, r_cnt, c0, c_cnt], target),
    ))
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
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some((ci, chunk)) = next else {
                        break;
                    };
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
                    let mut done = 0;
                    while done < count_r {
                        let take = batch.min(count_r - done);
                        let floats = &mut buf[..take * c_cnt];
                        for dr in 0..take {
                            let dst = &mut floats[dr * c_cnt..(dr + 1) * c_cnt];
                            src.row(start_r + done + dr, c0, stride, dst);
                        }
                        let packed = target.pack(floats);
                        chunk[done * row_out..(done + take) * row_out].copy_from_slice(&packed);
                        done += take;
                    }
                }
            });
        }
    });
    out
}
