//! Multithreaded weight merging for float and half tensors.

use std::error::Error;
use tessera_engine::{Bf16, F16, Tensor, Weight, WeightShare};

type Failure = Box<dyn Error + Send + Sync>;

/// Row remapping when an overlay maps onto a split target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceOp {
    Full,
    Third(usize),
    SwapHalves,
}

/// Which matrix side a spectral subspace `Q` multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Output side: `W' = W + alpha * Q (Q^T W)`.
    Left,
    /// Input side: `W' = W + alpha * (W Q) Q^T`.
    Right,
}

/// Decoded low-rank factor tensors for `scale * B A`.
pub(crate) struct LowRankData {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
    pub scale: f32,
    pub op: SliceOp,
}

/// Decoded LoKR factors for `scale * (w1 ⊗ w2)`.
pub(crate) struct LokrData {
    pub w1: Vec<f32>,
    pub w1_cols: usize,
    pub w2: Vec<f32>,
    pub w2_rows: usize,
    pub w2_cols: usize,
    pub scale: f32,
    pub op: SliceOp,
}

/// Decoded overlay operation ready to merge into one tensor.
pub(crate) enum LoadedTerm {
    LowRank(LowRankData),
    Lokr(LokrData),
    Spectral {
        q: Vec<f32>,
        rank: usize,
        alpha: f32,
        side: Side,
    },
    Diff {
        values: Vec<f32>,
        scale: f32,
    },
    Replace {
        values: Vec<f32>,
    },
}

/// Transposes a row-major `[rows, cols]` matrix into `[cols, rows]`.
pub(crate) fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c * rows + r] = row[c];
        }
    }
    out
}

/// Slices a row-major buffer along `share.axis`.
pub(crate) fn slice_grid<T: Copy>(
    src: &[T],
    shape: &[usize],
    elem: usize,
    share: WeightShare,
) -> (Vec<usize>, Vec<T>) {
    let mut out_shape = shape.to_vec();
    let axis = share.axis as usize;
    if share.outer.is_some() || axis >= shape.len() {
        return (out_shape, src.to_vec());
    }
    let outer: usize = shape[..axis].iter().product();
    let stride = shape[axis + 1..].iter().product::<usize>() * elem;
    let axis_len = shape[axis];
    let mut out = Vec::with_capacity(outer * share.count * stride);
    for o in 0..outer {
        let base = (o * axis_len + share.first) * stride;
        out.extend_from_slice(&src[base..base + share.count * stride]);
    }
    out_shape[axis] = share.count;
    (out_shape, out)
}

#[inline]
pub(crate) fn source_row(op: SliceOp, row: usize, out_rows: usize) -> usize {
    match op {
        SliceOp::Full => row,
        SliceOp::Third(part) => part * out_rows + row,
        SliceOp::SwapHalves => {
            let half = out_rows / 2;
            if row < half { row + half } else { row - half }
        }
    }
}

/// Accumulates one low-rank term into up to four rows.
fn add_lowrank(
    tile: &mut [f32],
    rows: usize,
    in_cols: usize,
    row_base: usize,
    out_rows: usize,
    lr: &LowRankData,
) {
    let (a, b, rank, scale, op) = (&lr.a, &lr.b, lr.rank, lr.scale, lr.op);
    if rows == 4 {
        let [b0, b1, b2, b3] = [
            source_row(op, row_base, out_rows) * rank,
            source_row(op, row_base + 1, out_rows) * rank,
            source_row(op, row_base + 2, out_rows) * rank,
            source_row(op, row_base + 3, out_rows) * rank,
        ];
        let (r01, r23) = tile.split_at_mut(2 * in_cols);
        let (r0, r1) = r01.split_at_mut(in_cols);
        let (r2, r3) = r23.split_at_mut(in_cols);
        for k in 0..rank {
            let [s0, s1, s2, s3] = [
                b[b0 + k] * scale,
                b[b1 + k] * scale,
                b[b2 + k] * scale,
                b[b3 + k] * scale,
            ];
            let a_row = &a[k * in_cols..(k + 1) * in_cols];
            for c in 0..in_cols {
                let av = a_row[c];
                r0[c] += s0 * av;
                r1[c] += s1 * av;
                r2[c] += s2 * av;
                r3[c] += s3 * av;
            }
        }
        return;
    }
    for i in 0..rows {
        let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
        let b_off = source_row(op, row_base + i, out_rows) * rank;
        for k in 0..rank {
            let s = b[b_off + k] * scale;
            let a_row = &a[k * in_cols..(k + 1) * in_cols];
            for c in 0..in_cols {
                dst[c] += s * a_row[c];
            }
        }
    }
}

/// Accumulates one LoKR Kronecker term into a strip of rows.
fn add_lokr(
    tile: &mut [f32],
    rows: usize,
    in_cols: usize,
    row_base: usize,
    out_rows: usize,
    lk: &LokrData,
) {
    for i in 0..rows {
        let sr = source_row(lk.op, row_base + i, out_rows);
        let w1_row = &lk.w1[(sr / lk.w2_rows) * lk.w1_cols..][..lk.w1_cols];
        let w2_row = &lk.w2[(sr % lk.w2_rows) * lk.w2_cols..][..lk.w2_cols];
        let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
        for (j1, &v1) in w1_row.iter().enumerate() {
            let s = v1 * lk.scale;
            let chunk = &mut dst[j1 * lk.w2_cols..(j1 + 1) * lk.w2_cols];
            for (d, &v2) in chunk.iter_mut().zip(w2_row) {
                *d += s * v2;
            }
        }
    }
}

/// Applies local terms to a contiguous strip of rows.
fn apply_strip(
    tile: &mut [f32],
    rows: usize,
    in_cols: usize,
    row_base: usize,
    out_rows: usize,
    terms: &[LoadedTerm],
) {
    for term in terms {
        match term {
            LoadedTerm::LowRank(lr) => add_lowrank(tile, rows, in_cols, row_base, out_rows, lr),
            LoadedTerm::Lokr(lk) => add_lokr(tile, rows, in_cols, row_base, out_rows, lk),
            LoadedTerm::Spectral {
                q,
                rank,
                alpha,
                side: Side::Right,
            } => {
                let mut proj = vec![0.0f32; *rank];
                for i in 0..rows {
                    let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
                    proj.fill(0.0);
                    for c in 0..in_cols {
                        let wv = dst[c];
                        for k in 0..*rank {
                            proj[k] += wv * q[c * rank + k];
                        }
                    }
                    for c in 0..in_cols {
                        let mut acc = 0.0f32;
                        for k in 0..*rank {
                            acc += proj[k] * *alpha * q[c * rank + k];
                        }
                        dst[c] += acc;
                    }
                }
            }
            LoadedTerm::Spectral {
                side: Side::Left, ..
            } => {}
            LoadedTerm::Diff { values, scale } => {
                let start = row_base * in_cols;
                for (dst, &v) in tile[..rows * in_cols]
                    .iter_mut()
                    .zip(&values[start..start + rows * in_cols])
                {
                    *dst += *scale * v;
                }
            }
            LoadedTerm::Replace { values } => {
                let start = row_base * in_cols;
                tile[..rows * in_cols].copy_from_slice(&values[start..start + rows * in_cols]);
            }
        }
    }
}

fn worker_count(out_rows: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(out_rows.div_ceil(16).max(1))
}

/// Computes `Q^T W` across row chunks in parallel.
fn project_rows<T: Sync>(
    data: &[T],
    out_rows: usize,
    in_cols: usize,
    row_stride: usize,
    q: &[f32],
    rank: usize,
    widen: impl Fn(&[T], &mut [f32]) + Sync,
) -> Vec<f32> {
    let threads = worker_count(out_rows);
    let rows_per = out_rows.div_ceil(threads);
    let widen = &widen;
    let partials: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (chunk_idx, chunk) in data.chunks(rows_per * row_stride).enumerate() {
            let start_row = chunk_idx * rows_per;
            handles.push(scope.spawn(move || {
                let rows = chunk.len() / row_stride;
                let mut m = vec![0.0f32; rank * in_cols];
                let mut buf = vec![0.0f32; in_cols];
                for r in 0..rows {
                    widen(&chunk[r * row_stride..(r + 1) * row_stride], &mut buf);
                    let q_row = &q[(start_row + r) * rank..(start_row + r + 1) * rank];
                    for k in 0..rank {
                        let qv = q_row[k];
                        let m_row = &mut m[k * in_cols..(k + 1) * in_cols];
                        for c in 0..in_cols {
                            m_row[c] += qv * buf[c];
                        }
                    }
                }
                m
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("project"))
            .collect()
    });
    let mut total = vec![0.0f32; rank * in_cols];
    for p in partials {
        for (dst, v) in total.iter_mut().zip(p) {
            *dst += v;
        }
    }
    total
}

#[inline]
fn widen_half(bytes: &[u8], dst: &mut [f32], bf16: bool) {
    let pairs = bytes.as_chunks::<2>().0;
    if bf16 {
        for (o, b) in dst.iter_mut().zip(pairs) {
            *o = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        }
    } else {
        for (o, b) in dst.iter_mut().zip(pairs) {
            *o = f32::from(F16(u16::from_le_bytes(*b)));
        }
    }
}

#[inline]
fn narrow_half(src: &[f32], bytes: &mut [u8], bf16: bool) {
    let pairs = bytes.as_chunks_mut::<2>().0;
    if bf16 {
        for (b, &v) in pairs.iter_mut().zip(src) {
            *b = Bf16::from(v).0.to_le_bytes();
        }
    } else {
        for (b, &v) in pairs.iter_mut().zip(src) {
            *b = F16::from(v).0.to_le_bytes();
        }
    }
}

/// Applies local terms to a matrix in parallel.
fn apply_matrix<T: Send>(
    data: &mut [T],
    out_rows: usize,
    in_cols: usize,
    row_stride: usize,
    terms: &[LoadedTerm],
    run_strip: impl Fn(&mut [T], usize, usize, usize, usize, &[LoadedTerm]) + Sync,
) {
    if terms.is_empty() {
        return;
    }
    let threads = worker_count(out_rows);
    let rows_per = out_rows.div_ceil(threads);
    let run_strip = &run_strip;
    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in data.chunks_mut(rows_per * row_stride).enumerate() {
            let start_row = chunk_idx * rows_per;
            scope.spawn(move || {
                let rows = chunk.len() / row_stride;
                run_strip(chunk, rows, in_cols, start_row, out_rows, terms);
            });
        }
    });
}

fn run_f32_chunk(
    chunk: &mut [f32],
    rows: usize,
    in_cols: usize,
    start_row: usize,
    out_rows: usize,
    terms: &[LoadedTerm],
) {
    let mut r = 0;
    while r < rows {
        let take = (rows - r).min(4);
        let slice = &mut chunk[r * in_cols..(r + take) * in_cols];
        apply_strip(slice, take, in_cols, start_row + r, out_rows, terms);
        r += take;
    }
}

fn run_half_chunk(
    chunk: &mut [u8],
    rows: usize,
    in_cols: usize,
    start_row: usize,
    out_rows: usize,
    terms: &[LoadedTerm],
    bf16: bool,
) {
    let row_bytes = in_cols * 2;
    let mut tile = vec![0.0f32; 4 * in_cols];
    let mut r = 0;
    while r < rows {
        let take = (rows - r).min(4);
        let span = &mut chunk[r * row_bytes..(r + take) * row_bytes];
        let buf = &mut tile[..take * in_cols];
        widen_half(span, buf, bf16);
        apply_strip(buf, take, in_cols, start_row + r, out_rows, terms);
        narrow_half(buf, span, bf16);
        r += take;
    }
}

/// Runs terms in order around left-sided spectral passes.
fn merge_2d<T: Send + Sync>(
    data: &mut [T],
    out_rows: usize,
    in_cols: usize,
    row_stride: usize,
    terms: &[LoadedTerm],
    widen: impl Fn(&[T], &mut [f32]) + Sync,
    run_strip: impl Fn(&mut [T], usize, usize, usize, usize, &[LoadedTerm]) + Sync,
) {
    let mut start = 0;
    for (idx, term) in terms.iter().enumerate() {
        if let LoadedTerm::Spectral {
            q,
            rank,
            alpha,
            side: Side::Left,
        } = term
        {
            apply_matrix(
                data,
                out_rows,
                in_cols,
                row_stride,
                &terms[start..idx],
                &run_strip,
            );
            let proj = project_rows(data, out_rows, in_cols, row_stride, q, *rank, &widen);
            let lr = LoadedTerm::LowRank(LowRankData {
                a: proj,
                b: q.clone(),
                rank: *rank,
                scale: *alpha,
                op: SliceOp::Full,
            });
            apply_matrix(data, out_rows, in_cols, row_stride, &[lr], &run_strip);
            start = idx + 1;
        }
    }
    apply_matrix(
        data,
        out_rows,
        in_cols,
        row_stride,
        &terms[start..],
        &run_strip,
    );
}

/// Merges terms into an f32 weight tensor in parallel.
pub(crate) fn merge_floats(w: &mut [f32], shape: &[usize], terms: &[LoadedTerm]) {
    if shape.len() != 2 {
        for term in terms {
            match term {
                LoadedTerm::Diff { values, scale } => {
                    for (dst, &v) in w.iter_mut().zip(values) {
                        *dst += *scale * v;
                    }
                }
                LoadedTerm::Replace { values } => w.copy_from_slice(values),
                _ => {}
            }
        }
        return;
    }
    merge_2d(
        w,
        shape[0],
        shape[1],
        shape[1],
        terms,
        |s, d| d.copy_from_slice(s),
        run_f32_chunk,
    );
}

/// Merges terms into packed BF16 or F16 weight bytes.
pub(crate) fn merge_packed(raw: &mut [u8], shape: &[usize], terms: &[LoadedTerm], bf16: bool) {
    if shape.len() != 2 {
        let mut buf = vec![0.0f32; raw.len() / 2];
        widen_half(raw, &mut buf, bf16);
        merge_floats(&mut buf, shape, terms);
        narrow_half(&buf, raw, bf16);
        return;
    }
    merge_2d(
        raw,
        shape[0],
        shape[1],
        shape[1] * 2,
        terms,
        |s, d| widen_half(s, d, bf16),
        |c, r, cols, sr, or, t| run_half_chunk(c, r, cols, sr, or, t, bf16),
    );
}

/// Merges `terms` into a float `Weight`, slicing for `share`.
pub(crate) fn merge_weight(
    w: Weight,
    shape: &[usize],
    terms: &[LoadedTerm],
    share: Option<WeightShare>,
) -> Result<Weight, Failure> {
    let reads = tessera_frontend_settings::current_reads();
    let w = match w.held(reads)? {
        Some(held) => held,
        None => w,
    };
    match w {
        Weight::Floats(tensor) => {
            let mut vals = tensor.floats()?.to_vec();
            merge_floats(&mut vals, shape, terms);
            let (s, vals) = match share {
                Some(sh) => slice_grid(&vals, shape, 1, sh),
                None => (shape.to_vec(), vals),
            };
            Ok(Weight::Floats(Tensor::f32(s, vals)))
        }
        Weight::Packed(form, mut raw) => {
            let bf16 = match form.name() {
                "bf16" => true,
                "f16" => false,
                other => {
                    return Err(
                        format!("overlay float merge requires F32/BF16/F16, got {other}").into(),
                    );
                }
            };
            merge_packed(&mut raw, shape, terms, bf16);
            let raw = match share {
                Some(sh) => slice_grid(&raw, shape, 2, sh).1,
                None => raw,
            };
            Ok(Weight::Packed(form, raw))
        }
        Weight::Filed(_, _) => unreachable!("held above"),
    }
}

impl crate::Plan {
    /// Whether `at` must be streamed unsharded before float merging.
    pub fn needs_whole(&self, at: usize) -> bool {
        self.float_terms.contains_key(&at)
    }

    /// Applies planned replacements and float merges to one weight.
    pub fn stream_weight(
        &self,
        at: usize,
        mut w: Weight,
        share: Option<WeightShare>,
    ) -> Result<Weight, Failure> {
        if let Some((file, name)) = self.replaces.get(&at) {
            let vals = self.files[*file].floats(name)?;
            let shape = &self.shapes[at];
            if self.float_terms.contains_key(&at) {
                w = Weight::Floats(Tensor::f32(shape.clone(), vals));
            } else {
                let (s, v) = share.map_or_else(
                    || (shape.clone(), vals.clone()),
                    |sh| slice_grid(&vals, shape, 1, sh),
                );
                return Ok(Weight::Floats(Tensor::f32(s, v)));
            }
        }
        if let Some(terms) = self.float_terms.get(&at) {
            let loaded = crate::load_terms(&self.files, terms)?;
            return merge_weight(w, &self.shapes[at], &loaded, share);
        }
        Ok(w)
    }

    /// Streams appended graph-overlay weights starting at `orig_count`.
    pub fn stream_extra(
        &self,
        orig_count: usize,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        for (i, src) in self.extra.iter().enumerate() {
            let at = (orig_count + i) as u32;
            let (shape, vals) = src.load(&self.files)?;
            let (s, v) = shares(at).map_or_else(
                || (shape.clone(), vals.clone()),
                |sh| slice_grid(&vals, &shape, 1, sh),
            );
            take(at, Weight::Floats(Tensor::f32(s, v)))?;
        }
        Ok(())
    }

    /// Applies planned replacements, float merges and extra weights.
    pub fn apply_held(&self, held: &mut Vec<Weight>) -> Result<(), Failure> {
        for (at, (file, name)) in &self.replaces {
            let vals = self.files[*file].floats(name)?;
            held[*at] = Weight::Floats(Tensor::f32(self.shapes[*at].clone(), vals));
        }
        for (at, terms) in &self.float_terms {
            let loaded = crate::load_terms(&self.files, terms)?;
            let prev = std::mem::replace(
                &mut held[*at],
                Weight::Floats(Tensor::f32(vec![0], Vec::new())),
            );
            held[*at] = merge_weight(prev, &self.shapes[*at], &loaded, None)?;
        }
        for src in &self.extra {
            let (s, v) = src.load(&self.files)?;
            held.push(Weight::Floats(Tensor::f32(s, v)));
        }
        Ok(())
    }
}
