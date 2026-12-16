//! LoKr, LoHa and DoRA deltas, applied by float merges only.

use crate::merge::{LowRankData, SliceOp, add_lowrank, deal, source_row, split_rows};
use crate::{Failure, OverlayFile};
use tessera_checkpoint::Error as CpError;

/// One side of a LoKr product.
#[derive(Clone, Debug, PartialEq)]
pub enum Half {
    Whole(String),
    /// Factors `a b` and their rank.
    Pair(String, String, usize),
}

impl Half {
    pub(crate) fn rank(&self) -> Option<usize> {
        match self {
            Self::Whole(_) => None,
            Self::Pair(_, _, rank) => Some(*rank),
        }
    }

    fn names(&self) -> Vec<&str> {
        match self {
            Self::Whole(w) => vec![w],
            Self::Pair(a, b, _) => vec![a, b],
        }
    }

    /// The side as a row-major `[rows, cols]` matrix.
    fn load(&self, file: &OverlayFile, [rows, cols]: [usize; 2]) -> Result<Vec<f32>, CpError> {
        match self {
            Self::Whole(w) => file.floats(w),
            Self::Pair(a, b, rank) => {
                let (a, b) = (file.floats(a)?, file.floats(b)?);
                Ok(matmul(&a, &b, [rows, *rank, cols]))
            }
        }
    }
}

/// `a [m, k]` times `b [k, n]`, row-major.
fn matmul(a: &[f32], b: &[f32], [m, k, n]: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        let row = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let v = a[i * k + p];
            for (dst, &w) in row.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *dst += v * w;
            }
        }
    }
    out
}

/// How factors rebuild a weight delta.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    /// `b a`, a LoRA pair under a DoRA magnitude.
    LowRank { a: String, b: String, rank: usize },
    /// LoKr `kron(w1, w2)`, sides `d1` and `d2` in size.
    Kron {
        w1: Half,
        w2: Half,
        d1: [usize; 2],
        d2: [usize; 2],
    },
    /// LoHa `(w1[0] w1[1]) * (w2[0] w2[1])`, element by element.
    Hadamard {
        w1: [String; 2],
        w2: [String; 2],
        ranks: [usize; 2],
    },
}

/// The side a DoRA magnitude normalises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// One norm per output row, as PEFT and LyCORIS `wd_on_out`.
    Rows,
    /// One norm per input column.
    Cols,
}

/// A delta only a float merge applies, with optional DoRA.
#[derive(Clone, Debug, PartialEq)]
pub struct Adapter {
    pub delta: Delta,
    /// The DoRA magnitude tensor and the side it scales.
    pub dora: Option<(String, Axis)>,
    /// Rows and columns of the delta.
    pub dims: [usize; 2],
    pub scale: f32,
}

impl Adapter {
    /// The adapter type, for messages.
    pub fn kind(&self) -> &'static str {
        match self.delta {
            Delta::LowRank { .. } => "DoRA",
            Delta::Kron { .. } => "LoKr",
            Delta::Hadamard { .. } => "LoHa",
        }
    }

    /// Every tensor the adapter reads.
    pub(crate) fn tensors(&self) -> Vec<&str> {
        let mut out = match &self.delta {
            Delta::LowRank { a, b, .. } => vec![a.as_str(), b],
            Delta::Kron { w1, w2, .. } => [w1.names(), w2.names()].concat(),
            Delta::Hadamard { w1, w2, .. } => {
                [w1, w2].into_iter().flatten().map(String::as_str).collect()
            }
        };
        out.extend(self.dora.as_ref().map(|(m, _)| m.as_str()));
        out
    }

    /// Reads the factors for a merge into rows by `op`.
    pub(crate) fn load(&self, file: &OverlayFile, op: SliceOp) -> Result<Loaded, CpError> {
        let rebuild = match &self.delta {
            Delta::LowRank { a, b, rank } => Rebuild::LowRank(LowRankData {
                a: file.floats(a)?,
                b: file.floats(b)?,
                rank: *rank,
                scale: self.scale,
                op,
            }),
            Delta::Kron { w1, w2, d1, d2 } => Rebuild::Kron {
                w1: w1.load(file, *d1)?,
                w2: w2.load(file, *d2)?,
                d1: *d1,
                d2: *d2,
            },
            Delta::Hadamard { w1, w2, ranks } => Rebuild::Hadamard {
                w1: [file.floats(&w1[0])?, file.floats(&w1[1])?],
                w2: [file.floats(&w2[0])?, file.floats(&w2[1])?],
                ranks: *ranks,
            },
        };
        let dora = match &self.dora {
            Some((name, axis)) => Some(Dora {
                magnitude: file.floats(name)?,
                axis: *axis,
                factor: Vec::new(),
            }),
            None => None,
        };
        Ok(Loaded {
            rebuild,
            scale: self.scale,
            op,
            dora,
        })
    }
}

enum Rebuild {
    LowRank(LowRankData),
    Kron {
        w1: Vec<f32>,
        w2: Vec<f32>,
        d1: [usize; 2],
        d2: [usize; 2],
    },
    Hadamard {
        w1: [Vec<f32>; 2],
        w2: [Vec<f32>; 2],
        ranks: [usize; 2],
    },
}

struct Dora {
    magnitude: Vec<f32>,
    axis: Axis,
    /// Magnitude over the norm, per target row or column.
    factor: Vec<f32>,
}

/// An adapter ready to merge into one weight.
pub(crate) struct Loaded {
    rebuild: Rebuild,
    scale: f32,
    op: SliceOp,
    dora: Option<Dora>,
}

/// The delta row for target `row`, if covered.
fn source(op: SliceOp, row: usize, out_rows: usize) -> Option<usize> {
    match op {
        SliceOp::IntoThird(part) => {
            let third = out_rows / 3;
            (row >= part * third && row < (part + 1) * third).then(|| row - part * third)
        }
        _ => Some(source_row(op, row, out_rows)),
    }
}

impl Loaded {
    /// Adds `scale` times the delta to `rows` rows of `tile`.
    fn add(&self, tile: &mut [f32], rows: usize, in_cols: usize, row_base: usize, out_rows: usize) {
        if let Rebuild::LowRank(lr) = &self.rebuild {
            add_lowrank(tile, rows, in_cols, row_base, out_rows, lr);
            return;
        }
        let mut sides = [vec![0.0f32; in_cols], vec![0.0f32; in_cols]];
        for i in 0..rows {
            let Some(r) = source(self.op, row_base + i, out_rows) else {
                continue;
            };
            let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
            match &self.rebuild {
                Rebuild::LowRank(_) => unreachable!("handled above"),
                Rebuild::Kron { w1, w2, d1, d2 } => {
                    let [_, b] = *d1;
                    let [c, d] = *d2;
                    let (one, two) = (&w1[(r / c) * b..][..b], &w2[(r % c) * d..][..d]);
                    for (j, &u) in one.iter().enumerate() {
                        let s = self.scale * u;
                        for (out, &v) in dst[j * d..(j + 1) * d].iter_mut().zip(two) {
                            *out += s * v;
                        }
                    }
                }
                Rebuild::Hadamard { w1, w2, ranks } => {
                    for (side, (pair, rank)) in
                        sides.iter_mut().zip([(w1, ranks[0]), (w2, ranks[1])])
                    {
                        side.fill(0.0);
                        for k in 0..rank {
                            let u = pair[0][r * rank + k];
                            let row = &pair[1][k * in_cols..(k + 1) * in_cols];
                            for (out, &v) in side.iter_mut().zip(row) {
                                *out += u * v;
                            }
                        }
                    }
                    for ((out, &p), &q) in dst.iter_mut().zip(&sides[0]).zip(&sides[1]) {
                        *out += self.scale * p * q;
                    }
                }
            }
        }
    }

    /// Adds the delta, then rescales by the DoRA factors.
    pub(crate) fn apply(
        &self,
        tile: &mut [f32],
        rows: usize,
        in_cols: usize,
        row_base: usize,
        out_rows: usize,
    ) {
        self.add(tile, rows, in_cols, row_base, out_rows);
        let Some(dora) = &self.dora else {
            return;
        };
        for i in 0..rows {
            if source(self.op, row_base + i, out_rows).is_none() {
                continue;
            }
            let dst = &mut tile[i * in_cols..(i + 1) * in_cols];
            match dora.axis {
                Axis::Rows => {
                    let f = dora.factor[row_base + i];
                    dst.iter_mut().for_each(|v| *v *= f);
                }
                Axis::Cols => {
                    for (v, &f) in dst.iter_mut().zip(&dora.factor) {
                        *v *= f;
                    }
                }
            }
        }
    }

    /// Sets the DoRA factors from the weight before any term.
    pub(crate) fn measure<T: Sync>(
        &mut self,
        data: &[T],
        [out_rows, in_cols, row_stride]: [usize; 3],
        widen: &(impl Fn(&[T], &mut [f32]) + Sync),
    ) -> Result<(), Failure> {
        if self.dora.is_none() {
            return Ok(());
        }
        let (rows_per, threads) = split_rows(out_rows);
        let chunks = data.chunks(rows_per * row_stride).enumerate().collect();
        let this = &*self;
        // Row norms and column partial sums, both in f64.
        let parts = deal(chunks, threads, |(at, chunk): (usize, &[T])| {
            let rows = chunk.len() / row_stride;
            let mut tile = vec![0.0f32; in_cols];
            let mut sums = (Vec::with_capacity(rows), vec![0.0f64; in_cols]);
            for i in 0..rows {
                let row = at * rows_per + i;
                widen(&chunk[i * row_stride..(i + 1) * row_stride], &mut tile);
                this.add(&mut tile, 1, in_cols, row, out_rows);
                let squares = tile.iter().map(|&v| f64::from(v) * f64::from(v));
                if source(this.op, row, out_rows).is_none() {
                    sums.0.push(0.0);
                } else if this.dora.as_ref().is_some_and(|d| d.axis == Axis::Rows) {
                    sums.0.push(squares.sum::<f64>());
                } else {
                    sums.0.push(0.0);
                    sums.1.iter_mut().zip(squares).for_each(|(s, q)| *s += q);
                }
            }
            sums
        });
        let dora = self.dora.as_mut().expect("checked above");
        let mut norms = Vec::with_capacity(out_rows);
        let mut columns = vec![0.0f64; in_cols];
        for (rows, cols) in parts {
            norms.extend(rows);
            columns.iter_mut().zip(cols).for_each(|(s, c)| *s += c);
        }
        dora.factor = match dora.axis {
            Axis::Rows => {
                let mut factor = vec![1.0f32; out_rows];
                for (row, f) in factor.iter_mut().enumerate() {
                    if let Some(src) = source(self.op, row, out_rows) {
                        *f = ratio(dora.magnitude[src], norms[row], "row", row)?;
                    }
                }
                factor
            }
            Axis::Cols => {
                let pairs = dora.magnitude.iter().zip(&columns).enumerate();
                let ratios = pairs.map(|(at, (&m, &n))| ratio(m, n, "column", at));
                ratios.collect::<Result<_, _>>()?
            }
        };
        Ok(())
    }
}

/// `magnitude` over the norm whose square is `squares`.
fn ratio(magnitude: f32, squares: f64, side: &str, at: usize) -> Result<f32, Failure> {
    if squares == 0.0 || !squares.is_finite() {
        return Err(format!("DoRA {side} {at} has a zero or non-finite norm").into());
    }
    Ok((f64::from(magnitude) / squares.sqrt()) as f32)
}
