//! LyCORIS LoKR Kronecker-product overlay parsing and factor loading.

use crate::merge::{LokrData, SliceOp};
use crate::{EntryKind, Failure, MetaAlpha, OverlayFile, Source, scalar_tensor};
use tessera_checkpoint::Error as CpError;

/// Storage form for one LoKR factor matrix.
#[derive(Clone, Debug)]
pub enum FactorKind {
    Full(String),
    Decomposed { a: String, b: String, rank: usize },
}

/// One factor matrix in a LoKR Kronecker product `w1 ⊗ w2`.
#[derive(Clone, Debug)]
pub struct LokrFactor {
    pub kind: FactorKind,
    pub dims: [usize; 2],
}

impl LokrFactor {
    pub fn rows(&self) -> usize {
        self.dims[0]
    }

    pub fn cols(&self) -> usize {
        self.dims[1]
    }

    pub fn rank(&self) -> Option<usize> {
        match &self.kind {
            FactorKind::Full(_) => None,
            FactorKind::Decomposed { rank, .. } => Some(*rank),
        }
    }

    /// Loads this factor as a row-major `[rows, cols]` f32 matrix.
    pub(crate) fn load(&self, file: &OverlayFile) -> Result<Vec<f32>, CpError> {
        let [rows, cols] = self.dims;
        match &self.kind {
            FactorKind::Full(name) => file.floats(name),
            FactorKind::Decomposed { a, b, rank } => {
                let (fa, fb) = (file.floats(a)?, file.floats(b)?);
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    let a_row = &fa[r * rank..(r + 1) * rank];
                    for k in 0..*rank {
                        let av = a_row[k];
                        let b_row = &fb[k * cols..(k + 1) * cols];
                        for c in 0..cols {
                            dst[c] += av * b_row[c];
                        }
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Validated LoKR Kronecker term targeting one base weight.
#[derive(Clone, Debug)]
pub struct LokrTerm {
    pub file: usize,
    pub w1: LokrFactor,
    pub w2: LokrFactor,
    pub in_dim: usize,
    pub out_rows: usize,
    pub scale: f32,
    pub op: SliceOp,
}

impl LokrTerm {
    pub(crate) fn load(&self, files: &[OverlayFile]) -> Result<LokrData, CpError> {
        let f = &files[self.file];
        Ok(LokrData {
            w1: self.w1.load(f)?,
            w1_cols: self.w1.cols(),
            w2: self.w2.load(f)?,
            w2_rows: self.w2.rows(),
            w2_cols: self.w2.cols(),
            scale: self.scale,
            op: self.op,
        })
    }
}

#[derive(Default)]
pub(crate) struct RawLokr {
    pub w1: Option<String>,
    pub w1_a: Option<String>,
    pub w1_b: Option<String>,
    pub w2: Option<String>,
    pub w2_a: Option<String>,
    pub w2_b: Option<String>,
}

impl RawLokr {
    pub fn any(&self) -> bool {
        self.w1.is_some()
            || self.w1_a.is_some()
            || self.w1_b.is_some()
            || self.w2.is_some()
            || self.w2_a.is_some()
            || self.w2_b.is_some()
    }
}

fn parse_factor(
    src: &Source,
    stem: &str,
    tag: &str,
    full: Option<&str>,
    a: Option<&str>,
    b: Option<&str>,
) -> Result<LokrFactor, Failure> {
    if let Some(name) = full {
        if a.is_some() || b.is_some() {
            return Err(format!("ambiguous LoKR {tag} tensors for `{stem}`").into());
        }
        let sh = src.shape(name).unwrap_or_default();
        if sh.len() != 2 || sh[0] == 0 || sh[1] == 0 {
            return Err(format!("invalid LoKR {tag} shape for `{stem}`: {sh:?}").into());
        }
        return Ok(LokrFactor {
            kind: FactorKind::Full(name.to_string()),
            dims: [sh[0], sh[1]],
        });
    }
    let (Some(a), Some(b)) = (a, b) else {
        return Err(format!("missing LoKR {tag} tensors for `{stem}`").into());
    };
    let a_sh = src.shape(a).unwrap_or_default();
    let b_sh = src.shape(b).unwrap_or_default();
    if a_sh.len() != 2 || b_sh.len() != 2 || a_sh[1] == 0 || a_sh[1] != b_sh[0] {
        return Err(
            format!("invalid LoKR {tag} shapes for `{stem}`: a={a_sh:?}, b={b_sh:?}").into(),
        );
    }
    Ok(LokrFactor {
        kind: FactorKind::Decomposed {
            a: a.to_string(),
            b: b.to_string(),
            rank: a_sh[1],
        },
        dims: [a_sh[0], b_sh[1]],
    })
}

pub(crate) fn parse_lokr(
    src: &Source,
    stem: &str,
    raw: &RawLokr,
    alpha_key: Option<&str>,
    meta: &MetaAlpha,
    spec_scale: f32,
) -> Result<EntryKind, Failure> {
    let w1 = parse_factor(
        src,
        stem,
        "w1",
        raw.w1.as_deref(),
        raw.w1_a.as_deref(),
        raw.w1_b.as_deref(),
    )?;
    let w2 = parse_factor(
        src,
        stem,
        "w2",
        raw.w2.as_deref(),
        raw.w2_a.as_deref(),
        raw.w2_b.as_deref(),
    )?;
    let out_dim = w1
        .rows()
        .checked_mul(w2.rows())
        .ok_or("LoKR out_dim overflow")?;
    let in_dim = w1
        .cols()
        .checked_mul(w2.cols())
        .ok_or("LoKR in_dim overflow")?;
    let scale = match w2.rank().or_else(|| w1.rank()) {
        None => spec_scale,
        Some(rank) => {
            let alpha = match alpha_key {
                Some(name) => scalar_tensor(src, name)?,
                None => meta.alpha_for(stem).unwrap_or(rank as f32),
            };
            let denom = if meta.rslora {
                (rank as f32).sqrt()
            } else {
                rank as f32
            };
            spec_scale * alpha / denom
        }
    };
    Ok(EntryKind::Lokr {
        w1,
        w2,
        in_dim,
        out_dim,
        scale,
    })
}
