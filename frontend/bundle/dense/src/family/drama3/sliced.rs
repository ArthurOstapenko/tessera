//! Shared offer wrapper and row-sliced head offer for Drama-3.

use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, RawSpan, Slice, Stored};
use tessera_engine::Filed;

type Read<T> = std::result::Result<T, CpError>;

/// Thin `Offer` delegating to a shared `Arc<dyn Offer>`.
pub(crate) struct ArcOffer(pub(crate) Arc<dyn Offer>);

impl Offer for ArcOffer {
    fn slices(&self) -> Vec<Slice> {
        self.0.slices()
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.0.mixed_widths(name)
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        self.0.floats(name)
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        self.0.float_rows(name, rows)
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        self.0.packed(name)
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        self.0.packed_rows(name, rows)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.0.filed(name)
    }
    fn raw_span(&self, name: &str) -> Read<Option<RawSpan>> {
        self.0.raw_span(name)
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.0.i64s(name)
    }
    fn notes(&self) -> Vec<String> {
        self.0.notes()
    }
    fn origin(&self) -> Option<String> {
        self.0.origin()
    }
    fn max_readers(&self) -> usize {
        self.0.max_readers()
    }
}

fn row_runs(ids: &[u32]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &id in ids {
        let row = id as usize;
        match runs.last_mut() {
            Some((s, c)) if *s + *c == row => *c += 1,
            _ => runs.push((row, 1)),
        }
    }
    runs
}

/// Slices one 2D matrix to selected rows padded to `padded_rows`.
pub(crate) struct SlicedHeadOffer {
    inner: Box<dyn Offer>,
    target: String,
    runs: Vec<(usize, usize)>,
    valid_rows: usize,
    padded_rows: usize,
    cols: usize,
    stored: Stored,
    slices: Vec<Slice>,
}

impl SlicedHeadOffer {
    /// Slices `target` to sorted `ids`, zero-padded to `padded_rows`.
    pub(crate) fn wrap(
        inner: Box<dyn Offer>,
        target: &str,
        ids: &[u32],
        padded_rows: usize,
    ) -> Result<Box<dyn Offer>, Box<dyn std::error::Error + Send + Sync>> {
        let mut slices = inner.slices();
        let Some(entry) = slices.iter_mut().find(|s| s.name == target) else {
            return Err(format!("{target}: missing from checkpoint offer").into());
        };
        if entry.shape.len() != 2 {
            return Err(format!("{target}: expected 2D shape, got {:?}", entry.shape).into());
        }
        let (rows, cols, stored) = (entry.shape[0], entry.shape[1], entry.stored);
        if ids.is_empty() || padded_rows < ids.len() {
            return Err(format!("{target}: invalid sliced head rows {padded_rows}").into());
        }
        if ids.iter().any(|&id| id as usize >= rows) {
            return Err(format!("{target}: candidate id out of bounds for {rows} rows").into());
        }
        entry.shape = vec![padded_rows, cols];
        Ok(Box::new(Self {
            inner,
            target: target.into(),
            runs: row_runs(ids),
            valid_rows: ids.len(),
            padded_rows,
            cols,
            stored,
            slices,
        }))
    }

    /// Slices `target` to its leading `0..count` rows.
    pub(crate) fn wrap_prefix(
        inner: Box<dyn Offer>,
        target: &str,
        count: usize,
    ) -> Result<Box<dyn Offer>, Box<dyn std::error::Error + Send + Sync>> {
        let ids: Vec<u32> = (0..count as u32).collect();
        Self::wrap(inner, target, &ids, count)
    }

    fn read_packed_slice(&self) -> Read<Vec<u8>> {
        let mut out = Vec::new();
        for &(first, count) in &self.runs {
            out.extend_from_slice(&self.inner.packed_rows(&self.target, (first, count))?);
        }
        let row_bytes = out.len() / self.valid_rows;
        if self.padded_rows > self.valid_rows {
            out.resize(self.padded_rows * row_bytes, 0);
        }
        Ok(out)
    }

    fn read_float_slice(&self) -> Read<Vec<f32>> {
        let mut out = Vec::with_capacity(self.padded_rows * self.cols);
        for &(first, count) in &self.runs {
            if let Ok(chunk) = self.inner.float_rows(&self.target, (first, count)) {
                out.extend_from_slice(&chunk);
                continue;
            }
            let raw = self.inner.packed_rows(&self.target, (first, count))?;
            match self.stored {
                Stored::Form(form) => out.extend_from_slice(&form.unpack_all(&raw)),
                Stored::Other => {
                    return Err(CpError::DType(format!(
                        "{} cannot widen format",
                        self.target
                    )));
                }
            }
        }
        out.resize(self.padded_rows * self.cols, 0.0);
        Ok(out)
    }
}

impl Offer for SlicedHeadOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        match name == self.target {
            true => self.read_float_slice(),
            false => self.inner.floats(name),
        }
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        if name != self.target {
            return self.inner.float_rows(name, rows);
        }
        let all = self.read_float_slice()?;
        let (s, e) = (rows.0 * self.cols, (rows.0 + rows.1) * self.cols);
        Ok(all[s..e].to_vec())
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match name == self.target {
            true => self.read_packed_slice(),
            false => self.inner.packed(name),
        }
    }
    fn max_readers(&self) -> usize {
        self.inner.max_readers()
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if name != self.target {
            return self.inner.packed_rows(name, rows);
        }
        let all = self.read_packed_slice()?;
        let row_bytes = all.len() / self.padded_rows;
        Ok(all[rows.0 * row_bytes..(rows.0 + rows.1) * row_bytes].to_vec())
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        self.inner.mixed_widths(name)
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        match name == self.target {
            true => None,
            false => self.inner.filed(name),
        }
    }
    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }
}
