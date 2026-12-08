//! Compact host-side 2D embedding table (`Packed` or widened `F32`).

use std::error::Error;
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::storage::Form;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Row-indexed host embedding table, packed when row-aligned.
pub(crate) enum HostRows {
    Packed {
        form: &'static dyn Form,
        bytes: Vec<u8>,
        row_bytes: usize,
        rows: usize,
        cols: usize,
    },
    Floats {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl HostRows {
    /// Loads a 2D embedding table from `offer`.
    pub(crate) fn load(offer: &dyn Offer, name: &str) -> Result<Self> {
        let slices = offer.slices();
        let Some(s) = slices.iter().find(|s| s.name == name) else {
            return Err(format!("{name}: missing host embedding table").into());
        };
        if s.shape.len() != 2 {
            return Err(format!("{name}: expected 2D table, got {:?}", s.shape).into());
        }
        let (rows, cols) = (s.shape[0], s.shape[1]);
        if let Stored::Form(form) = s.stored
            && cols.is_multiple_of(form.block())
        {
            let row_bytes = form.bytes(cols);
            let bytes = offer.packed(name)?;
            if bytes.len() == rows * row_bytes {
                return Ok(Self::Packed {
                    form,
                    bytes,
                    row_bytes,
                    rows,
                    cols,
                });
            }
        }
        let data = offer.floats(name)?;
        Ok(Self::Floats { data, rows, cols })
    }

    /// Column width of each row.
    pub(crate) fn cols(&self) -> usize {
        match self {
            Self::Packed { cols, .. } | Self::Floats { cols, .. } => *cols,
        }
    }

    /// Unpacks `row` into a new `f32` vector.
    pub(crate) fn unpack_row(&self, row: usize) -> Vec<f32> {
        match self {
            Self::Packed {
                form,
                bytes,
                row_bytes,
                rows,
                ..
            } => {
                let r = row.min(rows.saturating_sub(1));
                form.unpack_all(&bytes[r * row_bytes..(r + 1) * row_bytes])
            }
            Self::Floats { data, rows, cols } => {
                let r = row.min(rows.saturating_sub(1));
                data[r * cols..(r + 1) * cols].to_vec()
            }
        }
    }

    /// Adds row `idx` elementwise into `dst`.
    pub(crate) fn add_into(&self, idx: usize, dst: &mut [f32]) {
        match self {
            Self::Packed {
                form,
                bytes,
                row_bytes,
                rows,
                ..
            } => {
                let r = idx.min(rows.saturating_sub(1));
                let row = form.unpack_all(&bytes[r * row_bytes..(r + 1) * row_bytes]);
                for (d, s) in dst.iter_mut().zip(&row) {
                    *d += *s;
                }
            }
            Self::Floats { data, rows, cols } => {
                let r = idx.min(rows.saturating_sub(1));
                for (d, s) in dst.iter_mut().zip(&data[r * cols..(r + 1) * cols]) {
                    *d += *s;
                }
            }
        }
    }
}
