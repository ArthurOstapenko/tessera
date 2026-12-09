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

    /// Packed storage form, if row bytes are stored packed.
    pub(crate) fn packed_form(&self) -> Option<&'static dyn Form> {
        match self {
            Self::Packed { form, .. } => Some(*form),
            Self::Floats { .. } => None,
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

    /// Unpacks `row` into `dst`, avoiding allocations for BF16 rows.
    pub(crate) fn unpack_into(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Packed {
                form,
                bytes,
                row_bytes,
                rows,
                cols,
            } => {
                let r = row.min(rows.saturating_sub(1));
                let slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                if form.name() == "bf16" && slice.len() == *cols * 2 {
                    for (out, pair) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                        *out = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                    }
                } else {
                    dst.copy_from_slice(&form.unpack_all(slice));
                }
            }
            Self::Floats { data, rows, cols } => {
                let r = row.min(rows.saturating_sub(1));
                dst.copy_from_slice(&data[r * cols..(r + 1) * cols]);
            }
        }
    }

    /// Adds `row` into `dst` and scales each element by `scale`.
    pub(crate) fn add_scaled_into(&self, row: usize, dst: &mut [f32], scale: f32) {
        match self {
            Self::Packed {
                form,
                bytes,
                row_bytes,
                rows,
                cols,
            } => {
                let r = row.min(rows.saturating_sub(1));
                let slice = &bytes[r * row_bytes..(r + 1) * row_bytes];
                if form.name() == "bf16" && slice.len() == *cols * 2 {
                    for (out, pair) in dst.iter_mut().zip(slice.as_chunks::<2>().0) {
                        let v = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
                        *out = (*out + v) * scale;
                    }
                } else {
                    for (out, v) in dst.iter_mut().zip(form.unpack_all(slice)) {
                        *out = (*out + v) * scale;
                    }
                }
            }
            Self::Floats { data, rows, cols } => {
                let r = row.min(rows.saturating_sub(1));
                for (out, &v) in dst.iter_mut().zip(&data[r * cols..(r + 1) * cols]) {
                    *out = (*out + v) * scale;
                }
            }
        }
    }

    /// Adds row `idx` elementwise into `dst`.
    pub(crate) fn add_into(&self, idx: usize, dst: &mut [f32]) {
        self.add_scaled_into(idx, dst, 1.0);
    }
}
