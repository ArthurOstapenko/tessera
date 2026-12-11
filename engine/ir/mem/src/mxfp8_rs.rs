//! MXFP8 rows times one f32 scale per row.

use crate::form::{Form, Read, form};
use tessera_graph::{Bf16, DType, E4M3, E8M0};

/// Form name in registries and plans.
pub const NAME: &str = "mxfp8_rs";
/// Header: magic, rows, cols, then zeros to keep line alignment.
pub const HEAD: usize = 256;
/// The E8M0 byte of a unit block scale.
const UNIT: u8 = 127;
/// Header tag `"MXRS"` in little-endian.
const MAGIC: u32 = 0x5352_584D;
const BLOCK: usize = 32;
const BLOCK_BYTES: usize = 33;
/// Row length multiple, which bounds the scale bytes.
const ALIGN: usize = 256;

/// Row scales start here, past blocks padded to 16 bytes.
fn scales_at(rows: usize, cols: usize) -> usize {
    HEAD + (rows * (cols / BLOCK) * BLOCK_BYTES).next_multiple_of(16)
}

fn total(rows: usize, cols: usize) -> usize {
    scales_at(rows, cols) + rows * 4
}

/// `(rows, cols)` from a valid header.
pub fn dims(bytes: &[u8]) -> Option<(usize, usize)> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    if word(0)? != MAGIC {
        return None;
    }
    let (rows, cols) = (word(4)? as usize, word(8)? as usize);
    (cols.is_multiple_of(BLOCK) && bytes.len() == total(rows, cols)).then_some((rows, cols))
}

/// E4M3 `codes` of `scales.len()` rows, each times its scale.
pub fn assemble(cols: usize, codes: &[u8], scales: &[f32]) -> Vec<u8> {
    let rows = scales.len();
    assert!(cols.is_multiple_of(BLOCK), "{NAME}: {cols} columns");
    assert_eq!(codes.len(), rows * cols, "{NAME}: code count");
    let mut out = vec![0u8; total(rows, cols)];
    for (at, v) in [MAGIC, rows as u32, cols as u32].into_iter().enumerate() {
        out[at * 4..at * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let body = &mut out[HEAD..HEAD + rows * (cols / BLOCK) * BLOCK_BYTES];
    let (slots, _) = body.as_chunks_mut::<BLOCK_BYTES>();
    for (slot, src) in slots.iter_mut().zip(codes.as_chunks::<BLOCK>().0) {
        slot[0] = UNIT;
        slot[1..].copy_from_slice(src);
    }
    let at = scales_at(rows, cols);
    for (dst, s) in out[at..].as_chunks_mut::<4>().0.iter_mut().zip(scales) {
        *dst = s.to_le_bytes();
    }
    out
}

/// Per-row FP8 weight form (`mxfp8_rs`).
pub struct Mxfp8Rs;

impl Form for Mxfp8Rs {
    fn name(&self) -> &'static str {
        NAME
    }

    /// An upper bound: every row `ALIGN` wide.
    fn bytes(&self, elements: usize) -> usize {
        total(elements.div_ceil(ALIGN), ALIGN)
    }

    fn align(&self) -> usize {
        ALIGN
    }

    fn block(&self) -> usize {
        BLOCK
    }

    fn bytes_shape(&self, shape: &[usize]) -> usize {
        match *shape {
            [rows, cols] if cols.is_multiple_of(BLOCK) => total(rows, cols),
            _ => self.bytes(shape.iter().product()),
        }
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn count(&self, bytes: &[u8]) -> Option<usize> {
        dims(bytes).map(|(rows, cols)| rows * cols)
    }

    fn read(&self) -> Read {
        Read::Decode
    }

    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        bytes > HEAD && bytes <= self.bytes(elements)
    }

    fn checks_bytes(&self) -> bool {
        true
    }

    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        self.count(bytes) == Some(elements)
    }

    fn narrow(&self) -> bool {
        true
    }

    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        match (shape, dims(bytes)) {
            (&[rows, cols], Some(got)) => got == (rows, cols),
            (&[len], Some((rows, cols))) => len == rows * cols,
            _ => false,
        }
    }

    fn element_bytes(&self) -> f64 {
        BLOCK_BYTES as f64 / BLOCK as f64
    }

    fn pack(&self, data: &[f32]) -> Vec<u8> {
        self.pack_shape(&[1, data.len()], data)
    }

    /// Per-row FP8 with BF16 scales, as Ideogram 4.6 stores weights.
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        let cols = *shape.last().expect("a shape");
        let mut codes = Vec::with_capacity(data.len());
        let mut scales = Vec::with_capacity(data.len() / cols.max(1));
        for row in data.chunks(cols) {
            let top = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let scale = f32::from(Bf16::from(if top > 0.0 { top / 448.0 } else { 1.0 }));
            codes.extend(row.iter().map(|x| E4M3::from(x / scale).0));
            scales.push(scale);
        }
        assemble(cols, &codes, &scales)
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (rows, cols) = dims(bytes).expect("valid mxfp8_rs header");
        let at = HEAD + index / BLOCK * BLOCK_BYTES;
        let s_at = scales_at(rows, cols) + index / cols * 4;
        let scale = f32::from_le_bytes(bytes[s_at..s_at + 4].try_into().expect("4 bytes"));
        f32::from(E8M0(bytes[at])) * f32::from(E4M3(bytes[at + 1 + index % BLOCK])) * scale
    }

    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let count = self.count(bytes).expect("valid mxfp8_rs header");
        (0..count).map(|i| self.unpack(bytes, i)).collect()
    }

    fn share(&self, _: &[u8], _: [usize; 3], _: [usize; 2]) -> Option<Vec<u8>> {
        None
    }

    fn shares(&self, _: &[usize], _: usize, _: usize) -> bool {
        false
    }
}

form!(Mxfp8Rs);
