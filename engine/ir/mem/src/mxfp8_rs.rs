//! MXFP8 rows times one f32 scale per row.

use crate::form::{Form, Read, form};
use crate::mxfp8_tile::headed_form;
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
    crate::mxfp8_tile::headed_dims(bytes, MAGIC, BLOCK, total)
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

/// Tiles of original FP8 codes, followed by F32 row scales.
pub fn assemble_tiled(cols: usize, codes: &[u8], scales: &[f32]) -> Vec<u8> {
    let rows = scales.len();
    assert_eq!(rows * cols, codes.len());
    let mut out = crate::mxfp8_tile::assemble(rows, cols, |r, blocks| {
        let row = &codes[r * cols..(r + 1) * cols];
        for (dst, src) in blocks.iter_mut().zip(row.as_chunks::<BLOCK>().0) {
            dst[0] = UNIT;
            dst[1..].copy_from_slice(src);
        }
    });
    out[..4].copy_from_slice(&TILE_MAGIC.to_le_bytes());
    out.resize(tile_scales_at(rows, cols), 0);
    for scale in scales {
        out.extend_from_slice(&scale.to_le_bytes());
    }
    out
}

const TILE_MAGIC: u32 = u32::from_le_bytes(*b"MXTR");

fn tile_scales_at(rows: usize, cols: usize) -> usize {
    crate::mxfp8_tile::HEAD + (rows * (cols / BLOCK) * BLOCK_BYTES).next_multiple_of(16)
}

fn tile_total(rows: usize, cols: usize) -> usize {
    tile_scales_at(rows, cols) + rows * 4
}

fn tile_dims(bytes: &[u8]) -> Option<(usize, usize)> {
    crate::mxfp8_tile::headed_dims(bytes, TILE_MAGIC, crate::mxfp8_tile::STEP, tile_total)
}

/// Per-row FP8 with BF16 scales, as Ideogram 4.6 stores weights.
fn quantize(shape: &[usize], data: &[f32], pack: fn(usize, &[u8], &[f32]) -> Vec<u8>) -> Vec<u8> {
    let cols = *shape.last().expect("a shape");
    let mut codes = Vec::with_capacity(data.len());
    let mut scales = Vec::with_capacity(data.len() / cols.max(1));
    for row in data.chunks(cols) {
        let top = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let scale = f32::from(Bf16::from(if top > 0.0 { top / 448.0 } else { 1.0 }));
        codes.extend(row.iter().map(|x| E4M3::from(x / scale).0));
        scales.push(scale);
    }
    pack(cols, &codes, &scales)
}

fn flat_at(_: usize, _: usize, i: usize) -> (usize, usize) {
    let at = HEAD + i / BLOCK * BLOCK_BYTES;
    (at + 1 + i % BLOCK, at)
}

fn tile_at(rows: usize, cols: usize, i: usize) -> (usize, usize) {
    crate::mxfp8_tile::place(rows, cols, i / cols, i % cols)
}

macro_rules! row_form {
    ($form:ident, $name:expr, $head:expr, $dims:path, $total:path, $offset:path, $element:path, $pack:path, $width:expr) => {
        pub struct $form;
        impl Form for $form {
            headed_form!($head, $dims);

            fn name(&self) -> &'static str {
                $name
            }
            fn bytes(&self, elements: usize) -> usize {
                // A flat shape needs room for the narrowest accepted rows.
                $total(elements.div_ceil($width), $width)
            }
            fn align(&self) -> usize {
                ALIGN
            }
            fn block(&self) -> usize {
                BLOCK
            }
            fn bytes_shape(&self, shape: &[usize]) -> usize {
                match *shape {
                    [r, c] if c.is_multiple_of($width) => $total(r, c),
                    _ => self.bytes(shape.iter().product()),
                }
            }
            fn element_bytes(&self) -> f64 {
                BLOCK_BYTES as f64 / BLOCK as f64
            }
            fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
                quantize(shape, data, $pack)
            }
            fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
                let (r, c) = $dims(bytes).expect("valid row-scaled FP8 header");
                let (code, scale) = $element(r, c, index);
                let at = $offset(r, c) + index / c * 4;
                let row = f32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
                f32::from(E8M0(bytes[scale])) * f32::from(E4M3(bytes[code])) * row
            }
        }
    };
}
row_form!(
    Mxfp8Rs, NAME, HEAD, dims, total, scales_at, flat_at, assemble, BLOCK
);
row_form!(
    Mxfp8TileRs,
    "mxfp8_tile_rs",
    crate::mxfp8_tile::HEAD,
    tile_dims,
    tile_total,
    tile_scales_at,
    tile_at,
    assemble_tiled,
    crate::mxfp8_tile::STEP
);

form!("mxfp8_rs" => Mxfp8Rs);
form!("mxfp8_tile_rs" => Mxfp8TileRs);
