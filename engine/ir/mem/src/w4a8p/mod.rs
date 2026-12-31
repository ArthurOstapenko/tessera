//! Planar W4A8 weights: header, S4 codes, tiled E4M3 scales.

use crate::form::{Form, Read, form};
use crate::mxfp8::HEADER;
use tessera_graph::{DType, E4M3};

/// Elements sharing one E4M3 scale.
pub const BLOCK: usize = 128;
const TILE: usize = 128;

/// Planar W4A8 form matching `conv.s8_g128_fp8`.
pub struct W4a8p;

/// Registered `w4a8p` storage form (alias `w4a8_g128p`).
pub const W4A8P: W4a8p = W4a8p;

form!("w4a8p", "w4a8_g128p" => W4A8P);

fn layout_bytes(experts: usize, rows: usize, cols: usize) -> Option<usize> {
    if !cols.is_multiple_of(BLOCK) {
        return None;
    }
    let codes = experts.checked_mul(rows)?.checked_mul(cols / 2)?;
    let scales = experts
        .checked_mul(rows.div_ceil(TILE))?
        .checked_mul(cols / BLOCK)?
        .checked_mul(TILE)?;
    HEADER.checked_add(codes)?.checked_add(scales)
}

fn header_dims(bytes: &[u8], exact: bool) -> Option<[usize; 3]> {
    let raw = bytes.get(..24)?;
    let read = |at: usize| -> Option<usize> {
        let word: [u8; 8] = raw[at..at + 8].try_into().ok()?;
        usize::try_from(u64::from_le_bytes(word)).ok()
    };
    let [e, r, c] = [read(0)?, read(8)?, read(16)?];
    let want = layout_bytes(e, r, c)?;
    let ok = if exact {
        bytes.len() == want
    } else {
        bytes.len() >= want
    };
    ok.then_some([e, r, c])
}

fn pack_tensor(data: &[f32], [experts, rows, cols]: [usize; 3]) -> Vec<u8> {
    assert!(cols.is_multiple_of(BLOCK), "w4a8p cols must align to 128");
    let total = experts * rows * cols;
    assert_eq!(data.len(), total, "w4a8p element count mismatch");
    let (tiles, groups) = (rows.div_ceil(TILE), cols / BLOCK);
    let code_bytes = total / 2;
    let mut out = vec![0u8; HEADER + code_bytes + experts * tiles * groups * TILE];
    out[0..8].copy_from_slice(&(experts as u64).to_le_bytes());
    out[8..16].copy_from_slice(&(rows as u64).to_le_bytes());
    out[16..24].copy_from_slice(&(cols as u64).to_le_bytes());
    let (codes, scales) = out[HEADER..].split_at_mut(code_bytes);
    for e in 0..experts {
        for r in 0..rows {
            let src_row = &data[(e * rows + r) * cols..(e * rows + r + 1) * cols];
            let dst_row = &mut codes[(e * rows + r) * (cols / 2)..][..cols / 2];
            let (tile, lane) = (r / TILE, r % TILE);
            for g in 0..groups {
                let blk = &src_row[g * BLOCK..(g + 1) * BLOCK];
                let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let raw_scale = E4M3::from((amax / 7.0).min(448.0));
                let stored: f32 = raw_scale.into();
                scales[((e * tiles + tile) * groups + g) * TILE + lane] = raw_scale.0;
                if stored == 0.0 {
                    continue;
                }
                let inv = 1.0 / stored;
                let dst_blk = &mut dst_row[g * (BLOCK / 2)..(g + 1) * (BLOCK / 2)];
                for (slot, pair) in dst_blk.iter_mut().zip(blk.as_chunks::<2>().0) {
                    let q0 = (pair[0] * inv).round_ties_even().clamp(-8.0, 7.0) as i8;
                    let q1 = (pair[1] * inv).round_ties_even().clamp(-8.0, 7.0) as i8;
                    *slot = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
                }
            }
        }
    }
    out
}

#[inline]
fn decode_s4(byte: u8, hi: bool) -> f32 {
    let nib = if hi { byte >> 4 } else { byte & 0x0f };
    f32::from(((nib << 4) as i8) >> 4)
}

impl Form for W4a8p {
    crate::form::element!("w4a8p", F32, Decode);
    fn narrow(&self) -> bool {
        true
    }
    fn block(&self) -> usize {
        BLOCK
    }
    fn bytes(&self, elements: usize) -> usize {
        HEADER + elements.div_ceil(BLOCK) * (BLOCK / 2 + TILE)
    }
    fn bytes_shape(&self, shape: &[usize]) -> usize {
        let dims = match *shape {
            [e, r, c] => Some([e, r, c]),
            [r, c] => Some([1, r, c]),
            [c] => Some([1, 1, c]),
            _ => None,
        };
        if let Some([e, r, c]) = dims
            && let Some(bytes) = layout_bytes(e, r, c)
        {
            return bytes;
        }
        let elements = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        elements.map_or(usize::MAX, |n| self.bytes(n))
    }
    fn checks_bytes(&self) -> bool {
        true
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let [e, r, c] = header_dims(bytes, true)?;
        e.checked_mul(r)?.checked_mul(c)
    }
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        let min = HEADER + elements.div_ceil(BLOCK) * (BLOCK / 2 + 1);
        bytes >= min && bytes <= self.bytes(elements)
    }
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        self.count(bytes) == Some(elements)
    }
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let Some([e, r, c]) = header_dims(bytes, true) else {
            return false;
        };
        match *shape {
            [se, sr, sc] => [se, sr, sc] == [e, r, c],
            [sr, sc] => [1, sr, sc] == [e, r, c],
            [sc] => [1, 1, sc] == [e, r, c],
            _ => false,
        }
    }
    fn offset(&self, index: usize) -> usize {
        assert_eq!(index, 0, "w4a8p has no flat byte offset without shape");
        0
    }
    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(HEADER) / (BLOCK / 2 + TILE) * BLOCK
    }
    fn element_bytes(&self) -> f64 {
        (BLOCK / 2 + 1) as f64 / BLOCK as f64
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let [e, r, c] = header_dims(bytes, false).expect("valid w4a8p buffer");
        let total = e * r * c;
        assert!(index < total, "w4a8p index out of range");
        let (codes, scales) = bytes[HEADER..].split_at(total / 2);
        let (row_idx, col) = (index / c, index % c);
        let (ex, row) = (row_idx / r, row_idx % r);
        let (tiles, groups) = (r.div_ceil(TILE), c / BLOCK);
        let s_idx = ((ex * tiles + row / TILE) * groups + col / BLOCK) * TILE + (row % TILE);
        f32::from(E4M3(scales[s_idx])) * decode_s4(codes[index / 2], (index & 1) != 0)
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let [e, r, c] = header_dims(bytes, false).expect("valid w4a8p buffer");
        let (codes, scales) = bytes[HEADER..].split_at(e * r * c / 2);
        let (tiles, groups) = (r.div_ceil(TILE), c / BLOCK);
        let mut out = Vec::with_capacity(e * r * c);
        for ex in 0..e {
            for row in 0..r {
                let (tile, lane) = (row / TILE, row % TILE);
                let row_codes = &codes[(ex * r + row) * (c / 2)..][..c / 2];
                for g in 0..groups {
                    let s_idx = ((ex * tiles + tile) * groups + g) * TILE + lane;
                    let scale: f32 = E4M3(scales[s_idx]).into();
                    for &byte in &row_codes[g * (BLOCK / 2)..(g + 1) * (BLOCK / 2)] {
                        out.push(scale * decode_s4(byte, false));
                        out.push(scale * decode_s4(byte, true));
                    }
                }
            }
        }
        out
    }
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        assert!(
            data.len().is_multiple_of(BLOCK),
            "w4a8p packs 128-element blocks"
        );
        pack_tensor(data, [1, 1, data.len()])
    }
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [e, r, c] => pack_tensor(data, [e, r, c]),
            [r, c] => pack_tensor(data, [1, r, c]),
            [c] => pack_tensor(data, [1, 1, c]),
            _ => panic!("w4a8p requires 1D/2D/3D shape, got {shape:?}"),
        }
    }
    fn dot(&self, x: &[f32], bytes: &[u8], at: usize) -> f32 {
        assert!(at.is_multiple_of(BLOCK), "w4a8p dot starts on a block");
        if x.is_empty() {
            return 0.0;
        }
        let [e, r, c] = header_dims(bytes, false).expect("valid w4a8p buffer");
        let total = e * r * c;
        assert!(
            at.checked_add(x.len()).is_some_and(|end| end <= total),
            "w4a8p dot out of range"
        );
        let (codes, scales) = bytes[HEADER..].split_at(total / 2);
        let (tiles, groups) = (r.div_ceil(TILE), c / BLOCK);
        let mut sum = 0.0f32;
        for (blk_i, xs) in x.chunks(BLOCK).enumerate() {
            let base = at + blk_i * BLOCK;
            let (row_idx, col) = (base / c, base % c);
            let (ex, row) = (row_idx / r, row_idx % r);
            let s_idx = ((ex * tiles + row / TILE) * groups + col / BLOCK) * TILE + (row % TILE);
            let scale: f32 = E4M3(scales[s_idx]).into();
            let mut part = 0.0f32;
            for (j, &xj) in xs.iter().enumerate() {
                let idx = base + j;
                part += xj * decode_s4(codes[idx / 2], (idx & 1) != 0);
            }
            sum += scale * part;
        }
        sum
    }
}
