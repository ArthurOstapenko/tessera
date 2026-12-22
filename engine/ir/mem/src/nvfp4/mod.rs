//! NVFP4 for block-scaled MMA, in tiles of 128 by 128.

#[cfg(test)]
mod nvfp4_test;

use crate::form::{Form, Read, form};
use tessera_graph::{DType, E4M3};

/// The head: f32 tensor scale, u32 columns, u32 rows.
pub const HEAD: usize = 16;
/// Rows and columns of a tile.
pub const TILE: usize = 128;
/// Bytes per tile row: 64 of codes, 8 of scales.
pub(crate) const ROW_BYTES: usize = 72;
/// The largest e2m1 code times the largest scale.
const RANGE: f32 = 6.0 * 448.0;

/// e2m1 magnitudes by code.
const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The e2m1 code of `a >= 0`, ties to even, branch-free.
fn e2m1_mag(a: f32) -> u8 {
    let up = [
        a > 0.25,
        a >= 0.75,
        a > 1.25,
        a >= 1.75,
        a > 2.5,
        a >= 3.5,
        a > 5.0,
    ];
    up.iter().map(|&b| u8::from(b)).sum()
}

/// The nearest e2m1 code, ties to even. NaN saturates.
pub fn e2m1(v: f32) -> u8 {
    let mag = if v.is_nan() { 7 } else { e2m1_mag(v.abs()) };
    mag | (u8::from(v.is_sign_negative() && !v.is_nan()) << 3)
}

/// The value of e2m1 nibble `c`.
pub fn e2m1_value(c: u8) -> f32 {
    let mag = E2M1_VALUES[usize::from(c & 7)];
    if c & 8 != 0 { -mag } else { mag }
}

/// Codes of 16 values under scale `s`, and squared error.
fn codes_at(x: &[f32], s: u8, tensor: f32, codes: &mut [u8; 8]) -> f32 {
    let step = E4M3(s).to_f32() * tensor;
    let inv = 1.0 / step;
    let mut err = 0.0f32;
    *codes = [0; 8];
    for (j, &v) in x.iter().enumerate() {
        let c = e2m1_mag(v.abs() * inv);
        let d = v.abs() - E2M1_VALUES[usize::from(c)] * step;
        err += d * d;
        codes[j / 2] |= (c | (u8::from(v.is_sign_negative()) << 3)) << (4 * (j % 2));
    }
    err
}

/// The scale byte and codes of least squared error.
pub fn fit_block(x: &[f32], tensor: f32) -> (u8, [u8; 8]) {
    // A NaN scale keeps a block with NaN visible.
    if x.iter().any(|v| v.is_nan()) {
        return (0x7F, [0; 8]);
    }
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut best = (f32::INFINITY, 0u8, [0u8; 8]);
    if !(amax > 0.0 && tensor > 0.0) {
        return (0, [0; 8]);
    }
    // Candidates map the block's largest value to 4 through 6.
    let lo = E4M3::from(amax / (6.0 * tensor)).0.saturating_sub(1);
    let hi = E4M3::from(amax / (4.0 * tensor)).0.min(0x7E);
    let mut codes = [0u8; 8];
    for s in lo.max(1)..=hi {
        let err = codes_at(x, s, tensor, &mut codes);
        if err < best.0 {
            best = (err, s, codes);
        }
    }
    (best.1, best.2)
}

/// The tensor scale: the largest magnitude over `RANGE`.
fn tensor_scale(data: &[f32]) -> f32 {
    let amax = split_fold(data, |part| part.iter().fold(0.0f32, |m, v| m.max(v.abs())));
    if amax > 0.0 && amax.is_finite() {
        amax / RANGE
    } else {
        1.0
    }
}

/// The largest `each` over parts of `data`, on all cores.
fn split_fold(data: &[f32], each: impl Fn(&[f32]) -> f32 + Sync) -> f32 {
    let threads = workers(data.len());
    let part = data.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = data.chunks(part).map(|p| scope.spawn(|| each(p))).collect();
        let mut top = 0.0f32;
        for h in handles {
            top = top.max(h.join().expect("nvfp4 worker"));
        }
        top
    })
}

fn workers(len: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    cores.min(len / (64 * TILE * TILE)).max(1)
}

/// Code and scale bytes of `(r, c)` among `g` rows.
pub fn place(g: usize, r: usize, c: usize) -> (usize, usize) {
    // A tile holds `g` rows of codes, then their scales.
    let (tile, cc) = (c / TILE * g * ROW_BYTES, c % TILE);
    // Rows swap 16-byte chunks for conflict-free `ldmatrix` reads.
    let chunk = (cc / 32) ^ ((r >> 1) & 3);
    (
        tile + r * 64 + chunk * 16 + (cc % 32) / 2,
        tile + g * 64 + r * 8 + cc / 16,
    )
}

/// Packs rows of `k` values into one group of tiles.
fn pack_group(rows: &[f32], k: usize, body: &mut [u8], tensor: f32) {
    let g = rows.len() / k;
    for (r, row) in rows.chunks(k).enumerate() {
        for (b, blk) in row.chunks(16).enumerate() {
            let (s, codes) = fit_block(blk, tensor);
            let (at, scale) = place(g, r, b * 16);
            body[at..at + 8].copy_from_slice(&codes);
            body[scale] = s;
        }
    }
}

/// The row width and row count in the head.
fn dims(bytes: &[u8]) -> (usize, usize) {
    let word =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    (word(4) as usize, word(8) as usize)
}

/// NVFP4 with a tensor scale, in tiles that load whole.
pub struct Nvfp4Mma;

/// The registered `nvfp4_mma` form.
pub const NVFP4_MMA: Nvfp4Mma = Nvfp4Mma;

form!("nvfp4_mma" => Nvfp4Mma);

impl Form for Nvfp4Mma {
    fn name(&self) -> &'static str {
        "nvfp4_mma"
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let head = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let ((k, rows), r) = (dims(bytes), index / dims(bytes).0);
        let (g0, c) = (r / TILE * TILE, index % k);
        let group = HEAD + g0 * k / TILE * ROW_BYTES;
        let (at, scale) = place((rows - g0).min(TILE), r - g0, c);
        let code = bytes[group + at] >> (4 * (c % 2));
        head * E4M3(bytes[group + scale]).to_f32() * e2m1_value(code)
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    /// One row, padded to whole tiles.
    fn pack(&self, data: &[f32]) -> Vec<u8> {
        let mut row = data.to_vec();
        row.resize(data.len().div_ceil(TILE) * TILE, 0.0);
        self.pack_shape(&[1, row.len()], &row)
    }

    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        let k = *shape.last().expect("a shape");
        if data.is_empty() {
            return vec![0; HEAD];
        }
        // Other widths pack as one row, padded to whole tiles.
        if k == 0 || !k.is_multiple_of(TILE) {
            return self.pack(data);
        }
        let rows = data.len() / k;
        let mut out = vec![0u8; self.bytes(data.len())];
        let tensor = tensor_scale(data);
        out[..4].copy_from_slice(&tensor.to_le_bytes());
        out[4..8].copy_from_slice(&(k as u32).to_le_bytes());
        out[8..12].copy_from_slice(&(rows as u32).to_le_bytes());
        std::thread::scope(|scope| {
            let groups = data
                .chunks(TILE * k)
                .zip(out[HEAD..].chunks_mut(TILE * k / TILE * ROW_BYTES));
            for (vals, body) in groups {
                scope.spawn(move || pack_group(vals, k, body, tensor));
            }
        });
        out
    }

    fn read(&self) -> Read {
        Read::Decode
    }

    fn bytes(&self, elements: usize) -> usize {
        HEAD + elements.div_ceil(TILE) * ROW_BYTES
    }

    fn narrow(&self) -> bool {
        true
    }

    /// Element 0 opens the buffer. Others open their group.
    fn offset(&self, index: usize) -> usize {
        if index == 0 {
            return 0;
        }
        self.bytes(index - index % TILE)
    }

    fn block(&self) -> usize {
        16
    }

    /// Rows split only as whole tiles, so rows never split.
    fn shares(&self, _: &[usize], _: usize, _: usize) -> bool {
        false
    }

    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(HEAD) / ROW_BYTES * TILE
    }

    fn element_bytes(&self) -> f64 {
        ROW_BYTES as f64 / TILE as f64
    }
}
