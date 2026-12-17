//! MXFP8 in 128-row tiles, one shared-memory stage per k64 step.

use crate::form::{Form, Read, form};
use crate::mxfp8::pack_f32_row;
use tessera_graph::{DType, E4M3, E8M0};

pub mod rows;

/// `(rows, cols)` from a `magic` header. Slot padding may follow.
pub(crate) fn headed_dims(
    bytes: &[u8],
    magic: u32,
    align: usize,
    total: fn(usize, usize) -> usize,
) -> Option<(usize, usize)> {
    let word = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    if word(0)? != magic {
        return None;
    }
    let (rows, cols) = (word(4)? as usize, word(8)? as usize);
    (cols.is_multiple_of(align) && bytes.len() >= total(rows, cols)).then_some((rows, cols))
}

/// `Form` methods every headed 2D form shares.
macro_rules! headed_form {
    ($head:expr, $dims:path) => {
        fn dtype(&self) -> DType {
            DType::F32
        }

        fn count(&self, bytes: &[u8]) -> Option<usize> {
            $dims(bytes).map(|(rows, cols)| rows * cols)
        }

        fn read(&self) -> Read {
            Read::Decode
        }

        fn fits_size(&self, elements: usize, bytes: usize) -> bool {
            bytes > $head && bytes <= self.bytes(elements)
        }

        fn checks_bytes(&self) -> bool {
            true
        }

        fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
            self.fits_shape(&[elements], bytes)
        }

        fn narrow(&self) -> bool {
            true
        }

        /// Only exact packed bytes, without padding.
        fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
            let Some((rows, cols)) = $dims(bytes) else {
                return false;
            };
            let shaped = match *shape {
                [r, c] => (r, c) == (rows, cols),
                [len] => len == rows * cols,
                _ => false,
            };
            shaped && bytes.len() == self.bytes_shape(&[rows, cols])
        }

        fn pack(&self, data: &[f32]) -> Vec<u8> {
            self.pack_shape(&[1, data.len()], data)
        }

        fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
            let count = self.count(bytes).expect("a valid header");
            (0..count).map(|i| self.unpack(bytes, i)).collect()
        }

        fn share(&self, _: &[u8], _: [usize; 3], _: [usize; 2]) -> Option<Vec<u8>> {
            None
        }

        fn shares(&self, _: &[usize], _: usize, _: usize) -> bool {
            false
        }
    };
}

pub(crate) use headed_form;

/// Form name in registries and plans.
pub const NAME: &str = "mxfp8_tile";
/// Header: magic, rows, columns, then a zero word.
pub const HEAD: usize = 16;
/// Weight rows in a full tile.
pub const ROWS: usize = 128;
/// Columns of one step: two 32-wide blocks.
pub const STEP: usize = 64;
/// Bytes per row and step: 64 codes, then 2 scales.
pub(crate) const ROW_STEP: usize = STEP + 2;
/// Header tag `"MXTL"` in little-endian.
const MAGIC: u32 = 0x4C54_584D;
const BLOCK: usize = 32;
/// Row length multiple the GEMMs need.
const ALIGN: usize = 256;

fn total(rows: usize, cols: usize) -> usize {
    HEAD + rows * (cols / STEP) * ROW_STEP
}

/// Code and scale offsets of `(r, c)`: codes, then scales.
pub fn place(rows: usize, cols: usize, r: usize, c: usize) -> (usize, usize) {
    let (g0, rr) = (r / ROWS * ROWS, r % ROWS);
    let g = (rows - g0).min(ROWS);
    let step = HEAD + g0 * (cols / STEP) * ROW_STEP + c / STEP * g * ROW_STEP;
    // Rows swap 16-byte chunks for conflict-free `ldmatrix` reads.
    let chunk = ((c % STEP) / 16) ^ ((rr >> 1) & 3);
    (
        step + rr * STEP + chunk * 16 + c % 16,
        step + g * STEP + rr * 2 + (c % STEP) / BLOCK,
    )
}

/// `(rows, cols)` from a valid header.
pub fn dims(bytes: &[u8]) -> Option<(usize, usize)> {
    headed_dims(bytes, MAGIC, STEP, total)
}

/// Tiles of `rows` rows, each row's MXFP8 blocks from `row`.
pub fn assemble(rows: usize, cols: usize, row: impl Fn(usize, &mut [[u8; 33]]) + Sync) -> Vec<u8> {
    assert!(cols.is_multiple_of(STEP), "{NAME}: {cols} columns");
    let mut out = vec![0u8; total(rows, cols)];
    for (at, v) in [MAGIC, rows as u32, cols as u32].into_iter().enumerate() {
        out[at * 4..at * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let tiles = out[HEAD..]
        .chunks_mut(ROWS * (cols / STEP) * ROW_STEP)
        .enumerate();
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let queue = std::sync::Mutex::new(tiles);
    std::thread::scope(|scope| {
        for _ in 0..cores.min(rows.div_ceil(ROWS)) {
            scope.spawn(|| {
                let mut blocks = vec![[0u8; BLOCK + 1]; cols / BLOCK];
                loop {
                    let Some((t, body)) = queue.lock().expect("tile queue").next() else {
                        break;
                    };
                    fill_tile(rows, cols, t * ROWS, body, &mut blocks, &row);
                }
            });
        }
    });
    out
}

/// Rows `g0..` into their tile's `body`.
fn fill_tile(
    rows: usize,
    cols: usize,
    g0: usize,
    body: &mut [u8],
    blocks: &mut [[u8; 33]],
    row: &(impl Fn(usize, &mut [[u8; 33]]) + Sync),
) {
    let base = HEAD + g0 * (cols / STEP) * ROW_STEP;
    for r in g0..(g0 + ROWS).min(rows) {
        row(r, blocks);
        for (b, blk) in blocks.iter().enumerate() {
            let (code, scale) = place(rows, cols, r, b * BLOCK);
            let half = place(rows, cols, r, b * BLOCK + 16).0;
            body[code - base..code - base + 16].copy_from_slice(&blk[1..17]);
            body[half - base..half - base + 16].copy_from_slice(&blk[17..]);
            body[scale - base] = blk[0];
        }
    }
}

/// MXFP8 weights laid out as the warp-specialized GEMM loads them.
pub struct Mxfp8Tile;

impl Form for Mxfp8Tile {
    headed_form!(HEAD, dims);

    fn name(&self) -> &'static str {
        NAME
    }

    /// Exact for whole steps, whatever the row count.
    fn bytes(&self, elements: usize) -> usize {
        HEAD + elements.div_ceil(STEP) * ROW_STEP
    }

    fn align(&self) -> usize {
        ALIGN
    }

    fn block(&self) -> usize {
        BLOCK
    }

    fn bytes_shape(&self, shape: &[usize]) -> usize {
        match *shape {
            [rows, cols] if cols.is_multiple_of(STEP) => total(rows, cols),
            _ => self.bytes(shape.iter().product()),
        }
    }

    fn element_bytes(&self) -> f64 {
        ROW_STEP as f64 / STEP as f64
    }

    /// Each row's `mxfp8` codes and scales, moved into tiles.
    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        let cols = *shape.last().expect("a shape");
        assemble(data.len() / cols, cols, |r, blocks| {
            pack_f32_row(&data[r * cols..(r + 1) * cols], blocks);
        })
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let (rows, cols) = dims(bytes).expect("valid mxfp8_tile header");
        let (code, scale) = place(rows, cols, index / cols, index % cols);
        f32::from(E8M0(bytes[scale])) * f32::from(E4M3(bytes[code]))
    }
}

form!("mxfp8_tile" => Mxfp8Tile);
