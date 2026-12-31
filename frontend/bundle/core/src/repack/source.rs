//! Row-parallel source views for weight repacking.

use crate::Failure;
use tessera_engine::E4M3;
use tessera_engine::form::Load;
use tessera_engine::mxfp8::{pack_f32_row, pack_mxfp8_scalar, pack_u16_row, widen_f16};

/// Source view for row-parallel unpacking into f32 batches.
#[derive(Clone, Copy)]
pub(super) enum Source<'a> {
    Bf16(&'a [u8]),
    F16(&'a [u8]),
    Fp8G128(&'a [u8]),
    Floats(&'a [f32]),
    Form(&'static dyn Load, &'a [u8]),
}

/// Decodes `dst.len()` contiguous elements starting at `first` from `fp8_g128` bytes.
fn unpack_fp8_g128_slice(bytes: &[u8], mut first: usize, mut dst: &mut [f32]) {
    while !dst.is_empty() {
        let blk = first / 128;
        let off = first % 128;
        let take = (128 - off).min(dst.len());
        let raw = &bytes[blk * 132..blk * 132 + 132];
        let scale = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        for (o, &code) in dst[..take].iter_mut().zip(&raw[4 + off..4 + off + take]) {
            *o = E4M3(code).to_f32() * scale;
        }
        first += take;
        dst = &mut dst[take..];
    }
}

pub(super) type Nvfp4Slice = (Option<f32>, Vec<u8>);

impl<'a> Source<'a> {
    /// Slices raw 9-byte NVFP4 blocks from nvfp4 sources.
    pub(super) fn slice_nvfp4(
        &self,
        stride: usize,
        [r0, r_cnt, c0, c_cnt]: [usize; 4],
    ) -> Option<Result<Nvfp4Slice, String>> {
        let Source::Form(f, b) = *self else {
            return None;
        };
        let (ts, body) = match f.name() {
            "nvfp4_g16" => (None, b),
            "nvfp4" => {
                let Some(head) = b.get(..4) else {
                    return Some(Err("nvfp4 buffer missing tensor scale".into()));
                };
                let scale = f32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                (Some(scale), &b[4..])
            }
            _ => return None,
        };
        if !c0.is_multiple_of(16) || !c_cnt.is_multiple_of(16) || !stride.is_multiple_of(16) {
            return Some(Err("nvfp4 slice does not align to 16-element blocks".into()));
        }
        let (src_row, col_off, row_out) = ((stride / 16) * 9, (c0 / 16) * 9, (c_cnt / 16) * 9);
        let mut raw = vec![0u8; r_cnt * row_out];
        for r in 0..r_cnt {
            let s = (r0 + r) * src_row + col_off;
            let Some(slice) = body.get(s..s + row_out) else {
                return Some(Err("nvfp4 source buffer truncated".into()));
            };
            raw[r * row_out..(r + 1) * row_out].copy_from_slice(slice);
        }
        Some(Ok((ts, raw)))
    }

    /// Slices raw 33-byte MX blocks when already `want`.
    pub(super) fn slice_mx33(
        &self,
        want: &str,
        stride: usize,
        [r0, r_cnt, c0, c_cnt]: [usize; 4],
    ) -> Option<std::borrow::Cow<'a, [u8]>> {
        let Source::Form(f, b) = *self else {
            return None;
        };
        if f.name() != want || !c0.is_multiple_of(32) || !stride.is_multiple_of(32) {
            return None;
        }
        let row_out = (c_cnt / 32) * 33;
        if r0 == 0 && c0 == 0 && c_cnt == stride && b.len() == r_cnt * row_out {
            return Some(std::borrow::Cow::Borrowed(b));
        }
        let (src_row, col_off) = ((stride / 32) * 33, (c0 / 32) * 33);
        let mut raw = vec![0u8; r_cnt * row_out];
        for r in 0..r_cnt {
            let s = (r0 + r) * src_row + col_off;
            raw[r * row_out..(r + 1) * row_out].copy_from_slice(&b[s..s + row_out]);
        }
        Some(std::borrow::Cow::Owned(raw))
    }

    /// Copies `count` elements from `row` starting at `col` into `dst`.
    pub(super) fn row(&self, row: usize, col: usize, stride: usize, dst: &mut [f32]) {
        let first = row * stride + col;
        let widen = |bytes: &[u8], dst: &mut [f32], f: fn(u16) -> f32| {
            let raw = &bytes[first * 2..(first + dst.len()) * 2];
            for (o, &pair) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *o = f(u16::from_le_bytes(pair));
            }
        };
        match *self {
            Source::Bf16(b) => widen(b, dst, |h| f32::from_bits(u32::from(h) << 16)),
            Source::F16(b) => widen(b, dst, widen_f16),
            Source::Fp8G128(b) => unpack_fp8_g128_slice(b, first, dst),
            Source::Floats(vals) => dst.copy_from_slice(&vals[first..first + dst.len()]),
            Source::Form(form, bytes) => {
                for (i, o) in dst.iter_mut().enumerate() {
                    *o = form.unpack(bytes, first + i);
                }
            }
        }
    }

    /// Packs `c_cnt` elements of one row directly into MXFP8 blocks.
    pub(super) fn pack_mxfp8_row(
        &self,
        row: usize,
        col: usize,
        stride: usize,
        c_cnt: usize,
        out: &mut [u8],
    ) {
        let first = row * stride + col;
        let (blocks, _) = out.as_chunks_mut::<33>();
        match *self {
            Source::Bf16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, false),
            Source::F16(b) => pack_u16_row(&b[first * 2..(first + c_cnt) * 2], blocks, true),
            Source::Fp8G128(b) => {
                let mut vals = [0.0f32; 128];
                let mut elem = first;
                for chunk in blocks.chunks_mut(4) {
                    let n = chunk.len() * 32;
                    unpack_fp8_g128_slice(b, elem, &mut vals[..n]);
                    pack_f32_row(&vals[..n], chunk);
                    elem += n;
                }
            }
            Source::Floats(vals) => pack_f32_row(&vals[first..first + c_cnt], blocks),
            Source::Form(form, bytes) => {
                let mut vals = [0.0f32; 32];
                for (b, dst) in blocks.iter_mut().enumerate() {
                    for (i, o) in vals.iter_mut().enumerate() {
                        *o = form.unpack(bytes, first + b * 32 + i);
                    }
                    pack_mxfp8_scalar(&vals, dst);
                }
            }
        }
    }
}

/// Dispatches `out` in `chunk_bytes` slices across `threads` workers.
pub(crate) fn run_chunks<S: Send>(
    out: &mut [u8],
    chunk_bytes: usize,
    threads: usize,
    mut init: impl FnMut() -> S,
    work: impl Fn(&mut S, usize, &mut [u8]) + Sync,
) {
    let queue = std::sync::Mutex::new(out.chunks_mut(chunk_bytes).enumerate());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let mut state = init();
            let (queue, work) = (&queue, &work);
            scope.spawn(move || {
                loop {
                    let next = queue.lock().unwrap().next();
                    let Some((ci, chunk)) = next else { break };
                    work(&mut state, ci, chunk);
                }
            });
        }
    });
}

/// Repacks 3D sliced NVFP4 experts into planar `nvfp4p` without requantizing.
pub(super) fn repack_nvfp4_3d(
    src: Source<'_>,
    rows: usize,
    cols: usize,
    [e0, e_cnt, r0, r_cnt, c0, c_cnt]: [usize; 6],
) -> Option<Result<Vec<u8>, Failure>> {
    let first = src.slice_nvfp4(cols, [e0 * rows + r0, r_cnt, c0, c_cnt])?;
    let (ts, mut raw) = match first {
        Ok(v) => v,
        Err(e) => return Some(Err(e.into())),
    };
    for ei in e0 + 1..e0 + e_cnt {
        match src
            .slice_nvfp4(cols, [ei * rows + r0, r_cnt, c0, c_cnt])
            .expect("same nvfp4 source")
        {
            Ok((_, part)) => raw.extend_from_slice(&part),
            Err(e) => return Some(Err(e.into())),
        }
    }
    Some(tessera_engine::nvfp4p::from_blocks(&raw, ts).map_err(Into::into))
}
