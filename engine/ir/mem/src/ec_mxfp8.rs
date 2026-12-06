//! Entropy-coded OCP MXFP8 weights with canonical Huffman exponents.

use crate::form::{Form, Read, form};
use crate::mxfp8::pack_mxfp8_scalar;
use tessera_graph::{DType, E4M3, E8M0};

/// Form name in registries and plans.
pub const NAME: &str = "ec_mxfp8";
/// Magic header tag `"ECM8"` in little-endian.
const MAGIC: u32 = 0x384D_4345;
/// Fixed header size in bytes (16-byte aligned).
const HEAD_BYTES: usize = 320;
/// Elements in one fixed chunk (16 MXFP8 blocks).
pub const CHUNK: usize = 512;
/// Fixed bytes per 512-element chunk.
const FIXED_CHUNK: usize = 272;
/// Max elements in a single-tile row.
const MAX_SINGLE_TILE: usize = 7168;
/// Tile width for wider rows.
const MULTI_TILE: usize = 4096;
/// Sentinel in `lane_bytes[0]` marking raw exponents.
pub(crate) const RAW_SENTINEL: u8 = 0xFF;

/// Elements per exponent tile for row width `k`.
fn tile_width(k: usize) -> usize {
    if k <= MAX_SINGLE_TILE { k } else { MULTI_TILE }
}

/// Number of exponent tiles per row of width `k`.
fn tile_count(k: usize) -> usize {
    if k == 0 { 0 } else { k.div_ceil(tile_width(k)) }
}

/// Worst-case per-warp SMEM exponent stride for row width `k`.
pub fn exp_stride(k: usize) -> usize {
    let tk = tile_width(k);
    (32 + tk / 2 + 16).next_multiple_of(16)
}

/// Dynamic SMEM bytes needed by the 4-warp CUDA decode kernel.
pub fn decode_smem(k: usize) -> usize {
    256 + 4 * FIXED_CHUNK + 4 * exp_stride(k)
}

/// Parsed self-describing `ec_mxfp8` header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) tile_k: usize,
    pub(crate) fixed_off: usize,
    pub(crate) exp_off: usize,
    pub(crate) lut: [u8; 256],
}

/// Canonical 8-bit length-limited Huffman table for 4-bit exponents.
#[derive(Clone, Copy, Debug)]
struct HuffTable {
    codes: [u16; 16],
    lens: [u8; 16],
    lut: [u8; 256],
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

fn read_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let slice = bytes.get(at..at + 8)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

fn write_u32(dst: &mut [u8], at: usize, val: u32) {
    dst[at..at + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(dst: &mut [u8], at: usize, val: u64) {
    dst[at..at + 8].copy_from_slice(&val.to_le_bytes());
}

/// Builds an optimal 8-bit length-limited canonical Huffman table via Package-Merge.
fn build_huff(hist: &[u64; 16]) -> HuffTable {
    let mut lens = [0u8; 16];
    let mut syms: Vec<(u64, usize)> = hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| (c, i))
        .collect();
    if syms.is_empty() {
        lens[0] = 1;
    } else if syms.len() == 1 {
        lens[syms[0].1] = 1;
    } else {
        syms.sort_by_key(|&(w, s)| (w, s));
        let mut prev: Vec<(u64, [u8; 16])> = Vec::new();
        for _ in 0..8 {
            let mut items = Vec::with_capacity(syms.len() + prev.len() / 2);
            for &(w, s) in &syms {
                let mut counts = [0u8; 16];
                counts[s] = 1;
                items.push((w, counts));
            }
            for pair in prev.as_chunks::<2>().0 {
                let mut counts = pair[0].1;
                for (dst, &src) in counts.iter_mut().zip(&pair[1].1) {
                    *dst += src;
                }
                items.push((pair[0].0.saturating_add(pair[1].0), counts));
            }
            items.sort_by_key(|&(w, _)| w);
            prev = items;
        }
        for (_, counts) in prev.iter().take(2 * syms.len() - 2) {
            for (dst, &c) in lens.iter_mut().zip(counts) {
                *dst += c;
            }
        }
    }
    canonical_from_lens(lens).expect("package-merge produces a valid 8-bit prefix code")
}

/// Derives canonical LSB-first codes and LUT from `lens`.
fn canonical_from_lens(lens: [u8; 16]) -> Option<HuffTable> {
    let mut active = 0usize;
    let mut single = 0usize;
    let mut kraft = 0u32;
    let mut bl_count = [0u32; 9];
    for (s, &l) in lens.iter().enumerate() {
        if l > 8 {
            return None;
        }
        if l > 0 {
            active += 1;
            single = s;
            kraft += 256u32 >> u32::from(l);
            bl_count[usize::from(l)] += 1;
        }
    }
    if active == 0 {
        return None;
    }
    if active == 1 {
        if lens[single] != 1 {
            return None;
        }
        let lut = [((single as u8) << 4) | 1; 256];
        return Some(HuffTable {
            codes: [0u16; 16],
            lens,
            lut,
        });
    }
    if kraft != 256 {
        return None;
    }
    let mut next_code = [0u32; 9];
    let mut code = 0u32;
    for b in 1..=8 {
        code = (code + bl_count[b - 1]) << 1;
        next_code[b] = code;
    }
    let mut codes = [0u16; 16];
    let mut lut = [0u8; 256];
    for s in 0..16 {
        let l = usize::from(lens[s]);
        if l == 0 {
            continue;
        }
        let msb = next_code[l];
        next_code[l] += 1;
        let mut lsb = 0u32;
        for i in 0..l {
            lsb = (lsb << 1) | ((msb >> i) & 1);
        }
        codes[s] = lsb as u16;
        let step = 1usize << l;
        let entry = ((s as u8) << 4) | (l as u8);
        let mut idx = lsb as usize;
        while idx < 256 {
            lut[idx] = entry;
            idx += step;
        }
    }
    Some(HuffTable { codes, lens, lut })
}

/// Parses an `ec_mxfp8` header.
pub(crate) fn parse_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < HEAD_BYTES || read_u32(bytes, 0)? != MAGIC {
        return None;
    }
    let rows = read_u32(bytes, 4)? as usize;
    let cols = read_u32(bytes, 8)? as usize;
    let tile_k = read_u32(bytes, 12)? as usize;
    let fixed_off = usize::try_from(read_u64(bytes, 16)?).ok()?;
    let exp_off = usize::try_from(read_u64(bytes, 24)?).ok()?;
    let mut lut = [0u8; 256];
    lut.copy_from_slice(&bytes[64..320]);
    Some(Header {
        rows,
        cols,
        tile_k,
        fixed_off,
        exp_off,
        lut,
    })
}

/// Encodes one exponent tile into `dst`.
fn encode_tile(raw_row: &[u8], ch0: usize, ch_cnt: usize, huff: &HuffTable, dst: &mut Vec<u8>) {
    let mut lanes: [Vec<u8>; 32] = std::array::from_fn(|_| Vec::new());
    let mut bb = [0u64; 32];
    let mut nb = [0u32; 32];
    for lc in 0..ch_cnt {
        let ch = ch0 + lc;
        for step in 0..2 {
            let b_base = ch * 16 + step * 8;
            for lane in 0..32 {
                let blk = b_base + (lane >> 2);
                let q0 = (lane & 3) << 3;
                let base = blk * 33 + 1 + q0;
                for i in 0..8 {
                    let e = usize::from((raw_row[base + i] >> 3) & 0xF);
                    bb[lane] |= u64::from(huff.codes[e]) << nb[lane];
                    nb[lane] += u32::from(huff.lens[e]);
                    while nb[lane] >= 8 {
                        lanes[lane].push((bb[lane] & 0xFF) as u8);
                        bb[lane] >>= 8;
                        nb[lane] -= 8;
                    }
                }
            }
        }
    }
    let mut total_huff = 0usize;
    let mut max_lane = 0usize;
    for lane in 0..32 {
        if nb[lane] > 0 {
            lanes[lane].push((bb[lane] & 0xFF) as u8);
        }
        total_huff += lanes[lane].len();
        max_lane = max_lane.max(lanes[lane].len());
    }
    let raw_bytes = ch_cnt * 256;
    let hdr_pos = dst.len();
    dst.resize(hdr_pos + 32, 0);
    if total_huff < raw_bytes && max_lane < usize::from(RAW_SENTINEL) {
        for (lane, stream) in lanes.iter().enumerate() {
            dst[hdr_pos + lane] = stream.len() as u8;
            dst.extend_from_slice(stream);
        }
        while !(dst.len() - hdr_pos).is_multiple_of(16) {
            dst.push(0);
        }
    } else {
        dst[hdr_pos] = RAW_SENTINEL;
        for lc in 0..ch_cnt {
            let ch = ch0 + lc;
            for step in 0..2 {
                let b_base = ch * 16 + step * 8;
                for lane in 0..32 {
                    let blk = b_base + (lane >> 2);
                    let q0 = (lane & 3) << 3;
                    let base = blk * 33 + 1 + q0;
                    let mut packed = 0u32;
                    for i in 0..8 {
                        let e = u32::from((raw_row[base + i] >> 3) & 0xF);
                        packed |= e << (i * 4);
                    }
                    dst.extend_from_slice(&packed.to_le_bytes());
                }
            }
        }
    }
}

/// Losslessly repacks raw OCP `mxfp8` rows `[rows, cols]` into `ec_mxfp8`.
pub fn pack_mxfp8(raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    if rows == 0 || cols == 0 {
        assert!(
            cols == 0 || cols.is_multiple_of(CHUNK),
            "ec_mxfp8 cols {cols} must be a multiple of {CHUNK}"
        );
        assert!(raw.is_empty(), "empty ec_mxfp8 expects empty raw slice");
        let tk = if cols == 0 { 0 } else { tile_width(cols) };
        let mut out = vec![0u8; HEAD_BYTES];
        write_u32(&mut out, 0, MAGIC);
        write_u32(&mut out, 4, u32::try_from(rows).expect("rows fit u32"));
        write_u32(&mut out, 8, u32::try_from(cols).expect("cols fit u32"));
        write_u32(&mut out, 12, u32::try_from(tk).expect("tile_k fits u32"));
        write_u64(&mut out, 16, HEAD_BYTES as u64);
        write_u64(&mut out, 24, HEAD_BYTES as u64);
        out[64..320].fill(1);
        return out;
    }
    assert!(
        cols.is_multiple_of(CHUNK),
        "ec_mxfp8 cols {cols} must be a multiple of {CHUNK}"
    );
    let row_raw = (cols / 32) * 33;
    assert_eq!(raw.len(), rows * row_raw, "mxfp8 buffer size mismatch");

    let mut hist = [0u64; 16];
    for blk in raw.as_chunks::<33>().0 {
        for &q in &blk[1..] {
            hist[usize::from((q >> 3) & 0xF)] += 1;
        }
    }
    let huff = build_huff(&hist);
    let chunks = cols / CHUNK;
    let tk = tile_width(cols);
    let n_tiles = tile_count(cols);
    let total_tiles = rows * n_tiles;
    let table_bytes = ((total_tiles + 1) * 4).next_multiple_of(16);
    let fixed_off = HEAD_BYTES + table_bytes;
    let fixed_bytes = rows * chunks * FIXED_CHUNK;
    let exp_off = fixed_off + fixed_bytes;

    let mut fixed = vec![0u8; fixed_bytes];
    let mut tile_offs = vec![0u32; total_tiles + 1];
    let mut exp = Vec::with_capacity(rows * (cols / 2));

    for r in 0..rows {
        let raw_row = &raw[r * row_raw..(r + 1) * row_raw];
        let fix_row = &mut fixed[r * chunks * FIXED_CHUNK..(r + 1) * chunks * FIXED_CHUNK];
        for ch in 0..chunks {
            let cf = &mut fix_row[ch * FIXED_CHUNK..(ch + 1) * FIXED_CHUNK];
            for step in 0..2 {
                let b_base = ch * 16 + step * 8;
                for sb in 0..8 {
                    cf[step * 8 + sb] = raw_row[(b_base + sb) * 33];
                }
                let nib_dst = &mut cf[16 + step * 128..16 + (step + 1) * 128];
                for lane in 0..32 {
                    let blk = b_base + (lane >> 2);
                    let q0 = (lane & 3) << 3;
                    let base = blk * 33 + 1 + q0;
                    let mut packed = 0u32;
                    for i in 0..8 {
                        let q = u32::from(raw_row[base + i]);
                        let n4 = ((q >> 4) & 8) | (q & 7);
                        packed |= n4 << (i * 4);
                    }
                    nib_dst[lane * 4..lane * 4 + 4].copy_from_slice(&packed.to_le_bytes());
                }
            }
        }
        let tile_ch = tk / CHUNK;
        for ti in 0..n_tiles {
            tile_offs[r * n_tiles + ti] =
                u32::try_from(exp.len() >> 4).expect("ec_mxfp8 exp plane exceeds 64 GiB");
            let ch0 = ti * tile_ch;
            let ch_cnt = (chunks - ch0).min(tile_ch);
            encode_tile(raw_row, ch0, ch_cnt, &huff, &mut exp);
        }
    }
    tile_offs[total_tiles] =
        u32::try_from(exp.len() >> 4).expect("ec_mxfp8 exp plane exceeds 64 GiB");
    exp.resize(exp.len() + 16, 0);

    let mut out = vec![0u8; exp_off + exp.len()];
    write_u32(&mut out, 0, MAGIC);
    write_u32(&mut out, 4, u32::try_from(rows).expect("rows fit u32"));
    write_u32(&mut out, 8, u32::try_from(cols).expect("cols fit u32"));
    write_u32(&mut out, 12, u32::try_from(tk).expect("tile_k fits u32"));
    write_u64(&mut out, 16, fixed_off as u64);
    write_u64(&mut out, 24, exp_off as u64);
    out[32..48].copy_from_slice(&huff.lens);
    out[64..320].copy_from_slice(&huff.lut);
    for (i, &off) in tile_offs.iter().enumerate() {
        write_u32(&mut out, HEAD_BYTES + i * 4, off);
    }
    out[fixed_off..fixed_off + fixed_bytes].copy_from_slice(&fixed);
    out[exp_off..exp_off + exp.len()].copy_from_slice(&exp);
    out
}

/// Packs f32 matrix `[rows, cols]` into `ec_mxfp8`.
pub fn pack_matrix(data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(data.len(), rows * cols, "matrix element count mismatch");
    if rows == 0 || cols == 0 {
        return pack_mxfp8(&[], rows, cols);
    }
    assert!(
        cols.is_multiple_of(CHUNK),
        "ec_mxfp8 cols {cols} must be a multiple of {CHUNK}"
    );
    let mut raw = vec![0u8; (data.len() / 32) * 33];
    for (chunk, dst) in data
        .as_chunks::<32>()
        .0
        .iter()
        .zip(raw.as_chunks_mut::<33>().0)
    {
        pack_mxfp8_scalar(chunk, dst);
    }
    pack_mxfp8(&raw, rows, cols)
}

/// Decodes one element's `(e8m0, e4m3)` pair from `bytes`.
fn decode_elem(bytes: &[u8], hdr: &Header, row: usize, col: usize) -> (u8, u8) {
    let chunks = hdr.cols / CHUNK;
    let ch = col / CHUNK;
    let in_ch = col % CHUNK;
    let step = in_ch / 256;
    let in_step = in_ch % 256;
    let lane = in_step / 8;
    let idx = in_step % 8;

    let cf = hdr.fixed_off + (row * chunks + ch) * FIXED_CHUNK;
    let scale = bytes[cf + step * 8 + (lane >> 2)];
    let nib_at = cf + 16 + step * 128 + lane * 4;
    let nibs = u32::from_le_bytes(bytes[nib_at..nib_at + 4].try_into().expect("4 bytes"));
    let n4 = (nibs >> (idx * 4)) & 0xF;

    let n_tiles = hdr.cols.div_ceil(hdr.tile_k);
    let ti = col / hdr.tile_k;
    let in_tile = col % hdr.tile_k;
    let tidx = row * n_tiles + ti;
    let e_start =
        hdr.exp_off + (read_u32(bytes, HEAD_BYTES + tidx * 4).expect("off") as usize) * 16;
    let tile = &bytes[e_start..];
    let exp = if tile[0] == RAW_SENTINEL {
        let local_step = in_tile / 256;
        let at = 32 + local_step * 128 + lane * 4;
        let word = u32::from_le_bytes(tile[at..at + 4].try_into().expect("4 bytes"));
        ((word >> (idx * 4)) & 0xF) as u8
    } else {
        let mut off = 32usize;
        for &l in &tile[..lane] {
            off += usize::from(l);
        }
        let target = (in_tile / 256) * 8 + idx;
        let mut bit_pos = 0usize;
        let mut sym = 0u8;
        for _ in 0..=target {
            let byte_at = off + (bit_pos >> 3);
            let shift = bit_pos & 7;
            let lo = u16::from(*tile.get(byte_at).unwrap_or(&0));
            let hi = u16::from(*tile.get(byte_at + 1).unwrap_or(&0));
            let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
            let ent = hdr.lut[peek];
            sym = ent >> 4;
            bit_pos += usize::from(ent & 0xF);
        }
        sym
    };
    let e4m3 = (((n4 & 8) << 4) | (u32::from(exp) << 3) | (n4 & 7)) as u8;
    (scale, e4m3)
}

/// Checked worst-case packed byte size for a `[rows, cols]` matrix.
fn shape_max_bytes(rows: usize, cols: usize) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return Some(HEAD_BYTES);
    }
    if !cols.is_multiple_of(CHUNK) {
        return None;
    }
    let chunks = cols / CHUNK;
    let tk = tile_width(cols);
    let tile_ch = tk / CHUNK;
    let n_tiles = tile_count(cols);
    let total_tiles = rows.checked_mul(n_tiles)?;
    let table = total_tiles
        .checked_add(1)?
        .checked_mul(4)?
        .checked_next_multiple_of(16)?;
    let fixed = rows.checked_mul(chunks)?.checked_mul(FIXED_CHUNK)?;
    let mut row_exp = 0usize;
    for ti in 0..n_tiles {
        let ch_cnt = tile_ch.min(chunks - ti * tile_ch);
        let tile_sz = (32usize + ch_cnt * (CHUNK / 2)).checked_next_multiple_of(16)?;
        row_exp = row_exp.checked_add(tile_sz)?;
    }
    let exp = rows.checked_mul(row_exp)?.checked_add(16)?;
    HEAD_BYTES
        .checked_add(table)?
        .checked_add(fixed)?
        .checked_add(exp)
}

/// Decodes every 4-bit exponent of one tile in linear time.
fn decode_tile_exps(tile: &[u8], lut: &[u8; 256], ch_cnt: usize, dst: &mut [u8]) {
    if tile[0] == RAW_SENTINEL {
        for lc in 0..ch_cnt {
            for step in 0..2 {
                for lane in 0..32 {
                    let at = 32 + (lc * 2 + step) * 128 + lane * 4;
                    let word = u32::from_le_bytes(tile[at..at + 4].try_into().expect("4 bytes"));
                    let base = lc * CHUNK + step * 256 + lane * 8;
                    for idx in 0..8 {
                        dst[base + idx] = ((word >> (idx * 4)) & 0xF) as u8;
                    }
                }
            }
        }
        return;
    }
    let mut off = 32usize;
    for lane in 0..32 {
        let mut bit_pos = 0usize;
        for lc in 0..ch_cnt {
            for step in 0..2 {
                let base = lc * CHUNK + step * 256 + lane * 8;
                for idx in 0..8 {
                    let byte_at = off + (bit_pos >> 3);
                    let shift = bit_pos & 7;
                    let lo = u16::from(*tile.get(byte_at).unwrap_or(&0));
                    let hi = u16::from(*tile.get(byte_at + 1).unwrap_or(&0));
                    let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
                    let ent = lut[peek];
                    dst[base + idx] = ent >> 4;
                    bit_pos += usize::from(ent & 0xF);
                }
            }
        }
        off += usize::from(tile[lane]);
    }
}

/// Validates that every compressed lane consumes its declared bytes.
fn valid_huff_tile(tile: &[u8], lut: &[u8; 256], ch_cnt: usize, tile_bytes: usize) -> bool {
    let min_lane = 2 * ch_cnt;
    let max_lane = 16 * ch_cnt;
    let syms = 16 * ch_cnt;
    let mut sum = 0usize;
    for &l in &tile[..32] {
        let lv = usize::from(l);
        if lv < min_lane || lv > max_lane {
            return false;
        }
        sum += lv;
    }
    if (32 + sum).next_multiple_of(16) != tile_bytes {
        return false;
    }
    let mut off = 32usize;
    for &l in &tile[..32] {
        let lv = usize::from(l);
        let lane_end = off + lv;
        let max_bits = lv * 8;
        let mut bit_pos = 0usize;
        for _ in 0..syms {
            if bit_pos >= max_bits {
                return false;
            }
            let byte_at = off + (bit_pos >> 3);
            let shift = bit_pos & 7;
            let lo = u16::from(tile[byte_at]);
            let hi = if byte_at + 1 < lane_end {
                u16::from(tile[byte_at + 1])
            } else {
                0u16
            };
            let peek = (((lo | (hi << 8)) >> shift) & 0xFF) as usize;
            bit_pos += usize::from(lut[peek] & 0xF);
            if bit_pos > max_bits {
                return false;
            }
        }
        if bit_pos.div_ceil(8) != lv {
            return false;
        }
        off = lane_end;
    }
    true
}

/// Validates every structural invariant of an `ec_mxfp8` buffer.
fn valid_buffer(bytes: &[u8], expected_shape: Option<&[usize]>, expected_elems: usize) -> bool {
    let Some(hdr) = parse_header(bytes) else {
        return false;
    };
    if !hdr.lut.iter().all(|&e| (1..=8).contains(&(e & 0xF))) {
        return false;
    }
    let Some(total) = hdr.rows.checked_mul(hdr.cols) else {
        return false;
    };
    if total != expected_elems {
        return false;
    }
    if let Some(shape) = expected_shape {
        match *shape {
            [n, k] if n == hdr.rows && k == hdr.cols => {}
            [len] if len == total => {}
            _ => return false,
        }
    }
    if total == 0 {
        let ok_cols = hdr.cols == 0 || hdr.cols.is_multiple_of(CHUNK);
        let want_tk = if hdr.cols == 0 {
            0
        } else {
            tile_width(hdr.cols)
        };
        return ok_cols
            && hdr.tile_k == want_tk
            && hdr.fixed_off == HEAD_BYTES
            && hdr.exp_off == HEAD_BYTES
            && bytes.len() == HEAD_BYTES
            && bytes[32..48] == [0u8; 16]
            && hdr.lut == [1u8; 256];
    }
    let lens: [u8; 16] = bytes[32..48].try_into().expect("16 lens");
    let Some(canon) = canonical_from_lens(lens) else {
        return false;
    };
    if canon.lut != hdr.lut {
        return false;
    }
    if !hdr.cols.is_multiple_of(CHUNK) || hdr.tile_k != tile_width(hdr.cols) {
        return false;
    }
    let chunks = hdr.cols / CHUNK;
    let tile_ch = hdr.tile_k / CHUNK;
    let n_tiles = tile_count(hdr.cols);
    let Some(total_tiles) = hdr.rows.checked_mul(n_tiles) else {
        return false;
    };
    let Some(table_bytes) = total_tiles
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .and_then(|n| n.checked_next_multiple_of(16))
    else {
        return false;
    };
    if HEAD_BYTES.checked_add(table_bytes) != Some(hdr.fixed_off) {
        return false;
    }
    let Some(fixed_bytes) = hdr
        .rows
        .checked_mul(chunks)
        .and_then(|n| n.checked_mul(FIXED_CHUNK))
    else {
        return false;
    };
    if hdr.fixed_off.checked_add(fixed_bytes) != Some(hdr.exp_off) {
        return false;
    }
    if hdr.exp_off > bytes.len() {
        return false;
    }
    let Some(max_bytes) = shape_max_bytes(hdr.rows, hdr.cols) else {
        return false;
    };
    if bytes.len() > max_bytes {
        return false;
    }
    let Some(first_off) = read_u32(bytes, HEAD_BYTES) else {
        return false;
    };
    if first_off != 0 {
        return false;
    }
    let mut prev = 0u32;
    for r in 0..hdr.rows {
        for ti in 0..n_tiles {
            let tidx = r * n_tiles + ti;
            let Some(next) = read_u32(bytes, HEAD_BYTES + (tidx + 1) * 4) else {
                return false;
            };
            if next < prev {
                return false;
            }
            let Some(e_start) = (prev as usize).checked_mul(16) else {
                return false;
            };
            let Some(e_end) = (next as usize).checked_mul(16) else {
                return false;
            };
            let tile_bytes = e_end - e_start;
            let ch_cnt = tile_ch.min(chunks - ti * tile_ch);
            let max_tile = (32 + ch_cnt * (CHUNK / 2)).next_multiple_of(16);
            if tile_bytes < 32 || tile_bytes > max_tile {
                return false;
            }
            let Some(s_at) = hdr.exp_off.checked_add(e_start) else {
                return false;
            };
            let Some(e_at) = hdr.exp_off.checked_add(e_end) else {
                return false;
            };
            let Some(tile) = bytes.get(s_at..e_at) else {
                return false;
            };
            if tile[0] == RAW_SENTINEL {
                if tile_bytes != max_tile {
                    return false;
                }
            } else if !valid_huff_tile(tile, &hdr.lut, ch_cnt, tile_bytes) {
                return false;
            }
            prev = next;
        }
    }
    let Some(exp_bytes) = (prev as usize).checked_mul(16) else {
        return false;
    };
    let Some(exp_end) = hdr.exp_off.checked_add(exp_bytes) else {
        return false;
    };
    exp_end.checked_add(16) == Some(bytes.len())
}

/// Entropy-coded MXFP8 weight form (`ec_mxfp8`).
pub struct EcMxfp8;

impl Form for EcMxfp8 {
    fn element_bytes(&self) -> f64 {
        0.88
    }

    fn checks_bytes(&self) -> bool {
        true
    }

    fn packs(&self) -> bool {
        false
    }

    fn narrow(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        NAME
    }

    fn block(&self) -> usize {
        CHUNK
    }

    fn align(&self) -> usize {
        CHUNK
    }

    fn dtype(&self) -> DType {
        DType::F32
    }

    fn read(&self) -> Read {
        Read::Decode
    }

    fn bytes(&self, elements: usize) -> usize {
        if elements == 0 {
            return HEAD_BYTES;
        }
        let max_tiles = elements.div_ceil(CHUNK);
        let table = ((max_tiles + 1) * 4).next_multiple_of(16);
        let fixed = max_tiles * FIXED_CHUNK;
        let exp = max_tiles * (32 + CHUNK / 2) + 16;
        HEAD_BYTES + table + fixed + exp
    }

    fn bytes_shape(&self, shape: &[usize]) -> usize {
        match *shape {
            [rows, cols] => {
                shape_max_bytes(rows, cols).unwrap_or_else(|| self.bytes(rows.saturating_mul(cols)))
            }
            _ => {
                let elements = shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(usize::MAX);
                self.bytes(elements)
            }
        }
    }

    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let hdr = parse_header(bytes)?;
        let elems = hdr.rows.checked_mul(hdr.cols)?;
        valid_buffer(bytes, None, elems).then_some(elems)
    }

    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        bytes >= HEAD_BYTES && bytes <= self.bytes(elements)
    }

    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        valid_buffer(bytes, None, elements)
    }

    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let Some(elems) = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
            return false;
        };
        valid_buffer(bytes, Some(shape), elems)
    }

    fn pack(&self, data: &[f32]) -> Vec<u8> {
        if data.is_empty() {
            return pack_matrix(&[], 0, 0);
        }
        pack_matrix(data, 1, data.len())
    }

    fn pack_shape(&self, shape: &[usize], data: &[f32]) -> Vec<u8> {
        match *shape {
            [rows, cols] => pack_matrix(data, rows, cols),
            [len] => {
                assert_eq!(data.len(), len, "ec_mxfp8 element count mismatch");
                self.pack(data)
            }
            _ => panic!("ec_mxfp8 requires a 2D [rows, cols] shape, got {shape:?}"),
        }
    }

    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let hdr = parse_header(bytes).expect("valid ec_mxfp8 header");
        let row = index / hdr.cols;
        let col = index % hdr.cols;
        let (sc, q) = decode_elem(bytes, &hdr, row, col);
        f32::from(E8M0(sc)) * f32::from(E4M3(q))
    }

    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let hdr = parse_header(bytes).expect("valid ec_mxfp8 header");
        let n = hdr.rows * hdr.cols;
        if n == 0 {
            return Vec::new();
        }
        let chunks = hdr.cols / CHUNK;
        let tile_ch = hdr.tile_k / CHUNK;
        let n_tiles = tile_count(hdr.cols);
        let mut out = Vec::with_capacity(n);
        let mut exps = vec![0u8; hdr.tile_k];
        for r in 0..hdr.rows {
            for ti in 0..n_tiles {
                let ch0 = ti * tile_ch;
                let ch_cnt = tile_ch.min(chunks - ch0);
                let tidx = r * n_tiles + ti;
                let e_start = (read_u32(bytes, HEAD_BYTES + tidx * 4).expect("off") as usize) * 16;
                let e_end =
                    (read_u32(bytes, HEAD_BYTES + (tidx + 1) * 4).expect("off") as usize) * 16;
                let tile = &bytes[hdr.exp_off + e_start..hdr.exp_off + e_end];
                decode_tile_exps(tile, &hdr.lut, ch_cnt, &mut exps[..ch_cnt * CHUNK]);
                for lc in 0..ch_cnt {
                    let cf = hdr.fixed_off + (r * chunks + ch0 + lc) * FIXED_CHUNK;
                    for step in 0..2 {
                        for lane in 0..32 {
                            let sc = f32::from(E8M0(bytes[cf + step * 8 + (lane >> 2)]));
                            let nib_at = cf + 16 + step * 128 + lane * 4;
                            let nibs = u32::from_le_bytes(
                                bytes[nib_at..nib_at + 4].try_into().expect("4 bytes"),
                            );
                            let base = lc * CHUNK + step * 256 + lane * 8;
                            for idx in 0..8 {
                                let n4 = (nibs >> (idx * 4)) & 0xF;
                                let e = u32::from(exps[base + idx]);
                                let q = (((n4 & 8) << 4) | (e << 3) | (n4 & 7)) as u8;
                                out.push(sc * f32::from(E4M3(q)));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn share(
        &self,
        bytes: &[u8],
        [outer, whole, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        if outer != 1 || !inner.is_multiple_of(CHUNK) {
            return None;
        }
        if first.checked_add(count)? > whole {
            return None;
        }
        let hdr = parse_header(bytes)?;
        if hdr.rows != whole || hdr.cols != inner {
            return None;
        }
        if count == 0 || inner == 0 {
            return Some(pack_mxfp8(&[], count, inner));
        }
        if hdr.tile_k != tile_width(inner) {
            return None;
        }
        let chunks = inner / CHUNK;
        let n_tiles = tile_count(inner);
        let total_tiles = whole.checked_mul(n_tiles)?;
        let table_bytes = total_tiles
            .checked_add(1)?
            .checked_mul(4)?
            .checked_next_multiple_of(16)?;
        let fixed_row = chunks.checked_mul(FIXED_CHUNK)?;
        let fixed_total = whole.checked_mul(fixed_row)?;
        if HEAD_BYTES.checked_add(table_bytes) != Some(hdr.fixed_off)
            || hdr.fixed_off.checked_add(fixed_total) != Some(hdr.exp_off)
            || hdr.exp_off > bytes.len()
        {
            return None;
        }
        let src_t0 = first.checked_mul(n_tiles)?;
        let dst_tiles = count.checked_mul(n_tiles)?;
        let base_off = read_u32(bytes, HEAD_BYTES + src_t0 * 4)?;
        let end_off = read_u32(bytes, HEAD_BYTES + (src_t0 + dst_tiles) * 4)?;
        if end_off < base_off {
            return None;
        }
        let exp_s = hdr
            .exp_off
            .checked_add((base_off as usize).checked_mul(16)?)?;
        let exp_e = hdr
            .exp_off
            .checked_add((end_off as usize).checked_mul(16)?)?;
        let exp_slice = bytes.get(exp_s..exp_e)?;
        let table_bytes = ((dst_tiles + 1) * 4).next_multiple_of(16);
        let fixed_off = HEAD_BYTES + table_bytes;
        let fixed_bytes = count.checked_mul(fixed_row)?;
        let src_fix = bytes.get(
            hdr.fixed_off.checked_add(first.checked_mul(fixed_row)?)?
                ..hdr
                    .fixed_off
                    .checked_add((first + count).checked_mul(fixed_row)?)?,
        )?;
        let exp_off = fixed_off + fixed_bytes;
        let mut out = vec![0u8; exp_off + exp_slice.len() + 16];
        write_u32(&mut out, 0, MAGIC);
        write_u32(&mut out, 4, u32::try_from(count).ok()?);
        write_u32(&mut out, 8, u32::try_from(inner).ok()?);
        write_u32(&mut out, 12, u32::try_from(hdr.tile_k).ok()?);
        write_u64(&mut out, 16, fixed_off as u64);
        write_u64(&mut out, 24, exp_off as u64);
        out[32..48].copy_from_slice(&bytes[32..48]);
        out[64..320].copy_from_slice(&bytes[64..320]);
        for i in 0..=dst_tiles {
            let raw_off = read_u32(bytes, HEAD_BYTES + (src_t0 + i) * 4)?;
            let off = raw_off.checked_sub(base_off)?;
            write_u32(&mut out, HEAD_BYTES + i * 4, off);
        }
        out[fixed_off..fixed_off + fixed_bytes].copy_from_slice(src_fix);
        out[exp_off..exp_off + exp_slice.len()].copy_from_slice(exp_slice);
        Some(out)
    }

    fn shares(&self, shape: &[usize], axis: usize, _count: usize) -> bool {
        axis == 0 && shape.len() == 2 && shape[1].is_multiple_of(CHUNK)
    }
}

form!(EcMxfp8);
