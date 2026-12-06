//! Parallel canonical Huffman encoder for `ec_mxfp8`.

use super::{
    CHUNK, FIXED_CHUNK, HEAD_BYTES, HuffTable, MAGIC, RAW_SENTINEL, tile_count, tile_width,
    write_u32, write_u64,
};
use crate::mxfp8::pack_mxfp8_scalar;

/// Builds an optimal 8-bit length-limited canonical Huffman table via Package-Merge.
pub(super) fn build_huff(hist: &[u64; 16]) -> HuffTable {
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
pub(super) fn canonical_from_lens(lens: [u8; 16]) -> Option<HuffTable> {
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

/// Encodes one exponent tile into `dst`.
fn encode_tile(raw_row: &[u8], ch0: usize, ch_cnt: usize, huff: &HuffTable, dst: &mut Vec<u8>) {
    let mut lanes = [[0u8; 256]; 32];
    let mut lens = [0usize; 32];
    let mut total_huff = 0usize;
    let mut max_lane = 0usize;
    for lane in 0..32 {
        let mut bb = 0u64;
        let mut nb = 0u32;
        let mut len = 0usize;
        let dst_lane = &mut lanes[lane];
        let blk_off = lane >> 2;
        let q0 = (lane & 3) << 3;
        for lc in 0..ch_cnt {
            let ch = ch0 + lc;
            for step in 0..2 {
                let blk = ch * 16 + step * 8 + blk_off;
                let base = blk * 33 + 1 + q0;
                let qs = &raw_row[base..base + 8];
                for half in qs.as_chunks::<4>().0 {
                    for &q in half {
                        let e = usize::from((q >> 3) & 0xF);
                        bb |= u64::from(huff.codes[e]) << nb;
                        nb += u32::from(huff.lens[e]);
                    }
                    while nb >= 8 {
                        if len < 255 {
                            dst_lane[len] = (bb & 0xFF) as u8;
                        }
                        len += 1;
                        bb >>= 8;
                        nb -= 8;
                    }
                }
            }
        }
        if nb > 0 {
            if len < 255 {
                dst_lane[len] = (bb & 0xFF) as u8;
            }
            len += 1;
        }
        lens[lane] = len;
        total_huff += len;
        max_lane = max_lane.max(len);
    }
    let raw_bytes = ch_cnt * 256;
    let hdr_pos = dst.len();
    dst.resize(hdr_pos + 32, 0);
    if total_huff < raw_bytes && max_lane < usize::from(RAW_SENTINEL) {
        for lane in 0..32 {
            let len = lens[lane];
            dst[hdr_pos + lane] = len as u8;
            dst.extend_from_slice(&lanes[lane][..len]);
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

/// Packs one raw OCP row into fixed and exponent planes.
fn encode_row(
    raw_row: &[u8],
    fix_row: &mut [u8],
    tile_ch: usize,
    huff: &HuffTable,
    exp: &mut Vec<u8>,
    tile_lens: &mut Vec<u32>,
) {
    let chunks = fix_row.len() / FIXED_CHUNK;
    let n_tiles = chunks.div_ceil(tile_ch);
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
    for ti in 0..n_tiles {
        let before = exp.len();
        let ch0 = ti * tile_ch;
        let ch_cnt = (chunks - ch0).min(tile_ch);
        encode_tile(raw_row, ch0, ch_cnt, huff, exp);
        let delta = (exp.len() - before) >> 4;
        tile_lens.push(u32::try_from(delta).expect("tile fits u32"));
    }
}

fn hist_chunk(raw: &[u8]) -> [u64; 16] {
    let mut hist = [0u64; 16];
    for blk in raw.as_chunks::<33>().0 {
        for &q in &blk[1..] {
            hist[usize::from((q >> 3) & 0xF)] += 1;
        }
    }
    hist
}

fn pack_workers(rows: usize, cols: usize) -> usize {
    if rows < 32 || rows.saturating_mul(cols) < 262_144 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows / 16)
        .max(1)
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

    let workers = pack_workers(rows, cols);
    let hist = if workers == 1 {
        hist_chunk(raw)
    } else {
        let band = rows.div_ceil(workers);
        let parts: Vec<[u64; 16]> = std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(workers);
            for w in 0..workers {
                let r0 = w * band;
                let r1 = (r0 + band).min(rows);
                if r0 >= r1 {
                    continue;
                }
                let slice = &raw[r0 * row_raw..r1 * row_raw];
                hs.push(s.spawn(move || hist_chunk(slice)));
            }
            hs.into_iter().map(|h| h.join().expect("hist")).collect()
        });
        let mut total = [0u64; 16];
        for p in parts {
            for (d, s) in total.iter_mut().zip(p) {
                *d += s;
            }
        }
        total
    };
    let huff = build_huff(&hist);
    let chunks = cols / CHUNK;
    let tk = tile_width(cols);
    let tile_ch = tk / CHUNK;
    let n_tiles = tile_count(cols);
    let total_tiles = rows * n_tiles;
    let table_bytes = ((total_tiles + 1) * 4).next_multiple_of(16);
    let fixed_off = HEAD_BYTES + table_bytes;
    let fix_row_bytes = chunks * FIXED_CHUNK;
    let fixed_bytes = rows * fix_row_bytes;
    let exp_off = fixed_off + fixed_bytes;

    let mut fixed = vec![0u8; fixed_bytes];
    let (exp_parts, lens_parts): (Vec<Vec<u8>>, Vec<Vec<u32>>) = if workers == 1 {
        let mut exp = Vec::with_capacity(rows * (cols / 2));
        let mut lens = Vec::with_capacity(total_tiles);
        for r in 0..rows {
            let raw_row = &raw[r * row_raw..(r + 1) * row_raw];
            let fix_row = &mut fixed[r * fix_row_bytes..(r + 1) * fix_row_bytes];
            encode_row(raw_row, fix_row, tile_ch, &huff, &mut exp, &mut lens);
        }
        (vec![exp], vec![lens])
    } else {
        let band = rows.div_ceil(workers);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let mut rest = fixed.as_mut_slice();
            for w in 0..workers {
                let r0 = w * band;
                let r1 = (r0 + band).min(rows);
                if r0 >= r1 {
                    continue;
                }
                let count = r1 - r0;
                let (fix_band, next) = rest.split_at_mut(count * fix_row_bytes);
                rest = next;
                let raw_band = &raw[r0 * row_raw..r1 * row_raw];
                let huff_ref = &huff;
                handles.push(s.spawn(move || {
                    let mut exp = Vec::with_capacity(count * (cols * 3 / 8 + 64));
                    let mut lens = Vec::with_capacity(count * n_tiles);
                    for r in 0..count {
                        let raw_row = &raw_band[r * row_raw..(r + 1) * row_raw];
                        let fix_row = &mut fix_band[r * fix_row_bytes..(r + 1) * fix_row_bytes];
                        encode_row(raw_row, fix_row, tile_ch, huff_ref, &mut exp, &mut lens);
                    }
                    (exp, lens)
                }));
            }
            let mut exps = Vec::with_capacity(handles.len());
            let mut lens = Vec::with_capacity(handles.len());
            for h in handles {
                let (e, l) = h.join().expect("encode");
                exps.push(e);
                lens.push(l);
            }
            (exps, lens)
        })
    };

    let exp_len: usize = exp_parts.iter().map(Vec::len).sum();
    let mut out = vec![0u8; exp_off + exp_len + 16];
    write_u32(&mut out, 0, MAGIC);
    write_u32(&mut out, 4, u32::try_from(rows).expect("rows fit u32"));
    write_u32(&mut out, 8, u32::try_from(cols).expect("cols fit u32"));
    write_u32(&mut out, 12, u32::try_from(tk).expect("tile_k fits u32"));
    write_u64(&mut out, 16, fixed_off as u64);
    write_u64(&mut out, 24, exp_off as u64);
    out[32..48].copy_from_slice(&huff.lens);
    out[64..320].copy_from_slice(&huff.lut);
    let mut cur_off = 0u32;
    let mut idx = 0usize;
    for part in &lens_parts {
        for &delta in part {
            write_u32(&mut out, HEAD_BYTES + idx * 4, cur_off);
            cur_off = cur_off
                .checked_add(delta)
                .expect("ec_mxfp8 exp plane exceeds 64 GiB");
            idx += 1;
        }
    }
    write_u32(&mut out, HEAD_BYTES + idx * 4, cur_off);
    out[fixed_off..fixed_off + fixed_bytes].copy_from_slice(&fixed);
    let mut at = exp_off;
    for part in &exp_parts {
        out[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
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
