use super::{Codebook, form_for_quarter, packed, position, rows_quarter};
use sha2::{Digest, Sha256};

/// Four values of a 20-bit state, written as popcounts.
fn quad(s: u32) -> [f32; 4] {
    let hi = |c: u64| ((u64::from(s << 12) * c) >> 32) as u32;
    let (w1, w2) = (hi(0x1375_5EC1), hi(0xF8D9_B559));
    let v = |w: u32| ((w & 0x3f).count_ones() as i32 - 3) as f32;
    [v(w1), v(w1 >> 8), v(w2), v(w2 >> 8)]
}

/// Packs 64 symbols of `b` bits, and their 256 values.
fn tile(b: usize, seed: &mut u64) -> (Vec<u8>, Vec<f32>) {
    let syms: Vec<u32> = (0..64)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed as u32) & ((1 << b) - 1)
        })
        .collect();
    let total = 64 * b;
    let bit = |p: usize| (syms[p / b] >> (b - 1 - p % b)) & 1;
    let mut words = vec![0u32; total / 32];
    for p in 0..total {
        words[p / 32] |= bit(p) << (31 - p % 32);
    }
    // The ring wraps: its last bits lead the first state.
    let mut s = (0..20 - b).fold(0, |s, j| (s << 1) | bit(total - (20 - b) + j));
    let mut values = Vec::with_capacity(256);
    for step in 0..64 {
        s = (0..b).fold(s, |s, j| ((s << 1) | bit(step * b + j)) & 0xF_FFFF);
        values.extend(quad(s));
    }
    (words.iter().flat_map(|w| w.to_le_bytes()).collect(), values)
}

/// The full q7x table hashes to the encoder's golden value.
#[test]
fn q7x_table_sha() {
    let mut hash = Sha256::new();
    for s in 0..1u32 << 20 {
        let vals = [0, 1, 2, 3].map(|sub| Codebook::Q7x.weight_at(s, sub));
        assert_eq!(vals, quad(s), "state {s:#x}");
        hash.update(vals.map(|v| v as i8 as u8));
    }
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let want = "816e8f1d64a391250e3c851e8af9579e02607a8a2b84ef29c7b735d3e36a25f8";
    assert_eq!(got, want);
}

/// Packed quad tiles round-trip and match rotated WHT128 rows.
#[test]
fn q7x_pack_and_rows() {
    let (mut seed, width, nrows) = (0x2545_f491_4f6c_dd1d_u64, 512usize, 3usize);
    let suh: Vec<f32> = (0..width).map(|i| 0.5 + (i % 7) as f32 / 8.0).collect();
    let svh: Vec<f32> = (0..nrows).map(|r| 1.0 + r as f32 / 4.0).collect();
    let inv = 1.0 / (128f32).sqrt();
    for (b, bytes) in [(3usize, 24usize), (4, 32), (5, 40)] {
        let form = form_for_quarter(b as u32, Codebook::Q7x).unwrap();
        for _ in 0..8 {
            let (codes, values) = tile(b, &mut seed);
            assert_eq!(codes.len(), bytes);
            let t = form.unpack_all(&packed(16, 16, 1, &codes));
            for (r, c) in (0..256).map(|i| (i % 16, i / 16)) {
                assert_eq!(t[c * 16 + r], values[position(r, c)], "K{b}/4 ({r},{c})");
            }
        }
        let (mut codes, mut values) = (Vec::new(), Vec::new());
        for _ in 0..nrows * width / 256 {
            let (c, v) = tile(b, &mut seed);
            codes.extend(c);
            values.extend(v);
        }
        let got = rows_quarter(b as u32, Codebook::Q7x, &codes, [&suh, &svh], |&v| v).unwrap();
        for r in 0..nrows {
            for c in 0..width {
                let (blk, i) = (c / 128 * 128, c % 128);
                let mixed: f32 = (0..128)
                    .map(|j| {
                        let s = if (i & j).count_ones().is_multiple_of(2) {
                            inv
                        } else {
                            -inv
                        };
                        s * values[r * width + blk + j]
                    })
                    .sum();
                let diff = (got[r * width + c] - mixed * suh[c] * svh[r]).abs();
                assert!(diff < 1e-4, "K{b}/4 row {r} col {c}: {diff}");
            }
        }
    }
}
