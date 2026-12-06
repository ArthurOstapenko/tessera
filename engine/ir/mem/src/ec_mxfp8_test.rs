use crate::block::MXFP8;
use crate::ec_mxfp8::{EcMxfp8, RAW_SENTINEL, pack_matrix, pack_mxfp8, parse_header};
use crate::form::{Form, named};

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

fn gaussian_like(state: &mut u64) -> f32 {
    let mut sum = 0.0f32;
    for _ in 0..6 {
        let u = ((lcg(state) >> 40) as f32) / ((1u32 << 24) as f32);
        sum += u;
    }
    (sum - 3.0) * 0.04
}

#[test]
fn roundtrip_parity() {
    assert_eq!(named("ec_mxfp8").unwrap().name(), "ec_mxfp8");
    assert!(EcMxfp8.narrow());
    assert!(EcMxfp8.bytes_shape(&[256, 7168]) < (256 * 7168 * 104) / 100);
    let mut rng = 42u64;
    for (rows, cols) in [
        (4usize, 512usize),
        (3, 1536),
        (2, 7168),
        (2, 7680),
        (2, 8192),
    ] {
        let data: Vec<f32> = (0..rows * cols).map(|_| gaussian_like(&mut rng)).collect();
        let ref_raw = MXFP8.pack(&data);
        let packed = pack_matrix(&data, rows, cols);
        assert!(EcMxfp8.fits_shape(&[rows, cols], &packed));
        assert_eq!(EcMxfp8.count(&packed), Some(rows * cols));
        assert!(packed.len() <= EcMxfp8.bytes_shape(&[rows, cols]));

        let ref_vals = MXFP8.unpack_all(&ref_raw);
        let got_vals = EcMxfp8.unpack_all(&packed);
        assert_eq!(ref_vals.len(), got_vals.len());
        for (i, (&a, &b)) in ref_vals.iter().zip(&got_vals).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "mismatch at {i} for ({rows},{cols})"
            );
        }
        // Check compression ratio on realistic Gaussian weights.
        if cols >= 7168 {
            let ratio = (packed.len() as f64) / (ref_raw.len() as f64);
            assert!(ratio < 0.89, "expected >=11% savings, got ratio {ratio:.4}");
        }
    }
}

#[test]
fn constant_and_raw() {
    // All-zero tensor hits single-symbol Huffman path.
    let zeros = vec![0.0f32; 2 * 512];
    let pz = pack_matrix(&zeros, 2, 512);
    assert!(EcMxfp8.fits_shape(&[2, 512], &pz));
    assert!(EcMxfp8.unpack_all(&pz).iter().all(|&v| v == 0.0));

    // Uniformly random E4M3 exponents trigger raw fallback without expansion.
    let mut rng = 7u64;
    let raw_row = (512 / 32) * 33;
    let mut raw = vec![0u8; 2 * raw_row];
    for blk in raw.as_chunks_mut::<33>().0 {
        blk[0] = 127;
        for b in &mut blk[1..] {
            let e = ((lcg(&mut rng) >> 56) & 0xF) as u8;
            let m = ((lcg(&mut rng) >> 56) & 0x7) as u8;
            let s = (((lcg(&mut rng) >> 56) & 1) as u8) << 7;
            *b = s | (e << 3) | m;
        }
    }
    let pu = pack_mxfp8(&raw, 2, 512);
    let hdr = parse_header(&pu).unwrap();
    assert_eq!(pu[hdr.exp_off], RAW_SENTINEL);
    assert!(EcMxfp8.fits_shape(&[2, 512], &pu));
    let ref_vals = MXFP8.unpack_all(&raw);
    let got_vals = EcMxfp8.unpack_all(&pu);
    for (i, (&a, &b)) in ref_vals.iter().zip(&got_vals).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "raw fallback mismatch at {i}");
    }

    // E8M0 endpoints 0x00 and 0xFF match OCP E8M0 and CUDA.
    let mut edge = vec![0u8; raw_row];
    for (bi, blk) in edge.as_chunks_mut::<33>().0.iter_mut().enumerate() {
        blk[0] = if bi % 2 == 0 { 0x00 } else { 0xFF };
        for (j, b) in blk[1..].iter_mut().enumerate() {
            *b = ((j as u8) & 0x3F) | 0x20;
        }
    }
    let pe = pack_mxfp8(&edge, 1, 512);
    assert!(EcMxfp8.fits_shape(&[1, 512], &pe));
    let got_edge = EcMxfp8.unpack_all(&pe);
    for (i, &b) in got_edge.iter().enumerate() {
        let blk = i / 32;
        let q = edge[blk * 33 + 1 + (i % 32)];
        let single = EcMxfp8.unpack(&pe, i);
        if blk % 2 == 0 {
            let want = f32::from_bits(0x0040_0000) * f32::from(tessera_graph::E4M3(q));
            assert_eq!(b.to_bits(), want.to_bits(), "e8m0 0x00 mismatch at {i}");
            assert_eq!(single.to_bits(), want.to_bits(), "unpack 0x00 at {i}");
        } else {
            assert!(b.is_nan(), "e8m0 0xFF expected NaN at {i}, got {b}");
            assert!(single.is_nan(), "unpack 0xFF expected NaN at {i}");
        }
    }
}

#[test]
fn share_rows() {
    let mut rng = 99u64;
    for (rows, cols, first, count) in [(6usize, 512usize, 2usize, 3usize), (4, 7680, 1, 2)] {
        let data: Vec<f32> = (0..rows * cols).map(|_| gaussian_like(&mut rng)).collect();
        let packed = pack_matrix(&data, rows, cols);
        let sliced = EcMxfp8
            .share(&packed, [1, rows, cols], [first, count])
            .unwrap();
        assert!(EcMxfp8.fits_shape(&[count, cols], &sliced));
        assert_eq!(&packed[64..320], &sliced[64..320]);
        let want = EcMxfp8.unpack_all(&packed);
        let got = EcMxfp8.unpack_all(&sliced);
        assert_eq!(got.len(), count * cols);
        for (i, (&a, &b)) in want[first * cols..(first + count) * cols]
            .iter()
            .zip(&got)
            .enumerate()
        {
            assert_eq!(a.to_bits(), b.to_bits(), "share mismatch at {i}");
        }
    }
    let empty = pack_matrix(&[], 0, 512);
    assert!(EcMxfp8.fits_shape(&[0, 512], &empty));
    let mut rng2 = 11u64;
    let d: Vec<f32> = (0..2 * 512).map(|_| gaussian_like(&mut rng2)).collect();
    let p = pack_matrix(&d, 2, 512);
    let zero_share = EcMxfp8.share(&p, [1, 2, 512], [1, 0]).unwrap();
    assert!(EcMxfp8.fits_shape(&[0, 512], &zero_share));
}

#[test]
fn rejects_malformed() {
    let mut rng = 123u64;
    let data: Vec<f32> = (0..2 * 512).map(|_| gaussian_like(&mut rng)).collect();
    let base = pack_matrix(&data, 2, 512);
    assert!(EcMxfp8.fits_shape(&[2, 512], &base));

    // Trailing garbage bytes must fail.
    let mut trailing = base.clone();
    trailing.extend_from_slice(&[0u8; 16]);
    assert!(!EcMxfp8.fits_shape(&[2, 512], &trailing));

    // Empty tile (tile_offs[1] == tile_offs[0]) must fail.
    let mut empty_tile = base.clone();
    empty_tile[324..328].copy_from_slice(&0u32.to_le_bytes());
    assert!(!EcMxfp8.fits_shape(&[2, 512], &empty_tile));

    // Oversized tile exceeding max_tile must fail.
    let mut big_tile = base.clone();
    let end_off = u32::from_le_bytes(base[328..332].try_into().unwrap());
    let huge = end_off + 32;
    big_tile[324..328].copy_from_slice(&huge.to_le_bytes());
    big_tile[328..332].copy_from_slice(&(huge + 2).to_le_bytes());
    big_tile.resize(big_tile.len() + 34 * 16, 0);
    assert!(!EcMxfp8.fits_shape(&[2, 512], &big_tile));

    // Invalid LUT entry (length 0) must fail.
    let mut bad_lut = base.clone();
    bad_lut[64] = 0;
    assert!(!EcMxfp8.fits_shape(&[2, 512], &bad_lut));

    // Corrupted lane length mismatch must fail.
    let hdr = parse_header(&base).unwrap();
    let mut bad_lane = base.clone();
    bad_lane[hdr.exp_off] = bad_lane[hdr.exp_off].wrapping_add(1);
    assert!(!EcMxfp8.fits_shape(&[2, 512], &bad_lane));

    // Forged 8-bit LUT on a 1-bit stream must fail.
    let mut forged = pack_matrix(&vec![0.0f32; 512], 1, 512);
    forged[64..320].fill(8);
    assert!(!EcMxfp8.fits_shape(&[1, 512], &forged));

    // Inconsistent LUT disagreeing with stored code lengths must fail.
    let mut bad_canon = base.clone();
    let flip = bad_canon[64] ^ 0x10;
    bad_canon[64] = flip;
    assert!(!EcMxfp8.fits_shape(&[2, 512], &bad_canon));

    // Extreme header dimensions must return None/false without overflow.
    let mut huge_hdr = vec![0u8; 320];
    huge_hdr[0..4].copy_from_slice(&0x384D_4345u32.to_le_bytes());
    huge_hdr[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    huge_hdr[8..12].copy_from_slice(&(!511u32).to_le_bytes());
    huge_hdr[12..16].copy_from_slice(&4096u32.to_le_bytes());
    huge_hdr[64..320].fill(1);
    assert_eq!(EcMxfp8.count(&huge_hdr), None);
}

#[test]
fn share_cols_and_par() {
    assert!(EcMxfp8.shares(&[16, 8192], 1, 2048));
    assert!(!EcMxfp8.shares(&[16, 8192], 1, 256));
    let mut rng = 777u64;
    let (rows, cols) = (4usize, 8192usize);
    let data: Vec<f32> = (0..rows * cols).map(|_| gaussian_like(&mut rng)).collect();
    let packed = pack_matrix(&data, rows, cols);
    let whole = EcMxfp8.unpack_all(&packed);
    for (first, count) in [(0usize, 2048usize), (512, 2048), (6144, 2048)] {
        let part = EcMxfp8
            .share(&packed, [rows, cols, 1], [first, count])
            .expect("axis-1 slice");
        assert!(EcMxfp8.fits_shape(&[rows, count], &part));
        let got = EcMxfp8.unpack_all(&part);
        for r in 0..rows {
            for c in 0..count {
                let want = whole[r * cols + first + c];
                assert_eq!(got[r * count + c].to_bits(), want.to_bits());
            }
        }
    }
    // Exercise parallel multi-row packer (`>= 262_144` elements).
    let (pr, pc) = (64usize, 4096usize);
    let big: Vec<f32> = (0..pr * pc).map(|_| gaussian_like(&mut rng)).collect();
    let raw = MXFP8.pack(&big);
    let p_ec = pack_mxfp8(&raw, pr, pc);
    assert!(EcMxfp8.fits_shape(&[pr, pc], &p_ec));
    let want = MXFP8.unpack_all(&raw);
    let got = EcMxfp8.unpack_all(&p_ec);
    assert_eq!(want.len(), got.len());
    for (i, (&a, &b)) in want.iter().zip(&got).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "par mismatch at {i}");
    }
}
