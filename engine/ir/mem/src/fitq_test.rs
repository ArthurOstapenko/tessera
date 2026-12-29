//! Conformance tests for FITQ 1.0 decoders and storage forms.

use crate::fitq::{
    FITQ_MIX, FITQ_T3P5, FitqCode, HEAD, MatrixMeta, MixMeta, check_pad, decode_ring, decode_tile,
    matrix_bytes, pack_mix, payload_bytes, slice_matrix, write_header,
};
use crate::form::Form;
use tessera_graph::F16;

fn xorshift_words(n: usize) -> Vec<u32> {
    let mut x = 0x1234_5678u32;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        out.push(x);
    }
    out
}

fn check_vec(q: &[u8]) -> (u32, u32) {
    let mut sum = 0u32;
    let mut chk = 0u32;
    for (p, &v) in q.iter().enumerate() {
        let vu = u32::from(v);
        sum += vu;
        chk = chk.wrapping_add(((p + 1) as u32).wrapping_mul(vu));
    }
    (sum, chk)
}

#[test]
fn spec_tile_vectors() {
    let cases = [
        (FitqCode::T2, 0x3C99_E99B, 32953, 0x0043_D88E),
        (FitqCode::T2p5, 0x3CA8_4241, 31815, 0x003F_11F1),
        (FitqCode::T3, 0x3CAB_35F1, 33981, 0x0040_FF36),
        (FitqCode::T3p5, 0x3E14_F4B8, 5395, 0x000A_6906),
        (FitqCode::T4, 0x3DF6_2ACF, 7444, 0x000E_8E63),
        (FitqCode::T5, 0x3D07_3D59, 29464, 0x0039_5CEA),
        (FitqCode::T6, 0x3D16_A4F8, 29236, 0x0038_D490),
    ];
    // Eight weights per code, in case order.
    let weights: [u32; 56] = [
        0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD,
        0xBE87C7B6, 0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B,
        0x3F22568A, 0x3E876E60, 0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3,
        0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7, 0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000,
        0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304, 0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D,
        0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092, 0xBD4ACF58, 0x3E5BB5F4,
        0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB, 0xBE03C81C,
        0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF,
    ];
    let srow = f32::from(F16(0x3555));
    for ((code, unit_bits, want_sum, want_chk), want_w) in
        cases.into_iter().zip(weights.as_chunks::<8>().0)
    {
        let words = xorshift_words(code.tile_words());
        let mut q = [0u8; 256];
        decode_tile(code, &words, &mut q);
        assert_eq!(check_vec(&q), (want_sum, want_chk), "{code:?}");
        let unit = f32::from_bits(unit_bits);
        for i in 0..8 {
            let w = ((f32::from(q[i]) - code.centre()) * unit) * srow;
            assert_eq!(w.to_bits(), want_w[i], "{code:?}[{i}]");
        }
        let zeros = vec![0u32; code.tile_words()];
        decode_tile(code, &zeros, &mut q);
        assert!(q.iter().all(|&v| v == 0), "zero invariant {code:?}");
    }
}

#[test]
fn short_rings_pad() {
    let mut w_t3p5_160 = xorshift_words(18);
    w_t3p5_160[7] &= 0xFFFF_0000;
    assert!(check_pad(FitqCode::T3p5, &w_t3p5_160, 160));
    let mut q = [0u8; 160];
    decode_ring(FitqCode::T3p5, &w_t3p5_160, 160, &mut q);
    assert_eq!(check_vec(&q), (3394, 0x0004_2672));
    let mut bad = w_t3p5_160;
    bad[7] |= 1;
    assert!(!check_pad(FitqCode::T3p5, &bad, 160));
    let mut w_t2p5_32 = xorshift_words(3);
    w_t2p5_32[2] &= 0xFFFF_0000;
    assert!(check_pad(FitqCode::T2p5, &w_t2p5_32, 32));
    let mut q32 = [0u8; 32];
    decode_ring(FitqCode::T2p5, &w_t2p5_32, 32, &mut q32);
    assert_eq!(check_vec(&q32), (3584, 0x0000_DE96));
}

#[test]
fn matrix_and_mix_slice() {
    let m = MatrixMeta {
        n: 32,
        k: 32,
        rot_in: 16,
        rot_out: 16,
        unit: f32::from_bits(0x3E14_F4B8),
        code: FitqCode::T3p5,
    };
    let total = matrix_bytes(m.code, m.n, m.k, m.rot_in, m.rot_out);
    let mut buf = vec![0u8; total];
    write_header(&mut buf, m);
    let s_off = HEAD + m.code.stream_bytes(m.n, m.k);
    for r in 0..m.n {
        buf[s_off + r * 2..s_off + r * 2 + 2].copy_from_slice(&0x3555u16.to_le_bytes());
    }
    let sin_off = s_off + m.n * 2;
    buf[sin_off..sin_off + 4].copy_from_slice(&0xA5A5_5A5Au32.to_le_bytes());
    buf[sin_off + 4..sin_off + 8].copy_from_slice(&0x3C3C_C3C3u32.to_le_bytes());
    assert!(FITQ_T3P5.fits_shape(&[32, 32], &buf));
    let full = FITQ_T3P5.unpack_all(&buf);
    let top = slice_matrix(&buf, 0, 16, false).unwrap();
    let bot = slice_matrix(&buf, 16, 16, false).unwrap();
    assert_eq!(&FITQ_T3P5.unpack_all(&top), &full[..16 * 32]);
    assert_eq!(&FITQ_T3P5.unpack_all(&bot), &full[16 * 32..]);
    let left = slice_matrix(&buf, 0, 16, true).unwrap();
    let lu = FITQ_T3P5.unpack_all(&left);
    for r in 0..32 {
        assert_eq!(&lu[r * 16..(r + 1) * 16], &full[r * 32..r * 32 + 16]);
    }
    let p = &buf[HEAD..];
    let want = payload_bytes(m.code, m.n, m.k, m.rot_in, m.rot_out);
    assert_eq!(p.len(), want);
    let mix = pack_mix(
        MixMeta {
            experts: 2,
            n: 32,
            k: 32,
            rot_in: 16,
            rot_out: 16,
        },
        &[(m.code, m.unit, p), (m.code, m.unit, p)],
    );
    assert!(FITQ_MIX.fits_shape(&[2, 32, 32], &mix));
    let mu = FITQ_MIX.unpack_all(&mix);
    assert_eq!(&mu[..32 * 32], full.as_slice());
    assert_eq!(&mu[32 * 32..], full.as_slice());
}
