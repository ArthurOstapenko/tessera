//! Half-integer trellis width (K1.5 / K2.5) decode, share, and split tests.

use tessera_graph::F16;
use tessera_mem::form::Form;
use tessera_mem::trellis::{
    Codebook, INPUT_SIDE, TRELLIS_K1P5_PMUL1X_F16, TRELLIS_K1P5_PMUL1X_F16_ROT,
    TRELLIS_K2P5_PMUL1X_F16, form_for, form_for_half, packed, parse_form, parse_form_half, rotated,
    turned_for, turned_for_half,
};

fn same_part(
    form: &dyn Form,
    whole: &[u8],
    [outer, size, inner]: [usize; 3],
    [at, take]: [usize; 2],
) {
    let part = form
        .share(whole, [outer, size, inner], [at, take])
        .expect("share");
    let got = form.unpack_all(&part);
    let all = form.unpack_all(whole);
    assert_eq!(got.len(), outer * take * inner);
    for o in 0..outer {
        let src = (o * size + at) * inner;
        let dst = o * take * inner;
        assert_eq!(&got[dst..dst + take * inner], &all[src..src + take * inner]);
    }
}

/// Half-integer K1.5 and K2.5 tiles match exlr8's loader bit-for-bit.
#[test]
fn half_width_tiles() {
    // Tile places as (row, col).
    let rows = [0, 1, 0, 8, 0, 9, 15, 7];
    let cols = [0, 0, 1, 0, 8, 9, 15, 12];
    let cases = [
        (Codebook::Pmcgx, 3),
        (Codebook::Pmcgx, 5),
        (Codebook::Pmul1xF16, 3),
        (Codebook::Pmul1xF16, 5),
    ];
    // Eight values per case, as f32 bits, in case order.
    let bits: [u32; 32] = [
        0x3f900000, 0x3f300000, 0xc0400000, 0xbfe00000, 0xbf200000, 0xbf800000, 0x3fd00000,
        0x3f600000, 0x3f200000, 0xbff00000, 0x3d800000, 0xc0400000, 0x3f900000, 0xbd000000,
        0x3fe00000, 0x3f300000, 0xbf666980, 0xbec20800, 0x3f5a4900, 0xbfc3c380, 0xbe9beb00,
        0x3f187400, 0x3f8a9800, 0x4005d460, 0x3f6b9c00, 0x3f0e0f00, 0x3fae1bc0, 0xbf2b8280,
        0x3d420800, 0x3fb7a300, 0xbfda4900, 0x3ead3e00,
    ];
    for ((book, k2), want_bits) in cases.into_iter().zip(bits.as_chunks::<8>().0) {
        let tile: Vec<u8> = (0..16 * k2 as usize).map(|j| (37 * j + 11) as u8).collect();
        let form = form_for_half(k2, book).unwrap();
        let buf = packed(16, 16, 1, &tile);
        let all = form.unpack_all(&buf);
        let place = |i: usize| all[cols[i] * 16 + rows[i]].to_bits();
        let got_bits: Vec<u32> = (0..8).map(place).collect();
        assert_eq!(got_bits, want_bits, "{book:?} k2={k2}");
        for (i, &v) in all.iter().enumerate() {
            let one = form.unpack(&buf, i).to_bits();
            assert_eq!(one, v.to_bits(), "{book:?} k2={k2} idx={i}");
        }
        assert_eq!(parse_form(form.name()), None);
        let want_book = if book == Codebook::Pmcgx { 2 } else { 3 };
        assert_eq!(parse_form_half(form.name()), Some((k2, want_book)));
    }
    for (name, want) in [
        ("trellis_k2", Some((4, 0))),
        ("trellis_k3_mul1", Some((6, 1))),
        ("trellis_k4_pmcgx", Some((8, 2))),
        ("trellis_k2_pmul1x_f16", Some((4, 3))),
        ("trellis_k3_pmul1x_f16", Some((6, 3))),
        ("trellis_k4_pmul1x_f16", Some((8, 3))),
        ("trellis_k2p5_pmul1x", Some((5, 4))),
        ("trellis_k1p5", None),
        ("trellis_k2p5_mul1", None),
        ("trellis_k5_pmul1x_f16", None),
        ("trellis_k2_pmul1x_f16_rot", None),
        ("trellis_k4p5_mul1_f16", None),
        ("trellis_k4p5_pmcgx", None),
        ("trellis_k4p5_pmul1x", None),
    ] {
        assert_eq!(parse_form_half(name), want, "{name}");
    }
    for non_pair in [Codebook::Mcg, Codebook::Mul1] {
        for k2 in [3, 5] {
            assert!(form_for_half(k2, non_pair).is_none());
            assert!(turned_for_half(k2, non_pair).is_none());
        }
    }
    for bad in [0x8000_0002u32, 0x8000_0003, u32::MAX] {
        for book in Codebook::ALL {
            assert!(form_for(bad, book).is_none());
            assert!(turned_for(bad, book).is_none());
        }
    }
}

/// Half-width shares, offsets, and rotated splits match full decodes.
#[test]
fn half_width_shares() {
    let noise = |n: usize, seed: u32| -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (s >> 16) as u8
            })
            .collect()
    };
    let k15 = packed(256, 256, 1, &noise(256 * 256 * 3 / 16, 11));
    same_part(&TRELLIS_K1P5_PMUL1X_F16, &k15, [1, 256, 256], [128, 128]);
    same_part(&TRELLIS_K1P5_PMUL1X_F16, &k15, [256, 256, 1], [128, 128]);

    let k25 = packed(256, 128, INPUT_SIDE, &noise(256 * 128 * 5 / 16, 29));
    same_part(&TRELLIS_K2P5_PMUL1X_F16, &k25, [128, 256, 1], [128, 128]);

    let codes = packed(128, 128, 1, &noise(128 * 128 * 3 / 16, 47));
    let suh: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 / 64.0).collect();
    let svh: Vec<f32> = (0..128).map(|i| 0.5 - i as f32 / 512.0).collect();
    let half = |v: &[f32]| {
        v.iter()
            .flat_map(|x| F16::from(*x).0.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let file = [codes.clone(), half(&suh), half(&svh)].concat();
    let (plain, rot) = (&TRELLIS_K1P5_PMUL1X_F16, &TRELLIS_K1P5_PMUL1X_F16_ROT);
    let want = rotated(&plain.unpack_all(&codes), 128, 128, &suh, &svh);
    assert_eq!(rot.unpack_all(&file), want);
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let parts = rot.split(&file).unwrap();
    assert_eq!(parts, [codes, floats(&suh), floats(&svh)]);
}

/// All 256 gate weights match the EXLR8 loader.
#[test]
fn k4p5_gate_tile() {
    let words: [u32; 36] = [
        0xc4f04b2e, 0x62498d86, 0x3bd0f29, 0xbc1759f3, 0x6880340f, 0x98e45dee, 0xf15e4e32,
        0x3178f407, 0xfc77a318, 0xf3cf048f, 0xc58b0c9a, 0x2b518568, 0x758837df, 0xdebbc0e4,
        0x4c5c1f7a, 0xf99c13eb, 0x1c5af095, 0x803e2f3d, 0x2adc5a33, 0xcc2bf80b, 0x74cc0c67,
        0xf2af8ce0, 0x7c8ccb23, 0x87749a8a, 0xd6e4d9cd, 0xc29b812b, 0x1048b782, 0x52ee44e1,
        0x6d9664c6, 0x23c4d45a, 0x7bd1f2ef, 0x9d0b2cf8, 0x82d137c5, 0x68b5ddaf, 0x1c5c7dce,
        0x214da540,
    ];
    let tile: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let (k2, cb) = (9, Codebook::Pmul1xF16);
    let form = form_for_half(k2, cb).unwrap();
    let bytes = packed(16, 16, 1, &tile);
    let values = form.unpack_all(&bytes);
    assert_eq!(values.len(), 256);
    let fnv = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    let le: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hash = le.into_iter().fold(0xcbf29ce484222325, fnv);
    assert_eq!(hash, 0xd6f9a6656a490f17);
    assert_eq!(parse_form_half(form.name()), Some((9, 3)));
    for book in Codebook::ALL {
        assert_eq!(form_for_half(k2, book).is_some(), book == cb);
        assert_eq!(turned_for_half(k2, book).is_some(), book == cb);
    }
}
