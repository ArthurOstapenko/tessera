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
    let at = [
        (0, 0),
        (1, 0),
        (0, 1),
        (8, 0),
        (0, 8),
        (9, 9),
        (15, 15),
        (7, 12),
    ];
    let cases: [(Codebook, u32, [u32; 8]); 4] = [
        (
            Codebook::Pmcgx,
            3,
            [
                0x3f90_0000,
                0x3f30_0000,
                0xc040_0000,
                0xbfe0_0000,
                0xbf20_0000,
                0xbf80_0000,
                0x3fd0_0000,
                0x3f60_0000,
            ],
        ),
        (
            Codebook::Pmcgx,
            5,
            [
                0x3f20_0000,
                0xbff0_0000,
                0x3d80_0000,
                0xc040_0000,
                0x3f90_0000,
                0xbd00_0000,
                0x3fe0_0000,
                0x3f30_0000,
            ],
        ),
        (
            Codebook::Pmul1xF16,
            3,
            [
                0xbf66_6980,
                0xbec2_0800,
                0x3f5a_4900,
                0xbfc3_c380,
                0xbe9b_eb00,
                0x3f18_7400,
                0x3f8a_9800,
                0x4005_d460,
            ],
        ),
        (
            Codebook::Pmul1xF16,
            5,
            [
                0x3f6b_9c00,
                0x3f0e_0f00,
                0x3fae_1bc0,
                0xbf2b_8280,
                0x3d42_0800,
                0x3fb7_a300,
                0xbfda_4900,
                0x3ead_3e00,
            ],
        ),
    ];
    for (book, k2, want_bits) in cases {
        let tile: Vec<u8> = (0..16 * k2 as usize).map(|j| (37 * j + 11) as u8).collect();
        let form = form_for_half(k2, book).unwrap();
        let buf = packed(16, 16, 1, &tile);
        let all = form.unpack_all(&buf);
        let got_bits = at.map(|(row, col)| all[col * 16 + row].to_bits());
        assert_eq!(got_bits, want_bits, "{book:?} k2={k2}");
        for (i, &v) in all.iter().enumerate() {
            assert_eq!(
                form.unpack(&buf, i).to_bits(),
                v.to_bits(),
                "{book:?} k2={k2} idx={i}"
            );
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
    let want = rotated(
        &TRELLIS_K1P5_PMUL1X_F16.unpack_all(&codes),
        128,
        128,
        &suh,
        &svh,
    );
    assert_eq!(TRELLIS_K1P5_PMUL1X_F16_ROT.unpack_all(&file), want);
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    assert_eq!(
        TRELLIS_K1P5_PMUL1X_F16_ROT.split(&file).unwrap(),
        [codes, floats(&suh), floats(&svh)]
    );
}
