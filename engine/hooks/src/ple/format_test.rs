use super::format::NF4_LUT;
use crate::{PleConfig, PleRowFormat, PleShard, PleStore};
use tessera_graph::Bf16;
use tessera_testkit::Scratch;

#[test]
fn nf4_row_scale() {
    let dir = Scratch::new("ple-nf4");
    let (path, odd) = (dir.join("nf4.bin"), dir.join("odd.bin"));
    let (dim, stride, scale) = (16usize, 12usize, Bf16::from(0.75f32));
    let mut raw = vec![0xEEu8; stride * 2];
    for i in 0..8usize {
        raw[i] = ((2 * i) as u8) | (((2 * i + 1) as u8) << 4);
        raw[stride + i] = (((15 - 2 * i) as u8) & 0x0F) | (((14 - 2 * i) as u8) << 4);
    }
    raw[8..10].copy_from_slice(&scale.0.to_le_bytes());
    raw[stride + 8..stride + 10].copy_from_slice(&Bf16::from(0.25f32).0.to_le_bytes());
    std::fs::write(&path, &raw).unwrap();
    let mk = |s, d| {
        PleConfig::direct(
            path.clone(),
            0,
            PleRowFormat::Nf4RowScale { stride: s },
            2,
            d,
            4,
        )
    };
    let out = PleStore::open(mk(stride, dim))
        .unwrap()
        .fill_tokens(&[0, 1], 2)
        .unwrap();
    let want: Vec<f32> = (0..16)
        .map(|i| NF4_LUT[i] * f32::from(scale))
        .chain((0..16).map(|i| NF4_LUT[15 - i] * 0.25f32))
        .collect();
    assert_eq!(out.floats().unwrap(), want);
    assert!(PleStore::open(mk(8, 3)).is_err() && PleStore::open(mk(9, dim)).is_err());
    std::fs::write(&odd, [0u8; 5]).unwrap();
    assert!(PleShard::from_file(odd, 0, 4).is_err());
}
