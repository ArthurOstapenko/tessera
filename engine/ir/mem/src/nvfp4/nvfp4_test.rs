use crate::form::{Form, named};
use crate::nvfp4::{HEAD, NVFP4_MMA, ROW_BYTES, TILE, e2m1, e2m1_value, fit_block, place};
use tessera_graph::{E2M1, E4M3};

#[test]
fn nvfp4_mma_layout() {
    assert_eq!(named("nvfp4_mma").map(Form::name), Some("nvfp4_mma"));
    for i in 0..64u32 {
        let v = i as f32 * 0.125 - 4.0;
        assert_eq!(e2m1(v), E2M1::from(v).0, "{v}");
    }
    // Groups of 128 and 16 rows. Element 2j: low nibble.
    let (rows, k) = (144, 256);
    let mut data = vec![0.0f32; rows * k];
    data[129 * k + 130] = 6.0;
    data[129 * k + 131] = -1.0;
    data[2 * k] = 0.5;
    let bytes = NVFP4_MMA.pack_shape(&[rows, k], &data);
    assert_eq!(bytes.len(), HEAD + rows * k / TILE * ROW_BYTES);
    assert_eq!((bytes[4], bytes[8]), (k as u8, rows as u8));
    let g1 = HEAD + TILE * k / TILE * ROW_BYTES;
    let (at, scale) = place(16, 1, 130);
    assert_eq!(
        (at, scale),
        (16 * ROW_BYTES + 64 + 1, 16 * ROW_BYTES + 16 * 64 + 8)
    );
    assert_eq!((bytes[g1 + at] & 15, bytes[g1 + at] >> 4), (7, 0xA));
    // Row 2 swaps its first two 16-byte chunks.
    assert_eq!(place(128, 2, 0).0, 2 * 64 + 16);
    assert_ne!(bytes[HEAD + 2 * 64 + 16], 0);
    for (i, &want) in data.iter().enumerate() {
        assert!((NVFP4_MMA.unpack(&bytes, i) - want).abs() < 1e-6);
    }
    let flat = NVFP4_MMA.pack(&data[..200]);
    assert_eq!(flat.len(), NVFP4_MMA.bytes(200));
    assert_eq!(NVFP4_MMA.pack(&[]).len(), NVFP4_MMA.bytes(0));
    // A NaN turns only its block of 16 into NaN.
    data[17] = f32::NAN;
    let bytes = NVFP4_MMA.pack_shape(&[rows, k], &data);
    let nan: Vec<bool> = (0..48)
        .map(|i| NVFP4_MMA.unpack(&bytes, i).is_nan())
        .collect();
    assert_eq!(
        nan,
        (0..48).map(|i| (16..32).contains(&i)).collect::<Vec<_>>()
    );
}

#[test]
fn nvfp4_mma_fit() {
    let mut worse = 0.0f64;
    let mut best = 0.0f64;
    let data: Vec<f32> = (0..4096)
        .map(|i| (((i * 7919) % 1009) as f32 / 504.5 - 1.0).powi(3))
        .collect();
    let tensor = data.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 2688.0;
    for blk in data.chunks(16) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let rtn = E4M3::from(amax / (6.0 * tensor));
        let step = rtn.to_f32() * tensor;
        let (s, codes) = fit_block(blk, tensor);
        let fit = E4M3(s).to_f32() * tensor;
        for (j, &v) in blk.iter().enumerate() {
            worse += f64::from(v - e2m1_value(e2m1(v / step)) * step).powi(2);
            best += f64::from(v - e2m1_value(codes[j / 2] >> (4 * (j % 2))) * fit).powi(2);
        }
    }
    assert!(best < worse * 0.95, "{best} vs {worse}");
    let back = NVFP4_MMA.roundtrip(&data);
    let err: f64 = data
        .iter()
        .zip(&back)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    assert!((err - best).abs() < 1e-3 * best, "{err} vs {best}");
}
