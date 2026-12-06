use crate::block::INT4_G32;
use crate::form::Form;
use crate::screen::{GROUP, HEAD, Int4Bf16, MIN_SCALE, RECORD, RECORD_BYTES, err_step};
use tessera_graph::F16;

/// Error codes bound INT4 values against the BF16 rows.
#[test]
fn codes_bound_bf16() {
    // -8.0078125 rounds to -8.0 in BF16.
    let mut data = vec![-8.0078125f32; RECORD];
    data.extend((0..RECORD).map(|i| (i as f32 * 0.37).sin() * 0.031));
    let packed = Int4Bf16.pack(&data);
    for (b, block) in data.chunks(GROUP).enumerate() {
        let rec = HEAD + b / 8 * RECORD_BYTES;
        let (codes, scale) = (rec + b % 8 * 16, rec + RECORD / 2 + b % 8 * 2);
        let int4 = [&packed[scale..scale + 2], &packed[codes..codes + 16]].concat();
        let s = f32::from(F16(u16::from_le_bytes([int4[0], int4[1]]))).abs();
        let mut err = 0.0f64;
        for j in 0..block.len() {
            let d = Int4Bf16.unpack(&packed, b * GROUP + j) - INT4_G32.unpack(&int4, j);
            err += f64::from(d) * f64::from(d);
        }
        let code = f64::from(packed[rec + RECORD / 2 + RECORD / GROUP * 2 + b % 8]);
        let bound = code * f64::from(s.max(MIN_SCALE) * err_step());
        assert!(err.sqrt() <= bound, "block {b}: {} > {bound}", err.sqrt());
    }
}

#[test]
fn elements_invert_bytes() {
    for n in [32, 256, 288, 8192] {
        assert_eq!(Int4Bf16.elements(Int4Bf16.bytes(n)), n);
    }
}
