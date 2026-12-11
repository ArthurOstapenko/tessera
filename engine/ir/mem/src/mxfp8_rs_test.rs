use crate::form::{Form, named};
use crate::mxfp8_rs::{Mxfp8Rs, Mxfp8TileRs, assemble, assemble_tiled, dims};
use tessera_graph::E4M3;

#[test]
fn decodes_scaled_rows() {
    let cols = 256;
    let codes: Vec<u8> = (0..2 * cols)
        .map(|i| E4M3::from(i as f32 / 8.0 - 3.0).0)
        .collect();
    let bytes = assemble(cols, &codes, &[0.5, -2.0]);
    assert_eq!(named("mxfp8_rs").unwrap().name(), "mxfp8_rs");
    assert_eq!(
        (dims(&bytes), bytes.len()),
        (Some((2, cols)), 256 + 2 * 8 * 33 + 8)
    );
    assert!(Mxfp8Rs.fits_shape(&[2, cols], &bytes) && !Mxfp8Rs.fits_shape(&[4, 128], &bytes));
    assert!(bytes.len() <= Mxfp8Rs.bytes(2 * cols));
    let want: Vec<f32> = (0..2 * cols)
        .map(|i| f32::from(E4M3(codes[i])) * if i < cols { 0.5 } else { -2.0 })
        .collect();
    assert_eq!(Mxfp8Rs.unpack_all(&bytes), want);
    let tiled = assemble_tiled(cols, &codes, &[0.5, -2.0]);
    assert!(Mxfp8TileRs.fits_shape(&[2, cols], &tiled));
    assert_eq!(Mxfp8TileRs.unpack_all(&tiled), want);
    // A slot pads past the content. Files must not.
    let mut slot = bytes.clone();
    slot.resize(Mxfp8Rs.bytes(4 * cols), 0);
    assert_eq!(Mxfp8Rs.unpack_all(&slot), want);
    assert!(!Mxfp8Rs.fits_shape(&[2, cols], &slot));
    let data: Vec<f32> = (0..96).map(|i| (i as f32 - 40.0) * 0.03).collect();
    let back = Mxfp8Rs.unpack_all(&Mxfp8Rs.pack_shape(&[3, 32], &data));
    assert!(
        back.iter()
            .zip(&data)
            .all(|(b, d)| (b - d).abs() <= 0.07 * d.abs() + 1e-6)
    );
}
