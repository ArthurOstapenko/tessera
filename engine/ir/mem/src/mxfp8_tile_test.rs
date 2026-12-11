use crate::form::{Form, named};
use crate::mxfp8_tile::{HEAD, Mxfp8Tile, ROW_STEP, dims, place};

/// Rows past one full tile, over many block scales.
fn rows_and_data() -> (usize, usize, Vec<f32>) {
    let (rows, cols) = (144, 256);
    let data = (0..rows * cols)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 2f32.powi((i / 32 % 9) as i32 - 4))
        .collect();
    (rows, cols, data)
}

#[test]
fn tile_codes() {
    let (rows, cols, data) = rows_and_data();
    let mx = named("mxfp8").expect("mxfp8 form");
    let bytes = Mxfp8Tile.pack_shape(&[rows, cols], &data);
    assert_eq!(named("mxfp8_tile").expect("tile form").name(), "mxfp8_tile");
    assert_eq!(dims(&bytes), Some((rows, cols)));
    assert_eq!(bytes.len(), HEAD + rows * cols / 64 * ROW_STEP);
    assert_eq!(bytes.len(), Mxfp8Tile.bytes(rows * cols));
    assert!(
        Mxfp8Tile.fits_shape(&[rows, cols], &bytes) && !Mxfp8Tile.fits_shape(&[cols, rows], &bytes)
    );
    // Same scales and codes as `mxfp8`, so the same values.
    let flat = mx.pack_shape(&[rows, cols], &data);
    assert_eq!(Mxfp8Tile.unpack_all(&bytes), mx.unpack_all(&flat));
    for (r, c) in [(0, 0), (5, 48), (127, 255), (128, 0), (143, 200)] {
        let blk = (r * cols + c) / 32 * 33;
        let (code, scale) = place(rows, cols, r, c);
        assert_eq!(
            (bytes[code], bytes[scale]),
            (flat[blk + 1 + c % 32], flat[blk]),
            "{r},{c}"
        );
    }
}

#[test]
fn tile_steps_load_whole() {
    let (rows, cols, _) = rows_and_data();
    // A full tile's step: codes then scales, 8448 bytes.
    let (first, last) = (place(rows, cols, 0, 64), place(rows, cols, 127, 127));
    assert_eq!(first.0, HEAD + 128 * ROW_STEP);
    assert_eq!(last.1 + 1 - first.0, 128 * ROW_STEP);
    // The partial tile's steps hold only its 16 rows.
    let (code, scale) = place(rows, cols, 128, 64);
    assert_eq!(
        (code, scale - code),
        (HEAD + 128 * 4 * ROW_STEP + 16 * ROW_STEP, 16 * 64)
    );
}
