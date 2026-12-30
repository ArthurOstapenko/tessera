//! Dense pair decode knob: kernel text selection.

use crate::dense_meta;

/// Books and rows the kernel's pair guard admits.
fn pair_fast(book: u32, rows: usize) -> bool {
    book == 2 || (book == 0 && rows == 1)
}

/// Whether the kernel text takes the paired path.
fn selects_pair(text: &str, book: u32, rows: usize) -> bool {
    let guard = "#if TRELLIS_PAIR_DECODE && TRELLIS_PAIR_FAST(TRELLIS_BOOK, TRELLIS_ROWS)";
    assert!(text.contains(guard), "the pair guard is missing");
    let on = text.contains("#define TRELLIS_PAIR_DECODE 1u");
    assert!(
        on || text.contains("#define TRELLIS_PAIR_DECODE 0u"),
        "the knob define is missing"
    );
    on && pair_fast(book, rows)
}

/// Knob off pairs nothing. Knob on pairs fast entries.
#[test]
fn pair_decode_kernel_path() {
    for k2 in [4u32, 6, 8] {
        for book in 0..5u32 {
            for rows in [1usize, 2, 4, 8, 16] {
                for tile_read in 0..=1usize {
                    let at = format!("k2={k2} book={book} rows={rows} tile_read={tile_read}");
                    let off = dense_meta(k2, book, rows, 1, tile_read, 0, false).0;
                    assert!(!selects_pair(off, book, rows), "knob off pairs {at}");
                    let on = dense_meta(k2, book, rows, 1, tile_read, 1, false).0;
                    assert_eq!(selects_pair(on, book, rows), pair_fast(book, rows), "{at}");
                }
            }
        }
    }
}
