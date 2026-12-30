//! Fast dense k4 single-simdgroup tensor-op helpers.

use crate::dense::TrellisTune;

/// Whether single-simdgroup 16KB dense k4 tensor-op prefill applies.
pub(crate) fn use_k4_sg(
    m: usize,
    book: u32,
    bits: u32,
    tune: TrellisTune<'_>,
    a8: u32,
    deq: bool,
) -> bool {
    a8 == 0
        && !deq
        && book == 3
        && bits == 8
        && tune.k4_sg() != 0
        && m >= tune.tx_min_rows()
        && !(tune.tx_bm128() != 0 && m >= 1024)
}

/// Entry name for single-simdgroup 16KB dense k4 matmul.
pub(crate) fn k4_sg_entry(bm: usize, gu: bool) -> &'static str {
    match (bm, gu) {
        (8, false) => "tm_densetx8_sg_pmul1xf16_k4",
        (16, false) => "tm_densetx16_sg_pmul1xf16_k4",
        (32, false) => "tm_densetx32_sg_pmul1xf16_k4",
        (48, false) => "tm_densetx48_sg_pmul1xf16_k4",
        (64, false) => "tm_densetx64_sg_pmul1xf16_k4",
        (8, true) => "tm_densetx8_gu_sg_pmul1xf16_k4",
        (16, true) => "tm_densetx16_gu_sg_pmul1xf16_k4",
        (32, true) => "tm_densetx32_gu_sg_pmul1xf16_k4",
        (48, true) => "tm_densetx48_gu_sg_pmul1xf16_k4",
        (64, true) => "tm_densetx64_gu_sg_pmul1xf16_k4",
        _ => panic!("unsupported k4_sg bm {bm}"),
    }
}
