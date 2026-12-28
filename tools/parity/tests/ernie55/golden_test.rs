#[test]
fn baidu_golden() {
    let (cos, diff) = super::check_baidu_golden();
    assert!(
        cos >= 0.99999 && diff < 1e-4,
        "Baidu golden mismatch: cos={cos:.7}, max_abs={diff:.6}"
    );
}

/// A cyclic `H_res` moves stream 1 to stream 2 (`H_res^T`).
#[test]
fn mhc_mixes_transposed() {
    let diff = super::check_mhc_shift();
    assert!(
        diff < 1e-5,
        "stream 1 did not move to stream 2: max_abs={diff}"
    );
}
