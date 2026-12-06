use tessera_intel_linear as _;
use tessera_intel_linear::testutil::{across, conv_graph, picks, ragged_delta};
use tessera_kernels as _;
use tessera_linear as _;

#[test]
fn delta_routes_native() {
    let g = ragged_delta(4, [32, 16, 128, 128], 2048);
    for rows in [1u64, 4, 8, 16] {
        assert_eq!(picks(&g, rows), ["intel_delta_dec_128"], "decode {rows}");
        assert_eq!(across(&g, rows), 4 * 32 * 2, "decode tiles {rows}");
    }
    for rows in [17u64, 64, 2048] {
        assert_eq!(picks(&g, rows), ["intel_delta_128"], "chunk {rows}");
        assert_eq!(across(&g, rows), 4 * 32 * 2, "chunk tiles {rows}");
    }
    let g64 = ragged_delta(4, [32, 16, 64, 64], 2048);
    assert_eq!(picks(&g64, 8), ["intel_delta_64"]);
}

#[test]
fn conv_routes_native() {
    for (taps, dilation, entry) in [(4u64, 1u64, "intel_conv_t4_d1"), (4, 3, "intel_conv_t4_d3")] {
        for rows in [1u64, 16, 17, 2048] {
            let g = conv_graph(4, 128, taps, dilation, 2048);
            assert_eq!(picks(&g, rows), [entry], "taps {taps} rows {rows}");
        }
    }
    let ple = conv_graph(2, 2048, 4, 3, 4096);
    assert_eq!(picks(&ple, 512), ["intel_conv_t4_d3"]);
}
