use tessera_gpukit::testing;
use tessera_intel_linear as _;
use tessera_intel_linear::testutil::{
    Device, across, check_delta_parity, check_step4_cpu, conv_graph, intel_gpu, picks, ragged_delta,
};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_run_device as _;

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

#[test]
fn delta_hardware_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat);
    let batches: Vec<(Vec<u32>, Vec<u32>)> = vec![
        (
            (0..12).map(|_| 0).chain((0..10).map(|_| 2)).collect(),
            (0..12).chain(0..10).collect(),
        ),
        (vec![0, 0, 2], vec![12, 12, 10]),
        (vec![0, 2, 2], vec![0, 11, 12]),
    ];
    check_delta_parity(&dev, &settings, 4, [32, 16, 128, 128], &batches, 41, 2e-4);
    check_delta_parity(&dev, &settings, 4, [32, 16, 64, 64], &batches, 43, 2e-4);
}

#[test]
fn delta_step4_cpu() {
    check_step4_cpu(env!("CARGO_TARGET_TMPDIR").as_ref());
}
