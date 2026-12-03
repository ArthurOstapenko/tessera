use crate::p2p::{
    CROSS, CROSSOVER, LARGE_GRID, SLOT_BYTES, Schedule, ack_offset, area_bytes, intel_source, pick,
    source, wire_bytes,
};
use tessera_device::{Backend, Options, flatten};
use tessera_mem::DType;

#[test]
fn p2p_kernel_flattens() {
    let source = source();
    let mut texts = vec![intel_source()];
    for backend in [Backend::Cuda, Backend::Rocm] {
        let options = Options::plain(backend);
        let flat = flatten("p2p.kernel", &source, &|_| None, &options).unwrap();
        texts.push(flat.text);
    }
    for text in &texts {
        assert!(text.contains("tessera_p2p_sum"));
        assert!(text.contains("tessera_p2p_sum_bf16"));
        assert!(text.contains("tessera_p2p_sum_fp16"));
        assert!(text.contains("tessera_p2p_sum_fp8"));
        assert!(text.contains("tessera_p2p_rs_fp8"));
        assert!(text.contains("tessera_p2p_gather"));
        assert!(text.contains("tessera_p2p_gather_rows"));
        assert!(text.contains("tessera_p2p_gather_rows_bf16"));
        assert!(text.contains("tessera_p2p_gather_rows_fp16"));
        assert!(text.contains("tessera_p2p_gather_rows_fp8"));
        assert!(text.contains("sum_range"));
        assert!(text.contains("add_pair"));
        assert!(text.contains("seq_ptr"));
        assert!(text.contains("timeout_ticks"));
    }
}

#[test]
fn p2p_layout_and_schedule() {
    assert_eq!(ack_offset(4), 8 * SLOT_BYTES);
    assert_eq!(area_bytes(4), 8 * SLOT_BYTES + 4096);
    let p = |b, r, s, c| pick(b, b, r, s, c);
    assert_eq!(p(12 << 10, 4, Schedule::Auto, CROSS), (0, 1));
    assert_eq!(
        p(12 << 10, 4, Schedule::Auto, [0, 8 << 10]),
        (3, LARGE_GRID)
    );
    assert_eq!(p(CROSSOVER, 4, Schedule::Auto, CROSS), (2, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 8, Schedule::Auto, CROSS), (2, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 3, Schedule::Auto, CROSS), (1, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 6, Schedule::Auto, CROSS), (1, LARGE_GRID));
    assert_eq!(p(CROSSOVER, 2, Schedule::Auto, CROSS), (0, LARGE_GRID));
    assert_eq!(p(1 << 20, 4, Schedule::Auto, CROSS), (3, LARGE_GRID));
    assert_eq!(p(1 << 20, 8, Schedule::Auto, CROSS), (2, LARGE_GRID));
    assert_eq!(p(1 << 20, 4, Schedule::Fanout, CROSS), (0, LARGE_GRID));
    assert_eq!(p(128 << 10, 4, Schedule::Fanout, CROSS), (0, LARGE_GRID));
    assert_eq!(p(1024, 4, Schedule::Rounds, CROSS), (1, 1));
    assert_eq!(p(1024, 4, Schedule::Butterfly, CROSS), (2, 1));
    assert_eq!(p(1024, 8, Schedule::Butterfly, CROSS), (2, 1));
    assert_eq!(p(1024, 4, Schedule::Scatter, CROSS), (3, 1));
    assert_eq!(p(1024, 8, Schedule::Scatter, CROSS), (2, 1));
    assert_eq!(p(1024, 3, Schedule::Butterfly, CROSS), (1, 1));
    assert_eq!(p(1024, 2, Schedule::Butterfly, CROSS), (0, 1));

    // Narrow wire types keep small payloads in butterfly.
    assert_eq!(wire_bytes(65536, DType::F32), 256 << 10);
    assert_eq!(wire_bytes(65536, DType::Bf16), 128 << 10);
    assert_eq!(wire_bytes(65536, DType::Fp8), 65536 + 4096 * 2);
    for (elems, wire, sched) in [
        (8192, DType::Bf16, 2),
        (65536, DType::F32, 3),
        (65536, DType::Bf16, 2),
        (65536, DType::Fp8, 2),
        (131072, DType::Bf16, 3),
        (131072, DType::Fp8, 2),
        (262144, DType::Fp8, 3),
    ] {
        assert_eq!(
            pick(elems * 4, wire_bytes(elems, wire), 4, Schedule::Auto, CROSS),
            (sched, LARGE_GRID),
            "elems={elems} wire={wire:?}"
        );
    }
}
