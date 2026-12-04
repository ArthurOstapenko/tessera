use super::{
    KERNEL, PIPE_GATHER_BYTES, SELF_COPY, SINGLE_CTA_BYTES, SINGLE_LANE_BYTES, TWO_SHOT_BYTES,
    Tune, WIRE, pipe_align, send_fit, sum_chunk, use_pipe_gather, use_single_cta, use_single_lane,
    wire_elems,
};
use tessera_engine_comm::ArxLink;
use tessera_lower::{Knobs, knob_faults};
use tessera_mem::DType;

#[test]
fn arx_kernel_flattens() {
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    let text = tessera_device::flatten(
        "arx.cu",
        KERNEL,
        &|name| match name {
            "self_copy.cuh" => Some(SELF_COPY.to_string()),
            "arx_wire.cuh" => Some(WIRE.to_string()),
            _ => None,
        },
        &options,
    )
    .unwrap()
    .text;
    assert!(
        text.contains("copy_self_one")
            && text.contains("copy_self_rows")
            && text.contains("ranges_disjoint")
            && text.contains("tessera_arx_one_norm_fp8")
            && text.contains("tessera_arx_one_bf16io_fp8")
            && text.contains("tessera_arx_one_norm_bf16io_fp8")
            && text.contains("tessera_arx_two_bf16io_fp8")
            && text.contains("tessera_arx_allgather_bf16io")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8")
            && text.contains("scatter_round")
            && text.contains("SEND_BYTES = 64ull << 20")
            && text.contains("PIECES = 16")
            && text.contains("direct_dst")
            && text.contains("for (u64 off = 0ull; off < u64(len);)")
            && text.contains("off += u64(chunk);")
    );
    for wire in [DType::F32, DType::Bf16, DType::Fp8] {
        let align = pipe_align(wire);
        let max_part = ((send_fit(wire, 4) / 4) / align) * align;
        assert!(max_part > 0 && max_part.is_multiple_of(align));
        assert!(max_part * 4 <= send_fit(wire, 4));
    }
    let disjoint =
        |a: u64, al: u64, b: u64, bl: u64| (a <= b && al <= b - a) || (b <= a && bl <= a - b);
    assert!(disjoint(0x1000, 0x400, 0x1400, 0x400));
    assert!(disjoint(0x1400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(0x1000, 0x800, 0x1400, 0x400));
    assert!(!disjoint(0x1000, 0x401, 0x1400, 0x400));
    assert!(disjoint(u64::MAX - 0x400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(u64::MAX - 0x400, 0x400, u64::MAX - 0x200, 0x200));
}

#[test]
fn sum_chunk_bounds() {
    for wire in [DType::F32, DType::Bf16, DType::Fp8] {
        let one_max = match wire {
            DType::Fp8 => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
            _ => wire_elems(wire, ArxLink::SLOT_BYTES),
        };
        for ranks in [2usize, 4] {
            let align = match wire {
                DType::Fp8 => ranks * 1024,
                _ => ranks * 8,
            };
            let two_max = (send_fit(wire, ranks) / align) * align;
            let high = ArxLink::SLOT_BYTES + (8 << 20);
            let over = (wire_elems(wire, ArxLink::SLOT_BYTES + (2 << 20)) / align) * align;
            let under = (wire_elems(wire, ArxLink::SLOT_BYTES - (4 << 20)) / align) * align;
            if over <= two_max && over > one_max {
                assert_eq!(sum_chunk(over, wire, ranks, true, high), (over, true));
            }
            let (step, two) = sum_chunk(under, wire, ranks, true, high);
            assert!(!two && step <= one_max && step == under);
            assert_eq!(
                sum_chunk(one_max + align, wire, ranks, false, 256 << 10),
                (one_max, false)
            );
            assert_eq!(
                sum_chunk(one_max + 3, wire, ranks, true, 256 << 10),
                (one_max, false)
            );
        }
    }
}

#[test]
fn rs_offset_bounds() {
    // Near u32::MAX aligned to 1024 without allocating.
    let len = u32::MAX - (u32::MAX % 1024);
    let max_part = 16u32 << 20;
    let (mut off, mut rounds) = (0u64, 0usize);
    while off < u64::from(len) {
        let chunk = (u64::from(len) - off).min(u64::from(max_part)) as u32;
        assert!(chunk > 0);
        off += u64::from(chunk);
        rounds += 1;
        assert!(rounds <= 300);
    }
    assert_eq!(off, u64::from(len));
    assert_eq!(
        rounds,
        u64::from(len).div_ceil(u64::from(max_part)) as usize
    );
}

#[test]
fn arx_threshold_knobs() {
    assert!(knob_faults().is_empty(), "{:?}", knob_faults());
    let def_knobs = Knobs::default();
    let def = Tune::of(&def_knobs);
    assert_eq!(def.two_shot_bytes(), TWO_SHOT_BYTES);
    assert_eq!(def.single_lane_bytes(), SINGLE_LANE_BYTES);
    assert_eq!(def.single_cta_bytes(), SINGLE_CTA_BYTES);
    assert_eq!(def.pipe_gather_bytes(), PIPE_GATHER_BYTES);

    // Default dispatch behavior around exact boundaries.
    assert!(use_single_lane(
        true,
        SINGLE_LANE_BYTES,
        def.single_lane_bytes()
    ));
    assert!(!use_single_lane(
        true,
        SINGLE_LANE_BYTES + 1,
        def.single_lane_bytes()
    ));
    assert!(!use_single_lane(false, 1024, def.single_lane_bytes()));
    assert!(use_single_cta(SINGLE_CTA_BYTES, def.single_cta_bytes()));
    assert!(!use_single_cta(
        SINGLE_CTA_BYTES + 1,
        def.single_cta_bytes()
    ));
    // 512 Ki elems of bf16 == 1 MiB == PIPE_GATHER_BYTES.
    assert!(!use_pipe_gather(
        DType::Bf16,
        PIPE_GATHER_BYTES / 2,
        def.pipe_gather_bytes()
    ));
    assert!(use_pipe_gather(
        DType::Bf16,
        PIPE_GATHER_BYTES / 2 + 1,
        def.pipe_gather_bytes()
    ));

    // Overridden thresholds flip the dispatch decisions.
    let mut ov_knobs = Knobs::default();
    ov_knobs.parse("arx_sum:single_lane_bytes=65536").unwrap();
    ov_knobs.parse("arx_sum:single_cta_bytes=32768").unwrap();
    ov_knobs.parse("arx_sum:pipe_gather_bytes=262144").unwrap();
    let ov = Tune::of(&ov_knobs);
    assert_eq!(ov.single_lane_bytes(), 65536);
    assert_eq!(ov.single_cta_bytes(), 32768);
    assert_eq!(ov.pipe_gather_bytes(), 262144);
    assert!(!use_single_lane(
        true,
        SINGLE_LANE_BYTES,
        ov.single_lane_bytes()
    ));
    assert!(use_single_lane(true, 65536, ov.single_lane_bytes()));
    assert!(use_single_cta(32768, ov.single_cta_bytes()));
    assert!(!use_single_cta(32769, ov.single_cta_bytes()));
    assert!(use_pipe_gather(
        DType::Bf16,
        PIPE_GATHER_BYTES / 2,
        ov.pipe_gather_bytes()
    ));
    assert!(!use_pipe_gather(
        DType::Bf16,
        128 << 10,
        ov.pipe_gather_bytes()
    ));

    // Zero disables single-lane/CTA and pipelines non-empty gathers.
    let mut zero_knobs = Knobs::default();
    zero_knobs.parse("arx_sum:single_lane_bytes=0").unwrap();
    zero_knobs.parse("arx_sum:single_cta_bytes=0").unwrap();
    zero_knobs.parse("arx_sum:pipe_gather_bytes=0").unwrap();
    let zero = Tune::of(&zero_knobs);
    assert!(!use_single_lane(true, 1, zero.single_lane_bytes()));
    assert!(!use_single_cta(1, zero.single_cta_bytes()));
    assert!(use_pipe_gather(DType::Bf16, 1, zero.pipe_gather_bytes()));

    // Inline completion trailer must still fit inside `ArxLink::SLOT_BYTES`.
    let high = 128usize << 20;
    assert!(use_single_lane(true, ArxLink::SLOT_BYTES - 8, high));
    assert!(!use_single_lane(true, ArxLink::SLOT_BYTES - 7, high));
    assert!(!use_single_lane(true, ArxLink::SLOT_BYTES, high));

    // Out-of-range values above 128 MiB are rejected.
    let too_big = (128usize << 20) + 1;
    for name in ["single_lane_bytes", "single_cta_bytes", "pipe_gather_bytes"] {
        let mut bad = Knobs::default();
        assert!(bad.parse(&format!("arx_sum:{name}={too_big}")).is_err());
    }
}
