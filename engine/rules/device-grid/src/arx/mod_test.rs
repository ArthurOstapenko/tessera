use super::{
    KERNEL, MULTI_LANE_BYTES, PIPE_GATHER_BYTES, SINGLE_CTA_BYTES, SINGLE_LANE_BYTES, SPLIT_KERNEL,
    TWO_RANK_BYTES, TWO_SHOT_BYTES, Tune, default_single_lane, default_two_shot, include,
    pipe_align, resolve_knobs, send_fit, use_pipe_gather, use_single_cta, use_single_lane,
};
use tessera_engine_comm::{ArxLink, Fabric, Port, single_lane_for};
use tessera_lower::{Knobs, knob_faults};
use tessera_mem::DType;

#[test]
fn arx_kernel_flattens() {
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    let flat = |n, k| {
        tessera_device::flatten(n, k, &include, &options)
            .unwrap()
            .text
    };
    let (text, split_text) = (flat("arx.cu", KERNEL), flat("arx_split.cu", SPLIT_KERNEL));
    let d = "(norm_flags & NORM_PLUS_ONE) != 0u";
    let f = "fmaf(rx, w.x, plus_one ? rx : -0.0f)";
    assert!(
        split_text.contains("tessera_arx_one_send_bf16io_bf16")
            && split_text.contains("tessera_arx_one_wait_bf16io_bf16")
            && split_text.contains("tessera_arx_one_wait_norm_bf16io_bf16")
            && split_text.contains(d)
            && split_text.contains(f)
            && text.matches(d).count() == 3
            && text.contains(f)
    );
    assert!(
        text.contains("copy_self_one")
            && text.contains("copy_self_rows")
            && text.contains("ranges_disjoint")
            && text.contains("tessera_arx_one_bf16")
            && text.contains("tessera_arx_two_bf16")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_bf16")
            && text.contains("ARX_GR_DEF(tessera_arx_gr_bf16")
            && text.contains("ARX_GR_DEF(tessera_arx_gr1_bf16")
            && text.contains("tessera_arx_one_norm_fp8")
            && text.contains("tessera_arx_one_bf16io_fp8")
            && text.contains("tessera_arx_one_norm_bf16io_fp8")
            && text.contains("tessera_arx_two_norm_fp8")
            && text.contains("tessera_arx_two_norm_bf16io_fp8")
            && text.contains("tessera_arx_two_bf16io_fp8")
            && text.contains("tessera_arx_allgather_bf16io")
            && text.contains("tessera_arx_allgather_uneven")
            && text.contains("tessera_arx_allgather_uneven_bf16io")
            && text.contains("tessera_arx_move_fwd")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_rs_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr_bf16io_fp8")
            && text.contains("ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8")
            && text.contains("scatter_round")
            && text.contains("SEND_BYTES = 64ull << 20")
            && text.contains("PIECES = 16")
            && text.contains("unpack_self_pieces")
            && text.contains("DIRECT_OFF")
            && text.contains("MODE_DIRECT_FULL")
            && text.contains("direct_ack")
            && text.contains("ST_DIRECT_SEQ")
            && text.contains("is_direct_send")
            && text.contains("publish_work")
            && text.contains("for (u64 off = 0ull; off < u64(len);)")
            && text.contains("off += u64(chunk);")
            && text.contains("ARX_FP4_WIRE")
            && text.contains("FP8_CHUNK_BYTES = 640ull")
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
    assert_eq!(def.two_shot_bytes(|| default_two_shot(4)), TWO_SHOT_BYTES);
    assert_eq!(def.two_shot_bytes(|| default_two_shot(6)), 192 << 10);
    assert_eq!(def.two_shot_bytes(|| default_two_shot(8)), 128 << 10);
    let sl_def = (def.multi_lane_bytes(), def.two_rank_bytes());
    assert_eq!((MULTI_LANE_BYTES, SINGLE_CTA_BYTES), (16 << 10, 32 << 10));
    assert_eq!(sl_def, (MULTI_LANE_BYTES, TWO_RANK_BYTES));
    let g = resolve_knobs(&def_knobs, "sm_121a", 48, 4, 2);
    assert_eq!(g.single_cta_bytes, 32 << 10);
    assert_eq!(g.single_lane_bytes, 16 << 10);
    assert_eq!(
        def.single_lane_bytes(|| default_single_lane(4, 1, sl_def)),
        SINGLE_LANE_BYTES
    );
    assert_eq!(
        def.single_lane_bytes(|| default_single_lane(6, 2, sl_def)),
        MULTI_LANE_BYTES
    );
    assert_eq!(
        def.single_lane_bytes(|| default_single_lane(5, 2, sl_def)),
        SINGLE_LANE_BYTES
    );
    assert_eq!(
        def.single_lane_bytes(|| default_single_lane(2, 2, sl_def)),
        TWO_RANK_BYTES
    );
    assert_eq!(def.single_cta_bytes(), SINGLE_CTA_BYTES);
    assert_eq!(def.pipe_gather_bytes(), PIPE_GATHER_BYTES);

    // Default dispatch behavior around exact boundaries.
    let sl4 = def.single_lane_bytes(|| default_single_lane(4, 1, sl_def));
    assert!(use_single_lane(SINGLE_LANE_BYTES, sl4));
    assert!(!use_single_lane(SINGLE_LANE_BYTES + 1, sl4));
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
    ov_knobs.parse("arx_sum:single_cta_bytes=65536").unwrap();
    ov_knobs.parse("arx_sum:pipe_gather_bytes=262144").unwrap();
    let ov = Tune::of(&ov_knobs);
    let ov_sl = ov.single_lane_bytes(|| default_single_lane(4, 1, sl_def));
    assert_eq!(ov_sl, 65536);
    assert_eq!(ov.single_cta_bytes(), 65536);
    assert_eq!(ov.pipe_gather_bytes(), 262144);
    assert!(!use_single_lane(SINGLE_LANE_BYTES, ov_sl));
    assert!(use_single_lane(65536, ov_sl));
    assert!(use_single_cta(65536, ov.single_cta_bytes()));
    assert!(!use_single_cta(65537, ov.single_cta_bytes()));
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
    assert!(!use_single_lane(
        1,
        zero.single_lane_bytes(|| default_single_lane(4, 1, sl_def))
    ));
    assert!(!use_single_cta(1, zero.single_cta_bytes()));
    assert!(use_pipe_gather(DType::Bf16, 1, zero.pipe_gather_bytes()));

    // Inline completion trailer must still fit inside `ArxLink::SLOT_BYTES`.
    let high = 128usize << 20;
    assert!(use_single_lane(ArxLink::SLOT_BYTES - 8, high));
    assert!(!use_single_lane(ArxLink::SLOT_BYTES - 7, high));
    assert!(!use_single_lane(ArxLink::SLOT_BYTES, high));

    // Multi-rail and two-rank thresholds override uneven defaults group-wide.
    let mut rail = Knobs::default();
    rail.parse("arx_sum:multi_lane_bytes=98304").unwrap();
    rail.parse("arx_sum:two_rank_bytes=16384").unwrap();
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 4, 2).single_lane_bytes,
        98304
    );
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 6, 2).single_lane_bytes,
        98304
    );
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 2, 2).single_lane_bytes,
        16384
    );
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 4, 1).single_lane_bytes,
        SINGLE_LANE_BYTES
    );
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 5, 2).single_lane_bytes,
        SINGLE_LANE_BYTES
    );
    rail.parse("arx_sum:single_lane_bytes=65536").unwrap();
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 4, 2).single_lane_bytes,
        65536
    );
    assert_eq!(
        resolve_knobs(&rail, "sm_121a", 20, 2, 2).single_lane_bytes,
        65536
    );
    let mut chip_rail = Knobs::default();
    chip_rail
        .parse("arx_sum:multi_lane_bytes=98304,chip=sm_121")
        .unwrap();
    assert_eq!(
        resolve_knobs(&chip_rail, "sm_121a", 20, 4, 2).single_lane_bytes,
        MULTI_LANE_BYTES
    );

    // Out-of-range values above 128 MiB are rejected.
    let too_big = (128usize << 20) + 1;
    for name in [
        "single_lane_bytes",
        "multi_lane_bytes",
        "two_rank_bytes",
        "single_cta_bytes",
        "pipe_gather_bytes",
    ] {
        let mut bad = Knobs::default();
        assert!(bad.parse(&format!("arx_sum:{name}={too_big}")).is_err());
    }
}

#[test]
fn single_lane_balance() {
    for ranks in 2..=8usize {
        for lanes in 1..=4usize {
            let mut tx = vec![vec![0usize; lanes]; ranks];
            let mut rx = vec![vec![0usize; lanes]; ranks];
            let mut tot = vec![0usize; lanes];
            for (r, tr) in tx.iter_mut().enumerate() {
                for (p, rp) in rx.iter_mut().enumerate().filter(|(p, _)| *p != r) {
                    let l = single_lane_for(r, p, ranks, lanes);
                    (tr[l], rp[l], tot[l]) = (tr[l] + 1, rp[l] + 1, tot[l] + 1);
                }
            }
            for c in tx.iter().chain(&rx).chain([&tot]) {
                assert!(*c.iter().max().unwrap() - *c.iter().min().unwrap() <= 1);
            }
        }
    }
    let mesh = Fabric::Mesh(
        [("a", 3), ("b", 3)]
            .map(|(d, gid)| Port {
                device: d.into(),
                gid,
                tclass: 0,
            })
            .to_vec(),
    );
    assert_eq!(mesh.lanes(), 2);
    let (mut scoped, mut on) = (Knobs::default(), Knobs::default());
    scoped.parse("arx_sum:direct_stage=1,chip=sm_121").unwrap();
    on.parse("arx_sum:direct_stage=1").unwrap();
    assert!(!resolve_knobs(&Knobs::default(), "sm_121a", 20, 6, 2).direct_stage);
    assert!(!resolve_knobs(&scoped, "sm_121a", 20, 6, 2).direct_stage);
    assert!(resolve_knobs(&on, "sm_121a", 20, 6, 2).direct_stage);
    assert!(resolve_knobs(&on, "sm_120a", 48, 4, 2).direct_stage);

    let fp4 = |k: &Knobs| {
        let r = resolve_knobs(k, "sm_121a", 48, 2, 2);
        (r.wire_fp4, r.wire_fp4_ops)
    };
    let (mut c, mut g) = (Knobs::default(), Knobs::default());
    c.parse("arx_sum:wire_fp4=rfp4,chip=sm_121").unwrap();
    g.parse("arx_sum:wire_fp4=lm4").unwrap();
    g.parse("arx_sum:wire_fp4_ops=2").unwrap();
    assert_eq!(
        (fp4(&Knobs::default()), fp4(&c), fp4(&g)),
        ((0, 0), (0, 0), (3, 2))
    );
    assert!(g.parse("arx_sum:wire_fp4=2").is_err() && g.parse("arx_sum:wire_fp4_ops=3").is_err());
}
