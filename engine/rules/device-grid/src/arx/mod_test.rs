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
    let (d, f) = (
        "(norm_flags & NORM_PLUS_ONE) != 0u",
        "fmaf(rx, w.x, plus_one ? rx : -0.0f)",
    );
    let sp_need = "tessera_arx_one_send_bf16io_bf16 tessera_arx_one_wait_bf16io_bf16 \
        tessera_arx_one_wait_norm_bf16io_bf16 tessera_arx_gr_send_##SUF tessera_arx_gr_wait_##SUF \
        tessera_arx_rs_send_##SUF tessera_arx_rs_wait_##SUF tessera_arx_ag_send##SUF \
        tessera_arx_ag_wait##SUF";
    let mn_need = "copy_self_one copy_self_rows ranges_disjoint tessera_arx_one_bf16 \
        tessera_arx_two_bf16 ARX_GR_DEF(tessera_arx_rs_bf16 ARX_GR_DEF(tessera_arx_gr_bf16 \
        ARX_GR_DEF(tessera_arx_gr1_bf16 tessera_arx_one_norm_fp8 tessera_arx_one_bf16io_fp8 \
        tessera_arx_one_norm_bf16io_fp8 tessera_arx_two_norm_fp8 tessera_arx_two_norm_bf16io_fp8 \
        tessera_arx_two_bf16io_fp8 tessera_arx_allgather_bf16io tessera_arx_allgather_uneven \
        tessera_arx_allgather_uneven_bf16io tessera_arx_move_fwd ARX_GR_DEF(tessera_arx_rs_fp8 \
        ARX_GR_DEF(tessera_arx_rs_bf16io_fp8 ARX_GR_DEF(tessera_arx_gr_bf16io_fp8 \
        ARX_GR_DEF(tessera_arx_gr1_bf16io_fp8 scatter_round unpack_self_pieces DIRECT_OFF \
        MODE_DIRECT_FULL direct_ack ST_DIRECT_SEQ is_direct_send publish_work";
    assert!(
        sp_need.split_whitespace().all(|s| split_text.contains(s))
            && split_text.contains("ARX_GR_SPLIT(f32, F32, false)")
            && split_text.contains("ARX_GR_SPLIT(bf16io_fp8, Fp8, true)")
            && split_text.contains("ARX_RS_SPLIT(bf16io_fp8, Fp8, true)")
            && split_text.contains("ARX_AG_SPLIT(_bf16io, true)")
            && split_text.contains("ARX_FP4_WIRE")
            && split_text.contains(d)
            && split_text.contains(f)
    );
    assert!(
        mn_need.split_whitespace().all(|s| text.contains(s))
            && text.contains("SEND_BYTES = 64ull << 20")
            && text.contains("PIECES = 16")
            && text.contains("for (u64 off = 0ull; off < u64(len);)")
            && text.contains("off += u64(chunk);")
            && text.contains("ARX_FP4_WIRE")
            && text.contains("FP8_CHUNK_BYTES = 640ull")
            && text.matches(d).count() == 3
            && text.contains(f)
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
    let parse = |spec: &str| {
        let mut k = Knobs::default();
        spec.split_whitespace().for_each(|s| k.parse(s).unwrap());
        k
    };
    let (def_k, sl_def) = (Knobs::default(), (MULTI_LANE_BYTES, TWO_RANK_BYTES));
    let def = Tune::of(&def_k);
    for (r, w) in [(4, TWO_SHOT_BYTES), (6, 192 << 10), (8, 128 << 10)] {
        assert_eq!(def.two_shot_bytes(|| default_two_shot(r)), w);
    }
    let (sc, pg) = (def.single_cta_bytes(), def.pipe_gather_bytes());
    assert_eq!((def.multi_lane_bytes(), def.two_rank_bytes()), sl_def);
    assert_eq!(
        (MULTI_LANE_BYTES, sc, pg),
        (16 << 10, 32 << 10, PIPE_GATHER_BYTES)
    );
    let g = resolve_knobs(&def_k, "sm_121a", 48, 4, 2);
    assert_eq!(
        (g.single_cta_bytes, g.single_lane_bytes),
        (32 << 10, 16 << 10)
    );
    let dsl = |r, l| def.single_lane_bytes(|| default_single_lane(r, l, sl_def));
    for (r, l, w) in [
        (4, 1, SINGLE_LANE_BYTES),
        (6, 2, MULTI_LANE_BYTES),
        (5, 2, SINGLE_LANE_BYTES),
        (2, 2, TWO_RANK_BYTES),
    ] {
        assert_eq!(dsl(r, l), w);
    }
    let sl4 = dsl(4, 1);
    let (usl, usc, upg) = (use_single_lane, use_single_cta, use_pipe_gather);
    assert!(usl(SINGLE_LANE_BYTES, sl4) && !usl(SINGLE_LANE_BYTES + 1, sl4));
    assert!(usc(SINGLE_CTA_BYTES, sc) && !usc(SINGLE_CTA_BYTES + 1, sc));
    assert!(
        !upg(DType::Bf16, PIPE_GATHER_BYTES / 2, pg)
            && upg(DType::Bf16, PIPE_GATHER_BYTES / 2 + 1, pg)
    );
    let ov_k = parse(
        "arx_sum:single_lane_bytes=65536 arx_sum:single_cta_bytes=65536 arx_sum:pipe_gather_bytes=262144",
    );
    let ov = Tune::of(&ov_k);
    let ov_sl = ov.single_lane_bytes(|| default_single_lane(4, 1, sl_def));
    assert_eq!(
        (ov_sl, ov.single_cta_bytes(), ov.pipe_gather_bytes()),
        (65536, 65536, 262144)
    );
    assert!(!usl(SINGLE_LANE_BYTES, ov_sl) && usl(65536, ov_sl));
    assert!(usc(65536, 65536) && !usc(65537, 65536));
    assert!(
        upg(DType::Bf16, PIPE_GATHER_BYTES / 2, 262144) && !upg(DType::Bf16, 128 << 10, 262144)
    );
    let z_k =
        parse("arx_sum:single_lane_bytes=0 arx_sum:single_cta_bytes=0 arx_sum:pipe_gather_bytes=0");
    let z = Tune::of(&z_k);
    let zsl = z.single_lane_bytes(|| default_single_lane(4, 1, sl_def));
    assert!(
        !usl(1, zsl) && !usc(1, z.single_cta_bytes()) && upg(DType::Bf16, 1, z.pipe_gather_bytes())
    );
    let (hi, s) = (128usize << 20, ArxLink::SLOT_BYTES);
    assert!(usl(s - 8, hi) && !usl(s - 7, hi) && !usl(s, hi));
    let mut rail = parse("arx_sum:multi_lane_bytes=98304 arx_sum:two_rank_bytes=16384");
    let rsl = |k: &Knobs, r, l| resolve_knobs(k, "sm_121a", 20, r, l).single_lane_bytes;
    assert_eq!(
        (rsl(&rail, 4, 2), rsl(&rail, 6, 2), rsl(&rail, 2, 2)),
        (98304, 98304, 16384)
    );
    assert_eq!(
        (rsl(&rail, 4, 1), rsl(&rail, 5, 2)),
        (SINGLE_LANE_BYTES, SINGLE_LANE_BYTES)
    );
    rail.parse("arx_sum:single_lane_bytes=65536").unwrap();
    assert_eq!((rsl(&rail, 4, 2), rsl(&rail, 2, 2)), (65536, 65536));
    let sc_k = parse("arx_sum:multi_lane_bytes=98304,chip=sm_121");
    assert_eq!(rsl(&sc_k, 4, 2), MULTI_LANE_BYTES);
    let big = hi + 1;
    let ks = "single_lane_bytes multi_lane_bytes two_rank_bytes single_cta_bytes pipe_gather_bytes";
    for n in ks.split_whitespace() {
        assert!(
            Knobs::default()
                .parse(&format!("arx_sum:{n}={big}"))
                .is_err()
        );
    }
}

#[test]
fn single_lane_balance() {
    for ranks in 2..=8usize {
        for lanes in 1..=4usize {
            let (mut tx, mut rx, mut tot) = (
                vec![vec![0; lanes]; ranks],
                vec![vec![0; lanes]; ranks],
                vec![0; lanes],
            );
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
    let ps = [("a", 3), ("b", 3)].map(|(d, gid)| Port {
        device: d.into(),
        gid,
        tclass: 0,
    });
    assert_eq!(Fabric::Mesh(ps.to_vec()).lanes(), 2);
    let (mut scoped, mut on) = (Knobs::default(), Knobs::default());
    scoped.parse("arx_sum:direct_stage=1,chip=sm_121").unwrap();
    on.parse("arx_sum:direct_stage=1").unwrap();
    let ds = |k: &Knobs, a, g, r| resolve_knobs(k, a, g, r, 2).direct_stage;
    assert!(!ds(&Knobs::default(), "sm_121a", 20, 6) && !ds(&scoped, "sm_121a", 20, 6));
    assert!(ds(&on, "sm_121a", 20, 6) && ds(&on, "sm_120a", 48, 4));

    let fp4 = |k: &Knobs| {
        let r = resolve_knobs(k, "sm_121a", 48, 2, 2);
        (r.wire_fp4, r.wire_fp4_ops)
    };
    let (mut c, mut g, mut m6) = (Knobs::default(), Knobs::default(), Knobs::default());
    c.parse("arx_sum:wire_fp4=rfp4,chip=sm_121").unwrap();
    g.parse("arx_sum:wire_fp4=lm4").unwrap();
    g.parse("arx_sum:wire_fp4_ops=2").unwrap();
    m6.parse("arx_sum:wire_fp4=lm6").unwrap();
    assert_eq!(
        (fp4(&Knobs::default()), fp4(&c), fp4(&g), fp4(&m6)),
        ((0, 0), (0, 0), (3, 2), (4, 0))
    );
    assert!(g.parse("arx_sum:wire_fp4=2").is_err() && g.parse("arx_sum:wire_fp4_ops=3").is_err());
}
