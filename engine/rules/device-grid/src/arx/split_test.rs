use super::split::{
    balanced_part, can_rs_norm, can_split_sum, can_two_norm, kernel_count, norm_flags,
    one_norm_grid, split_ag_cfg, split_gr_max_part, split_rs_max_part,
};
use crate::arx::{
    LANES_RING_BIT, LANES_SINGLE_BIT, PIPE_GATHER_BYTES, SINGLE_CTA_BYTES, SINGLE_LANE_BYTES,
    TWO_SHOT_BYTES, default_two_shot, resolve_knobs,
};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, GatherOp, SliceOp};

#[test]
fn split_phase_eligibility() {
    let mut off = Knobs::default();
    off.parse("arx_sum:split_phase=0").unwrap();
    let mut chip_off = Knobs::default();
    chip_off.parse("arx_sum:split_phase=0,chip=sm_121").unwrap();
    assert!(resolve_knobs(&Knobs::default(), "sm_121a", 48, 6, 2).split_phase);
    assert!(!resolve_knobs(&off, "sm_121a", 48, 6, 2).split_phase);
    assert!(resolve_knobs(&chip_off, "sm_121a", 48, 6, 2).split_phase);
    let ok = |sp, br, m, nr, ts, n| can_split_sum(sp, br, m, nr, ts, n, DType::Bf16);
    let ts6 = default_two_shot(6);
    assert!(ok(true, false, true, 6, ts6, 4 * 3584) && !ok(true, false, true, 6, ts6, 1024 * 3584));
    assert!(!ok(false, false, true, 6, ts6, 4 * 3584) && !ok(true, true, true, 6, ts6, 4 * 3584));
    assert!(ok(true, false, false, 4, TWO_SHOT_BYTES, 4 * 3584));
    assert!(!ok(true, false, false, 4, TWO_SHOT_BYTES, 1024 * 3584));
    assert!(can_two_norm(2048, 6144, DType::Fp8, 4) && can_two_norm(64, 6144, DType::Fp8, 4));
    assert!(!can_two_norm(2040, 6144, DType::Fp8, 4) && !can_two_norm(2048, 6160, DType::Fp8, 4));
    assert!(!can_two_norm(2048, 8208, DType::Bf16, 4));
    assert!(can_rs_norm(512, 6144, DType::Fp8, 4) && can_rs_norm(16, 6144, DType::Bf16, 4));
    assert!(!can_rs_norm(510, 6144, DType::Fp8, 4) && !can_rs_norm(512, 6160, DType::Fp8, 4));
    assert!(!can_rs_norm(512, 8208, DType::Bf16, 4) && !can_rs_norm(2048, 6144, DType::Bf16, 2));
    assert!(!can_rs_norm(512, 9216, DType::Bf16, 2) && !can_rs_norm(16, 6144, DType::F16, 2));
    let a = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: Some(0),
        rows: 2048,
        width: 6144,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
        io_bf16: true,
        resid_bf16: false,
        out_bf16: true,
        save_bf16: false,
        ar_round_bf16: false,
        plus_one: false,
    };
    let f = |p, r| {
        let mut x = a;
        (x.plus_one, x.ar_round_bf16) = (p, r);
        norm_flags(&x)
    };
    assert_eq!((f(false, false), f(false, true)), (0b10101, 0b110101));
    assert_eq!((f(true, false), f(true, true)), (0b1010101, 0b1110101));
    // 3-row 4096 BF16 (24 KiB) collapses add_norm to 1 CTA.
    assert_eq!(one_norm_grid(3 * 4096 * 2, SINGLE_CTA_BYTES, 3, 48), 1);
    assert_eq!(one_norm_grid(4 * 4096 * 2, SINGLE_CTA_BYTES, 4, 48), 1);
    assert_eq!(one_norm_grid(8 * 4096 * 2, SINGLE_CTA_BYTES, 8, 48), 8);
    let kc = kernel_count;
    assert_eq!(
        (kc(false, None), kc(true, None), kc(false, Some(2))),
        (53, 99, 59)
    );
    assert_eq!(
        (kc(true, Some(0)), kc(true, Some(1)), kc(true, Some(2))),
        (105, 111, 113)
    );
    assert_eq!(balanced_part(31_457_280, 14_909_440, 1024), 10_485_760);
    assert_eq!(balanced_part(8_110_080, 4_194_304, 16), 4_055_040);
    assert_eq!(balanced_part(1_048_576, 4_194_304, 16), 4_194_304);
    let mk_op = |from, to, len, nr, wire, bf16| SliceOp {
        from,
        to,
        start: len,
        len,
        total: len * nr,
        wire,
        bf16,
    };
    for (en, len, wire, bf16, from, want) in [
        (true, 36_864, DType::F32, false, 0x1000, Some(0)),
        (true, 3_145_728, DType::Fp8, true, 0x1000, Some(3_145_728)),
        (true, 8_110_080, DType::F32, false, 0x1000, Some(4_055_040)),
        (true, 9_000_000, DType::F32, false, 0x1000, Some(3_000_000)),
        (false, 3_145_728, DType::Fp8, true, 0x1000, None),
        (true, 3_000_000, DType::F32, false, 0x1004, Some(0)),
        (true, 8_110_080, DType::F32, false, 0x1004, None),
    ] {
        let op = mk_op(from, 0x1000_0000, len, 4, wire, bf16);
        assert_eq!(
            split_gr_max_part(en, true, (1, 4), PIPE_GATHER_BYTES, 0, op),
            want
        );
    }
    // FP4/LM6 split gather_rows uses 640B/896B slot sizing.
    let (gr_big, gr_sm) = (
        mk_op(0x1000, 0x1000_0000, 20_971_520, 2, DType::Fp8, true),
        mk_op(0x1000, 0x1000_0000, 4096, 2, DType::Fp8, true),
    );
    let gr_chk = |mode, op| split_gr_max_part(true, true, (1, 2), PIPE_GATHER_BYTES, mode, op);
    assert_eq!(
        (
            gr_chk(0, gr_big),
            gr_chk(1, gr_big),
            gr_chk(4, gr_big),
            gr_chk(1, gr_sm)
        ),
        (
            Some(10_485_760),
            Some(20_971_520),
            Some(10_485_760),
            Some(0)
        )
    );
    // Split reduce_scatter eligibility across mesh, ring, alignment, and FP4.
    let (m5, m2) = (5_242_880u32, 2_621_440u32);
    for (en, mesh, nr, len, wire, from, want) in [
        (true, true, 2, m5 as usize, DType::Fp8, 0x1000, Some(m5)),
        (true, true, 4, m2 as usize, DType::Fp8, 0x1000, Some(m2)),
        (true, false, 4, m2 as usize, DType::Fp8, 0x1000, Some(m2)),
        (true, false, 2, m2 as usize, DType::Fp8, 0x1000, None),
        (false, true, 4, m2 as usize, DType::Fp8, 0x1000, None),
        (true, true, 4, m2 as usize, DType::Fp8, 0x1004, None),
        (true, true, 4, 512, DType::Fp8, 0x1000, None),
        (true, true, 4, 512, DType::Bf16, 0x1000, Some(512)),
    ] {
        let op = mk_op(from, 0x2000_0000, len, nr, wire, true);
        assert_eq!(split_rs_max_part(en, mesh, (1, nr), 0, op), want);
    }
    let rs_fp4 = mk_op(0x1000, 0x2000_0000, 20_971_520, 2, DType::Fp8, true);
    assert_eq!(
        (
            split_rs_max_part(true, true, (1, 2), 0, rs_fp4),
            split_rs_max_part(true, true, (1, 2), 1, rs_fp4),
            split_rs_max_part(true, true, (1, 2), 4, rs_fp4)
        ),
        (Some(10_485_760), Some(20_971_520), Some(10_485_760))
    );
    // Split all_gather config across uniform, uneven, multi-chunk, and ring.
    let mk_ag = |rows, ws: &'static [usize]| GatherOp {
        from: 0x1000,
        to: 0x2000_0000,
        part: rows * ws[0],
        total: rows * ws.iter().sum::<usize>(),
        widths: ws,
        rows,
        wire: DType::Bf16,
        bf16: true,
    };
    let ag_cfg = |en, m, op| split_ag_cfg(en, m, (0, 2), SINGLE_LANE_BYTES, op);
    let (ag_1c, ag_mc) = (mk_ag(4, &[64, 128]), mk_ag(2048, &[12_800, 12_800]));
    let c1 = ag_cfg(true, true, ag_1c).unwrap();
    assert_eq!(
        (c1.rows, c1.step_rows, c1.cols, c1.lane_flags),
        (4, 4, 192, LANES_SINGLE_BIT)
    );
    assert_eq!(
        ag_cfg(true, false, ag_1c).unwrap().lane_flags,
        LANES_RING_BIT
    );
    let ce = ag_cfg(true, false, mk_ag(4, &[64, 64])).unwrap();
    assert_eq!(ce.lane_flags, LANES_SINGLE_BIT);
    assert!(ag_cfg(false, true, ag_1c).is_none());
    // 100 MiB multi-chunk BF16 all_gather balances 2048 rows.
    let cm = ag_cfg(true, true, ag_mc).unwrap();
    assert_eq!(
        (cm.rows, cm.step_rows, cm.cols, cm.lane_flags),
        (2048, 512, 25_600, 0)
    );
}
