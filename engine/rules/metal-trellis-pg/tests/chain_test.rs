//! Lowering and Metal parity tests for fused picked-group MoE chains.

mod common;

use common::{
    K3, KNOB, ds_spec, f32_spec, g17d_plat, metal, pg_entries, pg_steps, shape_at, slot_offset,
    smem_at, tune_pg,
};
use tessera_codegen::trellis::INPUT_SIDE;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear::trellis_form::meta_len;
use tessera_lower::{Arg, Compute, Plan, Shape};
use tessera_metal_trellis as _;
use tessera_metal_trellis_pg as _;
use tessera_rule_cases::testing::trellis::{
    MoeFix, MoeSpec, low, moe_dev, moe_graph, moe_pins, set_knobs,
};
use tessera_rule_cases::testing::{assert_cos, run_on};
use tessera_testkit::Noise;

fn ihf_slots(p: &Plan) -> (u32, u32) {
    let s0 = pg_steps(p)[0];
    let a = &s0.kernel.launches(s0)[0].args;
    let u = |arg: &Arg| match arg {
        Arg::Value(b) => u32::from_ne_bytes(b.as_slice().try_into().unwrap()),
        _ => panic!("expected u32 count arg"),
    };
    (u(&a[6]), u(&a[10]))
}

#[test]
fn pg_chain_lowering() {
    let dev = moe_dev(&g17d_plat(), Compute::Exact, K3, false);
    let spec = ds_spec();
    let g = moe_graph(spec, None);
    #[rustfmt::skip]
    let (ilpt, lpt, pg2, r2, red) = ("tm_pick_group_ilpt", "tm_pick_group_lpt", "tm_pick_turn_pg2", "tm_pick_redturn2", "tm_pick_reduce");
    #[rustfmt::skip]
    let (sk, tx, rot, gusk) = ("tm_pg32sksg_s16_k3_t", "tm_pg32txsg_s16_k3_t", "tm_pg32txrot_s16_k3_t", "tm_pg32gusk_s16_k3_t");
    #[rustfmt::skip]
    let (w40_sk, w40_tx, w40_gusk) = ("tm_pg32sksg_w40_k3_t", "tm_pg32txsg_w40_k3_t", "tm_pg32gusk_w40_k3_t");
    let guact_w = "tm_pg32guact_w40_k3_t";
    let tk = |ks: &[&str]| tune_pg(&dev, ks);
    let nblk = (spec.ffn / 128) as u32;
    // Default g17d: w40 (<240), s16 (>=240), grp_split_gu=1, adaptive dn_splits.
    #[rustfmt::skip]
    let m_ks: &[(u64, usize, usize)] = &[
        (3, 4, 3), (5, 4, 3), (6, 4, 3), (12, 2, 2), (16, 2, 2), (20, 2, 2),
        (24, 1, 2), (32, 1, 1), (39, 1, 1), (40, 1, 1), (56, 1, 1), (72, 1, 1),
    ];
    for &(m, want_ks, want_dn) in m_ks {
        let p = low(&g, m, &dev);
        let low_r = (m as usize) * spec.top_k < 240;
        let (want_gu, want_sm) = if low_r {
            (w40_gusk, 20_480)
        } else {
            (gusk, 16_384)
        };
        #[rustfmt::skip]
        let want_dn_e = match (low_r, want_dn > 1) { (true, true) => w40_sk, (true, false) => w40_tx, (false, true) => sk, (false, false) => tx };
        let mut want = vec![ilpt, pg2, want_gu, r2, want_dn_e];
        if want_dn > 1 {
            want.push(red);
        }
        assert_eq!(pg_entries(&p), want, "m={m}");
        let ps = pg_steps(&p);
        for (i, th) in [(1, 128), (2, 256), (3, 128), (4, 256)] {
            assert!(matches!(shape_at(&p, i), Shape::Indirect { threads, .. } if threads == th));
        }
        assert_eq!(ps[2].kernel.sizes()[3], want_ks, "m={m} ks_gu");
        if want_dn > 1 {
            assert_eq!(ps[4].kernel.sizes()[3], want_dn, "m={m} ks_dn");
        }
        assert_eq!((smem_at(&p, 2), smem_at(&p, 4)), (want_sm, want_sm));
        assert_eq!(ihf_slots(&p), (2 * nblk * want_ks as u32, nblk), "m={m}");
    }
    // Explicit knob overrides, pg_gu_fuse=0..=3, and indirect-off schedules.
    let d_gu0 = tk(&["grp_split_gu=0"]);
    for (m, want_ks) in [(12u64, 4usize), (24, 2), (40, 2), (56, 2), (72, 1)] {
        assert_eq!(pg_steps(&low(&g, m, &d_gu0))[2].kernel.sizes()[3], want_ks);
    }
    let f3 = tk(&["pg_gu_fuse=3", "dn_splits=1"]);
    let p24 = low(&g, 24, &f3);
    assert_eq!(pg_entries(&p24), [ilpt, pg2, guact_w, w40_tx]);
    assert_eq!((ihf_slots(&p24), smem_at(&p24, 2)), ((nblk, 0), 20_480));
    for m in [40u64, 56] {
        let p = low(&g, m, &f3);
        assert_eq!(pg_entries(&p), [ilpt, pg2, gusk, r2, tx]);
        assert_eq!((ihf_slots(&p), smem_at(&p, 2)), ((2 * nblk, nblk), 16_384));
    }
    #[rustfmt::skip]
    let ov_cases: &[(u64, &[&str], &[&str])] = &[
        (20, &["pg_ws32=1", "dn_splits=1"], &[ilpt, pg2, gusk, r2, tx]),
        (40, &["pg_ws32_max_rows=320"], &[ilpt, pg2, w40_gusk, r2, w40_tx]),
        (56, &["pg_ws32=4"], &[ilpt, pg2, w40_gusk, r2, w40_tx]),
        (20, &["pg_gu_fuse=3", "dn_splits=1"], &[ilpt, pg2, w40_gusk, r2, w40_tx]),
        (40, &["pg_gu_fuse=3", "pg_ws32_max_rows=320"], &[ilpt, pg2, guact_w, w40_tx]),
        (24, &["pg_gu_fuse=3", "dn_splits=1", "indirect_dispatch=0"], &[lpt, pg2, guact_w, w40_tx]),
        (40, &["pg_gu_fuse=3", "indirect_dispatch=0"], &[lpt, pg2, gusk, r2, tx]),
        (20, &["pg_ws32=0", "pg_lpt=0", "dn_splits=1"], &["tm_pick_group_ihf", pg2, "tm_pg32gusk_k3_t", r2, "tm_pg32txsg_k3_t"]),
        (72, &["pg_gu_fuse=2"], &[ilpt, pg2, gusk, r2, tx]),
        (20, &["pg_gu_fuse=0", "dn_splits=1"], &[ilpt, pg2, w40_sk, w40_sk, r2, w40_tx]),
        (40, &["pg_gu_fuse=0", "dn_splits=1"], &[ilpt, pg2, sk, sk, r2, tx]),
        (72, &["pg_gu_fuse=0", "dn_splits=1"], &[ilpt, pg2, tx, rot, tx]),
        (20, &["indirect_dispatch=0", "dn_splits=1"], &[lpt, pg2, w40_gusk, r2, w40_tx]),
    ];
    for &(m, ks, want) in ov_cases {
        assert_eq!(pg_entries(&low(&g, m, &tk(ks))), want, "m={m} {ks:?}");
    }
    let p_ws40 = low(&g, 20, &tk(&["pg_ws32=0", "pg_lpt=0", "dn_splits=1"]));
    assert_eq!((smem_at(&p_ws40, 2), smem_at(&p_ws40, 4)), (20_480, 20_480));
    let fuse1 = tk(&["pg_gu_fuse=1"]);
    let p72_f1 = low(&g, 72, &fuse1);
    assert_eq!(
        (pg_entries(&p72_f1), ihf_slots(&p72_f1)),
        (vec![ilpt, pg2, tx, rot, tx], (nblk, 0))
    );
    let p72_f2d = low(&g, 72, &tk(&["pg_gu_fuse=2", "indirect_dispatch=0"]));
    assert_eq!(pg_entries(&p72_f2d), [lpt, pg2, gusk, r2, tx]);
    assert!(
        matches!(shape_at(&p72_f2d, 2), Shape::Grid { across, threads: 256, .. } if across == (2 * nblk) as usize)
    );
    assert!(
        matches!(shape_at(&p72_f2d, 3), Shape::Grid { across, threads: 128, .. } if across == nblk as usize)
    );
    // Mix-wrapped, plain, softcap, pg_chain=0, and split-K down schedules.
    #[rustfmt::skip]
    let g_mix = moe_graph(MoeSpec { mix_axis: Some(1), ..spec }, None);
    assert_eq!(
        pg_entries(&low(&g_mix, 20, &dev)),
        [ilpt, pg2, w40_gusk, r2, w40_sk, red]
    );
    let e_off = pg_entries(&low(&g, 20, &tk(&["pg_chain=0"])));
    assert_eq!(e_off.iter().filter(|&&e| e == ilpt).count(), 2);
    assert_eq!(e_off.iter().filter(|&&e| e == "tm_pick_turn_pg").count(), 3);
    for (clamp, softcap) in [(None, None), (None, Some(3.5))] {
        #[rustfmt::skip]
        let gs = moe_graph(MoeSpec { clamp, softcap, ..spec }, None);
        assert_eq!(
            pg_entries(&low(&gs, 20, &dev)),
            [ilpt, pg2, w40_gusk, r2, w40_sk, red]
        );
        assert_eq!(pg_entries(&low(&gs, 72, &dev)), [ilpt, pg2, gusk, r2, tx]);
        assert_eq!(pg_entries(&low(&gs, 72, &fuse1)), [ilpt, pg2, tx, rot, tx]);
    }
    #[rustfmt::skip]
    let g_dsk = moe_graph(MoeSpec { hidden: 1408, ffn: 1408, out_dim: 512, ..spec }, None);
    let mut d_dsk = dev.clone();
    set_knobs(&mut d_dsk, KNOB, ["grp_splits=2", "grp_split_min_k=256"]);
    assert_eq!(
        pg_entries(&low(&g_dsk, 8, &d_dsk)),
        [ilpt, pg2, w40_gusk, r2, w40_sk, red]
    );
    // Chained split-nr emits gusk/down NAX + scalar pairs.
    let sn_dev = tk(&["pg_split_nr=1", "dn_splits=1"]);
    for (m, sfx, sm) in [(5u64, "w40", 20_480usize), (40, "s16", 16_384)] {
        let (p, rows) = (low(&g, m, &sn_dev), (m as usize) * spec.top_k);
        #[rustfmt::skip]
        let want = ["tm_pick_group_isn", pg2, &format!("tm_pg32gusk_{sfx}_nax_k3_t"), "tm_pg32gusk_swiz_k3_t", r2, &format!("tm_pg32txsg_{sfx}_nax_k3_t"), "tm_pg32txsg_swiz_k3_t"];
        assert_eq!(pg_entries(&p), want);
        let ps = pg_steps(&p);
        assert_eq!(ps[0].write.len, meta_len(rows, spec.experts, 32) + 18);
        assert_eq!((smem_at(&p, 2), smem_at(&p, 3)), (sm, 0));
        assert!(ps[3].kernel.overwrites() && ps[3].reads[0] == ps[2].write);
        for (idx, slot) in [(3usize, 4usize), (6, 5)] {
            let off = ps[0].write.start() + slot_offset(rows, spec.experts, 32, slot);
            #[rustfmt::skip]
            assert_eq!(shape_at(&p, idx), Shape::Indirect { buffer: ps[0].write.buffer, offset: off, threads: 256 });
        }
    }
    // Verify ws32, swiz4, BM=16/64, and lpt4/lpts lowering.
    type Case<'a> = ([usize; 3], [u8; 3], [usize; 2], u32, [&'a str; 2]);
    #[rustfmt::skip]
    let cases: &[Case<'_>] = &[
        ([32, 10_240, 10_240], [2, 0, 1], [256, 256], 2, ["_s10", "_s10"]),
        ([32, 10_240, 10_240], [3, 0, 1], [128, 256], 4, ["_bn64", "_s10"]),
        ([32, 20_480, 20_480], [4, 0, 1], [256, 256], 2, ["_w40", "_w40"]),
        ([32, 16_384, 16_384], [5, 0, 1], [256, 256], 2, ["_s16p", "_s16p"]),
        ([32, 20_480, 20_480], [6, 0, 2], [256, 256], 2, ["_w40p", "_w40p"]),
        ([32, 16_384, 16_384], [5, 1, 3], [256, 256], 2, ["_s16p4", "_s16p4"]),
        ([32, 10_240, 10_240], [7, 0, 1], [128, 128], 4, ["_bn64p", "_sg4w40"]),
        ([32, 12_288, 12_288], [8, 0, 1], [256, 256], 2, ["_kc16", "_kc16"]),
        ([16, 10_240, 10_240], [7, 0, 1], [128, 128], 4, ["_bn64p", "_sg4w40"]),
        ([64, 16_384, 16_384], [5, 0, 2], [256, 256], 2, ["_s16p", "_s16p"]),
        ([64, 10_240, 16_384], [7, 0, 2], [128, 256], 4, ["_bn64p", "_s16p"]),
    ];
    let grps = [
        "tm_pick_group_ihf",
        ilpt,
        "tm_pick_group_ilpt4",
        "tm_pick_group_ilpts",
    ];
    for &([bm, gsm, dsm], [ws32, sw4, lpt_v], [g_th, d_th], mul, [gs, ds]) in cases {
        let (ge, de, ske) = (
            format!("tm_pg{bm}gusk{gs}_k3_t"),
            format!("tm_pg{bm}txsg{ds}_k3_t"),
            format!("tm_pg{bm}sksg{gs}_k3_t"),
        );
        #[rustfmt::skip]
        let ks = [format!("pg_tx_bm={bm}"), format!("pg_ws32={ws32}"), format!("pg_swiz4={sw4}"), format!("pg_lpt={lpt_v}"), "dn_splits=1".into()];
        let kr: Vec<&str> = ks.iter().map(String::as_str).collect();
        let p = low(&g, 20, &tk(&kr));
        assert_eq!(pg_entries(&p), [grps[lpt_v as usize], pg2, &ge, r2, &de]);
        assert_eq!((smem_at(&p, 2), smem_at(&p, 4)), (gsm, dsm));
        assert!(matches!(shape_at(&p, 2), Shape::Indirect { threads, .. } if threads == g_th));
        assert!(matches!(shape_at(&p, 4), Shape::Indirect { threads, .. } if threads == d_th));
        assert_eq!(ihf_slots(&p), (mul * nblk * 2, nblk));
        let mut ko = vec!["pg_chain=0"];
        ko.extend_from_slice(&kr);
        let es_off = pg_entries(&low(&g, 20, &tk(&ko)));
        assert!(es_off.contains(&ske.as_str()) && es_off.contains(&de.as_str()));
    }
    let p_dn2 = low(&g, 20, &tk(&["pg_ws32=3", "dn_splits=2"]));
    assert_eq!(
        pg_entries(&p_dn2),
        [
            ilpt,
            pg2,
            "tm_pg32gusk_bn64_k3_t",
            r2,
            "tm_pg32sksg_bn64_k3_t",
            red
        ]
    );
    assert!(matches!(
        shape_at(&p_dn2, 4),
        Shape::Indirect { threads: 128, .. }
    ));
}

#[test]
fn pg_chain_matches_cpu() {
    let Some((settings, dev0)) = metal() else {
        return;
    };
    // Skewed routing hits nr=1..37 plus off-rank expert ids.
    let counts = [1usize, 2, 3, 4, 5, 8, 12, 16, 17, 32, 37];
    let experts = counts.len();
    #[rustfmt::skip]
    let id_vals: Vec<u32> = counts.iter().enumerate().flat_map(|(e, &c)| std::iter::repeat_n(e as u32, c)).chain([experts as u32, experts as u32 + 3, experts as u32]).collect();
    let (top_k, m_rows, mut rng) = (2usize, id_vals.len() / 2, Noise(0x7a1c_0001));
    let base = dev0
        .with_compute(Compute::Exact)
        .pinned(moe_pins(K3, false));
    let mk_dev = |[bm, fuse, ks, dn_ks, max_n, ind, ws32, lpt, sw4, snr]: [usize; 10]| {
        let mut dev = base.clone();
        #[rustfmt::skip]
        let kv = [
            "pf_min_rows=2048".into(), format!("pg_tx_bm={bm}"), "pg_tx_s10=5".into(),
            format!("pg_gu_fuse={fuse}"), format!("pg_ws32={ws32}"), format!("pg_lpt={lpt}"),
            format!("pg_swiz4={sw4}"), format!("pg_split_nr={snr}"), "group_heavy_first=1".into(),
            "grp_split_min_k=256".into(), format!("grp_split_max_n={max_n}"),
            format!("grp_splits={ks}"), format!("dn_splits={dn_ks}"), format!("indirect_dispatch={ind}"),
        ];
        set_knobs(&mut dev, KNOB, kv.iter().map(String::as_str));
        dev
    };

    for (clamp, softcap, dims) in [
        (Some(10.0), None, [512usize, 256, 512]),
        (None, None, [512, 256, 512]),
        (None, Some(3.5), [512, 256, 512]),
        (Some(10.0), None, [512, 512, 256]),
    ] {
        let spec = f32_spec(experts, top_k, dims, clamp, softcap);
        let g = moe_graph(spec, None);
        let fix = MoeFix::make(spec, K3, INPUT_SIDE, false, [0.5; 3], &mut rng);
        let ins = [
            rng.tensor(vec![m_rows, dims[0]]),
            Tensor::u32(vec![m_rows, top_k], id_vals.clone()),
        ];
        let want = run(&g, &fix.ref_w, 0, &ins).unwrap().remove(0);
        let want_f = want.floats().unwrap();
        #[rustfmt::skip]
        let cfgs: &[[usize; 10]] = &[
            [32, 0, 1, 1, 512, 1, 1, 1, 0, 0], [32, 0, 2, 1, 256, 1, 1, 1, 0, 0], [32, 1, 1, 1, 512, 1, 1, 1, 0, 0],
            [32, 1, 2, 1, 256, 1, 1, 1, 0, 0], [32, 1, 4, 1, 256, 1, 1, 1, 0, 0], [32, 1, 2, 1, 512, 1, 1, 1, 0, 0],
            [32, 1, 2, 1, 256, 0, 1, 1, 0, 0], [32, 2, 1, 1, 512, 1, 1, 1, 0, 0], [32, 2, 1, 1, 512, 0, 1, 1, 0, 0],
            [32, 2, 2, 1, 256, 1, 1, 0, 0, 0], [32, 2, 2, 1, 256, 1, 0, 0, 0, 0], [32, 0, 1, 1, 512, 1, 0, 0, 0, 0],
            [32, 2, 2, 1, 256, 1, 2, 1, 0, 0], [32, 0, 2, 1, 256, 1, 2, 1, 0, 0], [32, 0, 1, 1, 512, 1, 2, 1, 0, 0],
            [32, 2, 2, 1, 256, 1, 3, 1, 0, 0], [32, 2, 2, 2, 256, 1, 3, 1, 0, 0], [32, 2, 2, 1, 256, 0, 3, 1, 0, 0],
            [32, 2, 2, 1, 256, 1, 4, 1, 0, 0], [32, 2, 2, 2, 256, 1, 4, 1, 0, 0], [32, 2, 2, 3, 256, 1, 4, 1, 0, 0],
            [32, 2, 2, 1, 256, 1, 5, 1, 0, 0], [32, 2, 2, 1, 256, 1, 6, 2, 0, 0], [32, 2, 2, 1, 256, 1, 5, 2, 1, 0],
            [32, 0, 1, 1, 512, 1, 6, 3, 1, 0], [32, 2, 2, 1, 256, 1, 7, 1, 0, 0], [32, 0, 1, 1, 512, 1, 7, 1, 0, 0],
            [32, 2, 2, 2, 256, 1, 7, 2, 0, 0], [32, 2, 2, 1, 256, 1, 8, 1, 0, 0], [32, 0, 1, 1, 512, 1, 8, 1, 0, 0],
            [16, 2, 2, 1, 256, 1, 1, 1, 0, 0], [16, 0, 2, 1, 256, 1, 1, 1, 0, 0], [16, 2, 2, 1, 256, 1, 2, 1, 0, 0],
            [16, 2, 2, 2, 256, 1, 3, 1, 0, 0], [16, 2, 2, 1, 256, 1, 7, 1, 0, 0], [16, 2, 2, 1, 256, 1, 8, 1, 0, 0],
            [64, 2, 2, 1, 256, 1, 5, 2, 0, 0], [64, 0, 1, 1, 512, 1, 6, 2, 0, 0], [64, 2, 2, 1, 256, 1, 7, 2, 0, 0],
            [32, 2, 2, 1, 256, 1, 1, 2, 0, 1], [32, 2, 2, 1, 256, 1, 4, 2, 0, 1], [32, 2, 2, 1, 256, 1, 5, 2, 0, 1],
            [32, 2, 2, 2, 256, 1, 5, 3, 0, 1], [32, 2, 2, 1, 256, 0, 5, 2, 0, 1], [32, 2, 2, 1, 256, 1, 7, 2, 0, 1],
            [32, 0, 1, 1, 512, 1, 5, 2, 0, 1], [32, 0, 2, 1, 256, 1, 5, 2, 0, 1], [16, 2, 2, 1, 256, 1, 5, 2, 0, 1],
            [64, 2, 2, 1, 256, 1, 5, 2, 0, 1], [32, 3, 1, 1, 512, 1, 1, 1, 0, 0], [32, 3, 1, 1, 512, 1, 4, 1, 0, 0],
            [32, 3, 1, 1, 512, 0, 4, 1, 0, 0],
        ];
        for &cfg in cfgs {
            let [bm, fuse, ks, _, max_n, _, ws32, _, sw4, snr] = cfg;
            let plan = low(&g, m_rows as u64, &mk_dev(cfg));
            let es = pg_entries(&plan);
            assert!(es.contains(&"tm_pick_turn_pg2"), "{es:?}");
            let has_sk = ks > 1 && dims[1] <= max_n;
            let use_guact = fuse == 3 && !has_sk && bm == 32 && sw4 == 0 && snr == 0 && ws32 == 4;
            let use_gusk = !use_guact && (fuse >= 2 || (fuse == 1 && has_sk));
            let sw = sw4 != 0 && bm == 32 && matches!(ws32, 5 | 6);
            #[rustfmt::skip]
            let (sfx, rot_sfx) = match (bm, ws32, sw) {
                (64, 5, _) => ("_s16p", "_s16p"), (64, 6, _) => ("_w40p", "_w40p"),
                (64, 7, _) => ("_bn64p", "_s16p"), (_, 0, _) => ("", ""),
                (_, 1, _) => ("_s16", "_s16"), (_, 2, _) => ("_s10", "_s10"),
                (_, 3, _) => ("_bn64", "_s10"), (_, 4, _) => ("_w40", "_w40"),
                (_, 5, true) => ("_s16p4", "_s16p4"), (_, 5, false) => ("_s16p", "_s16p"),
                (_, 6, true) => ("_w40p4", "_w40p4"), (_, 6, false) => ("_w40p", "_w40p"),
                (_, 7, _) => ("_bn64p", "_sg4w40"), (_, 8, _) => ("_kc16", "_kc16"),
                _ => unreachable!(),
            };
            let nax = if snr != 0 && !sw { "_nax" } else { "" };
            #[rustfmt::skip]
            let want_e = if use_guact { format!("tm_pg32guact{sfx}_k3_t") } else if use_gusk { format!("tm_pg{bm}gusk{sfx}{nax}_k3_t") } else if has_sk { format!("tm_pg{bm}sksg{sfx}{nax}_k3_t") } else { format!("tm_pg{bm}txrot{rot_sfx}{nax}_k3_t") };
            assert!(es.contains(&want_e.as_str()), "{es:?} want {want_e}");
            assert_eq!(es.contains(&"tm_pick_redturn2"), use_gusk || has_sk);
            let got = run_on(plan, &settings, &fix.loads, &ins);
            let (got_f, tag) = (got.floats().unwrap(), format!("pg_chain {cfg:?}"));
            assert_cos(got_f, want_f, 0.9999, &tag);
            let max_abs = got_f
                .iter()
                .zip(want_f)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(snr == 0 || max_abs < 1e-3, "{tag}: max_abs {max_abs}");
            #[rustfmt::skip]
            let (err, norm) = got_f.iter().zip(want_f).fold((0.0f32, 0.0f32), |(e, n), (a, b)| (e + (a - b) * (a - b), n + b * b));
            assert!(err <= 1e-4 * norm, "{tag}: rel {}", (err / norm).sqrt());
        }
    }
    // Zipf routing across M=3..56 (max 112) on all variants.
    let spec_z = f32_spec(16, 6, [512, 256, 512], Some(10.0), None);
    let (gz, fix_z) = (
        moe_graph(spec_z, None),
        MoeFix::make(spec_z, K3, INPUT_SIDE, false, [0.5; 3], &mut rng),
    );
    #[rustfmt::skip]
    let z_cfgs = [
        (32, 1, 1, 1, 1, 0), (32, 1, 2, 1, 1, 0), (32, 2, 2, 1, 1, 0), (32, 3, 2, 2, 1, 0),
        (32, 5, 2, 1, 2, 0), (32, 6, 2, 1, 3, 1), (32, 7, 2, 1, 1, 0), (32, 8, 2, 1, 1, 0),
        (16, 1, 4, 1, 1, 0), (64, 5, 2, 1, 2, 0), (64, 7, 2, 1, 2, 0),
    ];
    for m in [3usize, 6, 12, 16, 24, 32, 56] {
        let total = m * spec_z.top_k;
        #[rustfmt::skip]
        let z_ids: Vec<u32> = (0..total).map(|i| match i {
            _ if i + 1 == total => 16, _ if i % 3 == 0 => 0, _ if i % 5 == 0 => 1,
            _ if i % 7 == 0 => 2, _ => (3 + (i % 13)) as u32,
        }).collect();
        let ins = [rng.tensor(vec![m, 512]), Tensor::u32(vec![m, 6], z_ids)];
        let want = run(&gz, &fix_z.ref_w, 0, &ins).unwrap().remove(0);
        for (bm, ws32, ks, dn_ks, lpt, sw4) in z_cfgs {
            let dev = mk_dev([bm, 2, ks, dn_ks, 512, 1, ws32, lpt, sw4, 0]);
            let got = run_on(low(&gz, m as u64, &dev), &settings, &fix_z.loads, &ins);
            assert_cos(
                got.floats().unwrap(),
                want.floats().unwrap(),
                0.9999,
                &format!("zipf {m} {bm} {ws32}"),
            );
        }
    }
    // Heavy Zipf (max=54) exercises adaptive sub-16 split.
    let spec_h = f32_spec(80, 6, [256, 256, 256], Some(10.0), None);
    let (gh, fix_h) = (
        moe_graph(spec_h, None),
        MoeFix::make(spec_h, K3, INPUT_SIDE, false, [0.5; 3], &mut rng),
    );
    let mut h_ids = vec![0u32; 54];
    h_ids.extend([1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 80]);
    let ins_h = [rng.tensor(vec![12, 256]), Tensor::u32(vec![12, 6], h_ids)];
    let want_h = run(&gh, &fix_h.ref_w, 0, &ins_h).unwrap().remove(0);
    for (bm, ws32, lpt, sw4, snr) in [
        (32, 5, 3, 1, 0),
        (32, 5, 3, 0, 1),
        (32, 7, 3, 0, 0),
        (32, 8, 3, 0, 0),
        (64, 6, 2, 0, 0),
    ] {
        let dev = mk_dev([bm, 2, 2, 1, 256, 1, ws32, lpt, sw4, snr]);
        let got = run_on(low(&gh, 12, &dev), &settings, &fix_h.loads, &ins_h);
        assert_cos(
            got.floats().unwrap(),
            want_h.floats().unwrap(),
            0.9999,
            &format!("heavy {bm} {ws32}"),
        );
    }
}
