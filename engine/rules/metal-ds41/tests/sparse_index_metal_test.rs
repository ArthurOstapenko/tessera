//! Parity and timing tests for the Metal sparse index select.

use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::has_step;
use tessera_rule_cases::testing::metal::{apple, metal};
use tessera_rule_cases::testing::sparse_index::{
    Case, Kind, build, check, check_qkv, check_tx_suite, graph, time,
};
use tessera_run_device::testing::host;

#[test]
fn select_lowering() {
    let dev = Device::default().on(apple("apple9", "Apple M4 Pro", 20, 273e9));
    let dev = dev.favoring("sparse_index_metal");
    for case in [
        Case::dense(512),
        Case::ragged(512, 3),
        Case::cand(70, &[3, 1, 7]),
    ] {
        let (g, _, sizes) = build(&case);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let rows = if case.ragged { "_rows" } else { "" };
        let score = format!("ds_idx_score{rows}");
        assert!(has_step(&plan, &score), "case {case:?}");
        assert!(has_step(&plan, "ds_sel_metal"), "case {case:?}");
        let cpu = lower(&g, 0, &sizes, &Device::guess(&host())).unwrap();
        assert!(has_step(&cpu, &score), "case {case:?}");
        assert!(
            has_step(&cpu, &format!("ds_idx_sel{rows}")),
            "case {case:?}"
        );
    }
}

#[test]
fn score_tx_lowering() {
    use tessera_lower::kept::{Dense, Layout, PAGED16, Ring};
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    m5.limits.msl_bfloat = true;
    m5.limits.tensor_ops = true;
    let mut m5_no_tx = m5.clone();
    m5_no_tx.limits.tensor_ops = false;
    let pins_bf = Pins::default().kept(BF16_FORM);
    let mut pins_act = Pins::default().kept(BF16_FORM);
    pins_act.activations = BF16_FORM;
    let dev_tx = Device::default().on(m5.clone()).pinned(pins_bf.clone());
    let dev_off = Device::default()
        .on(m5_no_tx)
        .pinned(pins_bf.clone())
        .favoring("sparse_index_metal");
    for rows in [1usize, 2048] {
        let cases = [
            Case::ragged(131_072, rows).dims(32, 128).bs(8),
            Case::ragged(131_072, rows).dims(32, 128).ratio(2).bs(1),
            Case::cand(16_384, &[3, 1, 7])
                .rows(rows)
                .dims(32, 128)
                .bs(8),
        ];
        for case in cases {
            let (g, sizes) = graph(&case);
            let plan = lower(&g, 0, &sizes, &dev_tx).unwrap();
            assert!(has_step(&plan, "ds_score_metal"), "tx case {case:?}");
            assert!(has_step(&plan, "ds_sel_metal"), "tx case {case:?}");
            let fb = lower(&g, 0, &sizes, &dev_off).unwrap();
            assert!(has_step(&fb, "ds_idx_score_rows"), "fb case {case:?}");
            assert!(has_step(&fb, "ds_sel_metal"), "fb case {case:?}");
        }
    }
    for layout in [&Dense as &dyn Layout, &Ring, &PAGED16] {
        for (pins, act) in [
            (Pins::default(), false),
            (pins_bf.clone(), false),
            (pins_act.clone(), true),
        ] {
            let mut dev = Device::default()
                .on(m5.clone())
                .pinned(pins)
                .favoring("ds_score_metal");
            dev.kept = layout;
            let case = Case::ragged(256, 1).dims(32, 128).bf16(act);
            let (g, sizes) = graph(&case);
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(
                has_step(&plan, "ds_score_metal"),
                "layout={} act={act}",
                layout.name()
            );
            assert!(has_step(&plan, "ds_sel_metal"));
        }
    }
    let dense = Case::dense(128).dims(32, 128);
    let (g, sizes) = graph(&dense);
    let plan = lower(&g, 0, &sizes, &dev_tx).unwrap();
    assert!(has_step(&plan, "ds_score_metal"), "dense tx");
    assert!(has_step(&plan, "ds_sel_metal"), "dense tx");
    let small = Case::ragged(512, 3);
    let (g, sizes) = graph(&small);
    let plan = lower(&g, 0, &sizes, &dev_tx.favoring("sparse_index_metal")).unwrap();
    assert!(has_step(&plan, "ds_idx_score_rows"), "small fallback");
    assert!(has_step(&plan, "ds_sel_metal"), "small fallback");
}

#[test]
fn score_tx_bq_lowering() {
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    m5.limits.msl_bfloat = true;
    m5.limits.tensor_ops = true;
    let mut pins_act = Pins::default().kept(BF16_FORM);
    pins_act.activations = BF16_FORM;

    let entry_of = |plan: &tessera_lower::Plan| -> String {
        plan.steps
            .iter()
            .find(|s| s.kernel.name() == "ds_score_metal")
            .map(|s| s.kernel.source().entry().to_string())
            .expect("missing ds_score_metal step")
    };

    for (bq, want_entry) in [
        (1, "ds_score_metal"),
        (4, "ds_score_metal_bq4"),
        (8, "ds_score_metal_bq8"),
    ] {
        let mut dev = Device::default()
            .on(m5.clone())
            .pinned(pins_act.clone())
            .favoring("ds_score_metal");
        dev.knobs.parse(&format!("ds_score_metal:bq={bq}")).unwrap();

        let case = Case::ragged(65_536, 2048).dims(32, 128).bf16(true);
        let (g, sizes) = graph(&case);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert_eq!(entry_of(&plan), want_entry, "bq={bq} ragged 2048");

        // Candidate mode must fall back to BQ=1.
        let cand = Case::cand(16_384, &[3, 1, 7])
            .rows(2048)
            .dims(32, 128)
            .bf16(true);
        let (g, sizes) = graph(&cand);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert_eq!(entry_of(&plan), "ds_score_metal", "bq={bq} cand fallback");

        // Decode M=1 must stay on BQ=1.
        let dec = Case::ragged(65_536, 1).dims(32, 128).bf16(true);
        let (g, sizes) = graph(&dec);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert_eq!(entry_of(&plan), "ds_score_metal", "bq={bq} rows=1 fallback");

        // Short context (< 4096 cols) stays on BQ=1.
        let short = Case::ragged(2048, 2048).dims(32, 128).bf16(true);
        let (g, sizes) = graph(&short);
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert_eq!(entry_of(&plan), "ds_score_metal", "bq={bq} short fallback");
    }
}

#[test]
fn score_tx_parity() {
    let Some(settings) = metal() else { return };
    check_tx_suite(&settings);
}

#[test]
fn score_tx_bq_parity() {
    use tessera_lower::kept::{Dense, PAGED16};
    use tessera_rule_cases::testing::sparse_index::check_tx;
    let Some(settings) = metal() else { return };
    let mut pins_all = Pins::default().kept(BF16_FORM);
    pins_all.activations = BF16_FORM;
    for case in [
        Case::ragged(4096, 16).dims(32, 128).bs(8).bf16(true),
        Case::ragged(8192, 16)
            .dims(32, 128)
            .ratio(2)
            .bs(1)
            .bf16(true),
        Case::ragged(4096, 7)
            .dims(32, 128)
            .bad(true, false)
            .bf16(true),
        Case::ragged(4096, 7)
            .dims(32, 128)
            .bad(false, true)
            .bf16(true),
    ] {
        check_tx(&case, &settings, pins_all.clone(), &Dense);
        check_tx(&case, &settings, pins_all.clone(), &PAGED16);
    }
}

#[test]
fn select_parity() {
    let Some(settings) = metal() else { return };
    let cases = [
        Case::dense(1).ratio(2),
        Case::dense(1),
        Case::dense(511),
        Case::dense(512),
        Case::dense(513),
        Case::dense(1024).ratio(2),
        Case::dense(513).ctopk(8),
        Case::dense(1024).ratio(2).ctopk(8),
        Case::dense(513).kind(Kind::Ties),
        Case::dense(512).kind(Kind::Mixed),
        Case::dense(512).kind(Kind::Negative),
        Case::ragged(1, 1).ratio(2),
        Case::ragged(1, 1),
        Case::ragged(511, 1),
        Case::ragged(512, 1),
        Case::ragged(513, 1),
        Case::ragged(4096, 1),
        Case::ragged(65536, 1),
        Case::ragged(4096, 1).ratio(2),
        Case::ragged(4096, 1).ctopk(8),
        Case::ragged(1024, 4),
        Case::ragged(1024, 6),
        Case::ragged(1024, 2).kind(Kind::Ties),
        Case::ragged(1024, 1).kind(Kind::Mixed),
        Case::ragged(512, 1).kind(Kind::Negative),
        Case::ragged(512, 3).bad(true, false),
        Case::ragged(512, 3).bad(false, true),
        Case::cand(70, &[3, 1, 7]),
        Case::cand(70, &[8, 0]),
        Case::cand(4096, &[7, 1, 3]),
        Case::cand(4096, &[2, 2, 5]),
        Case::cand(4096, &[1, 100000]),
        Case::cand(4096, &[3, 1, 7]).rows(4),
    ];
    for case in &cases {
        check(case, &settings);
    }
}

#[test]
fn select_timing() {
    let Some(settings) = metal() else { return };
    let runs = 5;
    let cases: [(&str, Case); 12] = [
        ("ragged r1 256", Case::ragged(256, 1)),
        ("ragged r1 4096", Case::ragged(4096, 1)),
        ("ragged r1 65536", Case::ragged(65536, 1)),
        ("ragged r4 4096", Case::ragged(4096, 4)),
        ("ragged r6 4096", Case::ragged(4096, 6)),
        ("ragged r4 65536", Case::ragged(65536, 4)),
        ("ragged r6 65536", Case::ragged(65536, 6)),
        ("cand r1 70", Case::cand(70, &[3, 1, 7])),
        ("cand r4 70", Case::cand(70, &[3, 1, 7]).rows(4)),
        ("cand r6 70", Case::cand(70, &[3, 1, 7]).rows(6)),
        ("dense 256", Case::dense(256)),
        ("dense 4096", Case::dense(4096)),
    ];
    println!("case | ref us | ours us | speedup");
    for (name, case) in &cases {
        let r = time(case, &settings, false, runs);
        let o = time(case, &settings, true, runs);
        println!("{name} | {r:.1} | {o:.1} | {:.1}x", r / o);
    }
}

#[test]
fn score_tx_qkv_lowers() {
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    (m5.limits.msl_bfloat, m5.limits.tensor_ops) = (true, true);
    check_qkv(&Device::default().on(m5), None);
}

#[test]
fn score_tx_qkv_parity() {
    let Some(s) = metal() else { return };
    if Device::guess(&s).platform.limits.tensor_ops {
        check_qkv(&Device::guess(&s), Some(&s));
    }
}
