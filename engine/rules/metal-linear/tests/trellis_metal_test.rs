//! Dense Metal trellis decode, prefill, and Hadamard fusion parity.

mod common;

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use common::*;
use tessera_codegen::trellis::{INPUT_SIDE, packed};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{Load, named};
use tessera_lower::{Device, Pins, Plan, Settings, Weight, lower};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::picked_trellis;
use tessera_trace::{
    Act, DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Vector, Weights,
};

const RULE: &str = "trellis_metal";
const PICKED_RULE: &str = "picked_trellis_metal";
const INP: usize = 256;
const OUT: usize = 128;

#[derive(Weights)]
struct DenseWeights {
    #[shape(Hidden, Ffn)]
    w: Linear,
    #[shape(Hidden)]
    su: Vector,
    #[shape(Ffn)]
    sv: Vector,
}

/// 0/4 plain, 1..3/5..7 rotated modes with epilogue checks.
fn dense_graph_shape(mode: u8, inp: usize, out: usize) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Hidden, inp as u64),
        Dim::fixed(Ffn, out as u64),
    ]);
    let w: DenseWeights = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [logits(ty)]);
    if mode == 0 || mode == 4 {
        let mm = x.matmul(&w.w);
        let y = if mode == 4 { mm.add_vector(&w.sv) } else { mm };
        return m.finish([(Role::Logits, &y)]);
    }
    let turned = x.mul_vector(&w.su).hadamard(128).matmul(&w.w).hadamard(128);
    let y = match mode {
        1 => turned.mul_vector(&w.sv),
        3 => turned.add_vector(&w.sv),
        5 => turned.mul_vector(&w.sv).add_vector(&w.sv).act(Act::Gelu),
        6 => turned.mul_vector(&w.sv).act(Act::GeluTanh),
        7 => turned.mul_vector(&w.sv).add(&x),
        _ => turned,
    };
    m.finish([(Role::Logits, &y)])
}

fn dense_graph(mode: u8) -> Graph {
    dense_graph_shape(mode, INP, OUT)
}

/// The entries the dense rule took.
fn dense_entries(plan: &Plan) -> Vec<&'static str> {
    rule_entries(plan, RULE)
}

/// Random `bits`-wide codes for an `OUT` by `inp` matrix, packed.
fn pack_codes(inp: usize, bits: usize, draws: &mut Noise) -> Vec<u8> {
    let len = OUT * inp * bits / 8;
    let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
    packed(inp, OUT, INPUT_SIDE, &codes)
}

/// Packed codes in a form, then `su` and `sv`.
type Coded<'a> = (&'static dyn Load, &'a [u8], &'a Tensor, &'a Tensor);

/// The outputs of `plan` and of the CPU on `x`.
fn outputs(settings: &Settings, plan: Plan, g: &Graph, c: Coded, x: Tensor) -> (Tensor, Tensor) {
    let (form, raw, su, sv) = c;
    let w_f32 = Tensor::f32(vec![OUT, x.shape[1]], form.unpack_all(raw));
    let x = [x];
    let mut want = run(g, &[w_f32, su.clone(), sv.clone()], 0, &x).unwrap();
    let weights = [
        Weight::Packed(form, raw.to_vec()),
        Weight::Floats(su.clone()),
        Weight::Floats(sv.clone()),
    ];
    (run_on(plan, settings, &weights, &x), want.remove(0))
}

#[test]
fn metal_trellis_matches_cpu() {
    let Some(settings) = gpu() else {
        return;
    };
    let mut draws = Noise(71);
    let su = noise(vec![INP], &mut draws);
    let sv = noise(vec![OUT], &mut draws);

    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("trellis_k2_pmcgx", 2, 1, &[1, 2, 3, 5, 8, 12, 24, 64, 80]),
        ("trellis_k3_pmcgx", 3, 1, &[1, 2, 4, 7, 8, 24, 40, 80]),
        ("trellis_k4_pmcgx", 4, 2, &[1, 3, 8, 12, 40, 64, 80]),
        ("trellis_k2_pmul1x", 2, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x", 3, 1, &[1, 4, 40, 80]),
        ("trellis_k4_pmul1x", 4, 0, &[1, 12, 40, 64]),
        ("trellis_k3", 3, 0, &[1, 6, 12, 40, 64]),
        ("trellis_k4", 4, 1, &[1, 8, 64, 80]),
        ("trellis_k2_mul1", 2, 1, &[1, 4, 24, 64]),
        ("trellis_k3_mul1", 3, 1, &[1, 4, 8, 24, 40, 80]),
        ("trellis_k2_pmul1x_f16", 2, 1, &[1, 3, 24, 64]),
        ("trellis_k3_pmul1x_f16", 3, 2, &[2, 12, 80]),
        ("trellis_k4_pmul1x_f16", 4, 0, &[1, 8, 40, 64]),
        ("trellis_k4_pmcgx", 4, 3, &[1, 4, 12, 40]),
        ("trellis_k4_pmcgx", 4, 5, &[1, 4, 12, 40]),
        ("trellis_k3_mul1", 3, 6, &[1, 4, 40]),
        ("trellis_k4_pmul1x", 4, 4, &[1, 4, 40]),
    ];

    for &(form_name, bits, mode, row_counts) in cases {
        let g = dense_graph(mode);
        let form = named(form_name).unwrap();
        let raw = pack_codes(INP, bits, &mut draws);
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::default().pin("w", form));

        for &rows in row_counts {
            let x = noise(vec![rows, INP], &mut draws);
            let want_tx = rows >= 64 && mode <= 2 && dev.platform.limits.tensor_ops;
            let run_dev = if want_tx {
                dev.clone()
                    .without(form.suffixed("trellis_turned"))
                    .without(form.suffixed("trellis_metal"))
            } else {
                dev.clone()
            };
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &run_dev).unwrap();
            if dev.platform.backend == "metal" {
                let got = dense_entries(&plan);
                assert!(!got.is_empty(), "{form_name} mode={mode} m={rows}");
                if mode != 2 {
                    assert!(
                        plan.steps.iter().all(|s| s.rule != "map"),
                        "{form_name} mode={mode} m={rows} unfused map"
                    );
                }
                if rows <= 8 {
                    assert_eq!(got[0], "tm_turn_in_swiz");
                } else if rows > 16 {
                    assert_eq!(got[0], "tm_turn_in_pf");
                }
                assert!(!want_tx || got[1].starts_with("tm_densetx_"), "{got:?}");
            }
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            let lbl = format!("{form_name} mode={mode} m={rows}");
            assert_cos(got, want, 0.999, &lbl);
            // Cosine misses a wrong overall scale.
            let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
            let ratio = norm(got) / norm(want);
            assert!((ratio - 1.0).abs() < 1e-2, "{lbl}: norm ratio {ratio}");
        }
    }
}

fn metal_dev(arch: &str, rule: &str, specs: &[&str]) -> Device {
    let mut dev = Device::guess(&host())
        .on(platform("metal", arch, &format!("Apple {arch}")))
        .favoring(rule)
        .pinned(Pins::default().pin("w", named("trellis_k3_pmcgx").unwrap()));
    for spec in specs {
        dev.knobs.parse(spec).unwrap();
    }
    dev
}

/// Dense entries for `g` on apple9 with `specs`.
fn dense_at(g: &Graph, rows: u64, specs: &[&str]) -> Vec<&'static str> {
    let dev = metal_dev("apple9", RULE, specs);
    dense_entries(&lower(g, 0, &[(Rows, rows)], &dev).unwrap())
}

fn dense_splits(plan: &Plan) -> usize {
    plan.steps
        .iter()
        .find(|s| s.rule == RULE && s.kernel.name() == "trellis_reduce")
        .map_or(1, |s| s.kernel.sizes()[2])
}

#[test]
fn dense_takes_tensor_ops() {
    let g = dense_graph_shape(1, 2048, 2048);
    for (tx, form, want) in [
        (true, "trellis_k4", "tm_densetx_mcg"),
        (true, "trellis_k3_pmcgx", "tm_densetx_pmcgx"),
        (true, "trellis_k2_mul1", "tm_densetx_mul1"),
        (true, "trellis_k4_pmul1x", "tm_densetx_pmul1x"),
        (true, "trellis_k3_pmul1x_f16", "tm_densetx_pmul1xf16"),
        (false, "trellis_k4", "tm_k4_pf64"),
    ] {
        let mut d = Device::guess(&host()).on(if tx { m5_max() } else { m4_pro(false) });
        d = d
            .favoring(RULE)
            .pinned(Pins::default().pin("w", named(form).unwrap()));
        let p = lower(&g, 0, &[(Rows, 128)], &d).unwrap();
        assert_eq!(dense_entries(&p), ["tm_turn_in_pf", want], "{form}");
        assert_eq!(p.steps.iter().any(|s| s.kernel.needs().tensor_ops), tx);
    }
}

#[test]
fn knobs_override_dense_schedule() {
    // split_cap=16 lifts auto split-K cap from 8 to 16.
    let g_sk = dense_graph_shape(1, 2048, 128);
    let splits = |specs: &[&str]| {
        let dev = metal_dev("apple9", RULE, specs);
        dense_splits(&lower(&g_sk, 0, &[(Rows, 1)], &dev).unwrap())
    };
    let goal = "trellis_metal:split_goal=128";
    assert_eq!(splits(&[goal]), 8);
    assert_eq!(splits(&[goal, "trellis_metal:split_cap=16"]), 16);

    // mid_rows=24 keeps pf16 at m=24 across rotated and unscaled modes.
    for mode in [1u8, 2] {
        let g = dense_graph(mode);
        let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
        assert_eq!(dense_at(&g, 24, &[]), pf32);
        let mid = dense_at(&g, 24, &["trellis_metal:mid_rows=24"]);
        assert_eq!(mid, ["tm_pmcgx_k3_pf16"]);

        // pf32_max_rows=64 keeps pf32 at m=48 instead of pf64.
        assert_eq!(dense_at(&g, 48, &[]), ["tm_turn_in_pf", "tm_pmcgx_k3_pf64"]);
        assert_eq!(dense_at(&g, 48, &["trellis_metal:pf32_max_rows=64"]), pf32);
    }

    // Residual add at m=1 must not fuse as bias.
    let g_res = dense_graph_shape(7, OUT, OUT);
    let dev = metal_dev("apple9", RULE, &[]);
    let plan = lower(&g_res, 0, &[(Rows, 1)], &dev).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "map"));
}

#[test]
fn knobs_override_picked_schedule() {
    let g = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let pick = |rows: u64, specs: &[&str]| {
        let dev = metal_dev("apple9", PICKED_RULE, specs);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        rule_entries(&plan, PICKED_RULE)
    };

    // rows=4 (8 routed rows) stays ungrouped by default.
    assert_eq!(pick(4, &[]), ["tm_pickmix_pmcgx_t"]);

    // group_min_rows=4 enables grouped decode at 8 routed rows.
    assert_eq!(
        pick(4, &["picked_trellis_metal:group_min_rows=4"]),
        ["tm_pick_group", "tm_pickgrp_pmcgx_t"]
    );

    // pf_min_rows=8 and pf_density=1 enable pf16 at 8 routed rows.
    let turned = |k| ["tm_pick_group", "tm_pick_turn_x", k];
    assert_eq!(
        pick(
            4,
            &[
                "picked_trellis_metal:group_min_rows=4",
                "picked_trellis_metal:pf_min_rows=8",
                "picked_trellis_metal:pf_density=1",
            ]
        ),
        turned("tm_pickmix_pf16_pmcgx_t")
    );

    // pf_bm32_per_expert=32 switches 200 routed rows from pf32 to pf16.
    assert_eq!(pick(100, &[]), turned("tm_pickmix_pf32_pmcgx_t"));
    assert_eq!(
        pick(100, &["picked_trellis_metal:pf_bm32_per_expert=32"]),
        turned("tm_pickmix_pf16_pmcgx_t")
    );
    // pf_bm64_per_expert=20 switches 200 routed rows to pf64.
    assert_eq!(
        pick(100, &["picked_trellis_metal:pf_bm64_per_expert=20"]),
        turned("tm_pickmix_pf64_pmcgx_t")
    );
}

#[test]
fn knobs_scoped_rows_chip() {
    let g_dense = dense_graph(1);
    let k_dense = [
        "trellis_metal:mid_rows=24,rows=24,chip=apple9",
        "trellis_metal:pf32_max_rows=64,rows=48,chip=apple9",
    ];
    let dense_on = |arch: &str, rows: u64| {
        let dev = metal_dev(arch, RULE, &k_dense);
        dense_entries(&lower(&g_dense, 0, &[(Rows, rows)], &dev).unwrap())
    };
    let pf32 = ["tm_turn_in_pf", "tm_pmcgx_k3_pf32"];
    assert_eq!(dense_on("apple9", 24), ["tm_pmcgx_k3_pf16"]);
    assert_eq!(dense_on("apple8", 24), pf32);
    assert_eq!(dense_on("apple9", 20), pf32);
    assert_eq!(dense_on("apple9", 48), pf32);
    assert_eq!(
        dense_on("apple8", 48),
        ["tm_turn_in_pf", "tm_pmcgx_k3_pf64"]
    );

    let g_pick = picked_trellis([8, 2, INP as u64, OUT as u64], true, false, 0);
    let pick_at = |arch: &str, rows: u64, spec: &str| {
        let p = lower(
            &g_pick,
            0,
            &[(Rows, rows)],
            &metal_dev(arch, PICKED_RULE, &[spec]),
        )
        .unwrap();
        rule_entries(&p, PICKED_RULE)
    };
    let k_pick = "picked_trellis_metal:group_min_rows=4,rows=4,chip=apple9";
    assert_eq!(
        pick_at("apple9", 4, k_pick),
        ["tm_pick_group", "tm_pickgrp_pmcgx_t"]
    );
    assert_eq!(pick_at("apple8", 4, k_pick), ["tm_pickmix_pmcgx_t"]);
    assert_eq!(pick_at("apple9", 5, k_pick), ["tm_pickmix_pmcgx_t"]);

    // Expert-row count (8) must not match plan Rows (4).
    let k_local = "picked_trellis_metal:group_min_rows=4,rows=8,chip=apple9";
    assert_eq!(pick_at("apple9", 4, k_local), ["tm_pickmix_pmcgx_t"]);

    // Both dense paths scope by plan Rows (48 vs 24).
    for (label, mode) in [("rotated", 1), ("unscaled", 3)] {
        let g = tessera_testkit::freeze_local_rows(dense_graph(mode), 24);
        for (spec, want) in [
            (
                "trellis_metal:mid_rows=24,rows=48,chip=apple9",
                &["tm_pmcgx_k3_pf16"][..],
            ),
            ("trellis_metal:mid_rows=24,rows=24,chip=apple9", &pf32[..]),
        ] {
            let plan = lower(&g, 0, &[(Rows, 48)], &metal_dev("apple9", RULE, &[spec])).unwrap();
            assert!(
                plan.steps.iter().all(|s| s.rule != "hadamard"),
                "{label} {spec}"
            );
            assert_eq!(dense_entries(&plan), want, "{label} {spec}");
        }
    }
}

#[test]
fn knobs_tuned_parity() {
    let Some(settings) = gpu() else {
        return;
    };
    if Device::guess(&settings).platform.backend != "metal" {
        return;
    }
    let mut draws = Noise(193);

    // Dense tuned cases: mid_rows, pf32_max_rows, split_cap, uneven mul1, epilogue split-K.
    let (sw, pf, red) = ("tm_turn_in_swiz", "tm_turn_in_pf", "tm_reduce");
    let mut check =
        |form_name: &str, mode: u8, rows: usize, inp: usize, specs: &[&str], expect: &[&str]| {
            let form = named(form_name).unwrap();
            let g = dense_graph_shape(mode, inp, OUT);
            let raw = pack_codes(inp, 3, &mut draws);
            let (su, sv, x) = (
                noise(vec![inp], &mut draws),
                noise(vec![OUT], &mut draws),
                noise(vec![rows, inp], &mut draws),
            );
            let mut dev = Device::guess(&settings)
                .favoring(RULE)
                .pinned(Pins::default().pin("w", form));
            for spec in specs {
                dev.knobs.parse(&format!("{RULE}:{spec}")).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(dense_entries(&plan), expect);
            assert!(plan.steps.iter().all(|s| s.rule != "map"));
            let (got, want) = outputs(&settings, plan, &g, (form, &raw, &su, &sv), x);
            let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
            assert!(want.iter().all(|v| v.is_finite()));
            assert_cos(got, want, 0.999, &format!("tuned {specs:?} m={rows}"));
        };
    let (p3, m3) = ("trellis_k3_pmcgx", "trellis_k3_mul1");
    let k64 = ["pf32_max_rows=64"];
    let sk = ["split_goal=128", "split_cap=16"];
    check(p3, 1, 24, INP, &["mid_rows=24"], &["tm_pmcgx_k3_pf16"]);
    check(p3, 1, 40, INP, &k64, &[pf, "tm_pmcgx_k3_pf32"]);
    check(p3, 1, 1, 2048, &sk, &[sw, "tm_pmcgx_k3_d1", red]);
    check(m3, 1, 1, 640, &["splits=3"], &[sw, "tm_mul1_k3_d1", red]);
    check(p3, 5, 1, 512, &["splits=2"], &[sw, "tm_pmcgx_k3_d1", red]);
}
