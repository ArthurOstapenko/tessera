//! Which launch takes picked trellis matmuls on each backend.

// The other matmul rules come from here.
use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_codegen::trellis::{INPUT_SIDE, alloc_mixed, packed};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Act;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Plan, Shape, Source, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{
    DType, Dim, DimExpr, Embed, EntryKind, Graph, Linears, Model, Port, Role, TensorType, Vector,
    Weights,
};

const RULE: &str = "picked_trellis_metal";
const MIXED: &str = "tm_pickmix_pmcgx_t";
const GENERAL: &str = "tm_picked_gen";
/// The tensor-op prefill launches.
const TENSOR: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmcgx_t"];
const INP: usize = 256;
const OUT: usize = 256;
const COUNT: usize = 4;

#[derive(Weights)]
struct Set {
    #[shape(Experts, Hidden, Ffn)]
    codes: Linears,
    #[shape(Experts, Hidden)]
    su: Embed,
    #[shape(Experts, Ffn)]
    sv: Embed,
    #[shape(Ffn)]
    signs: Vector,
}

/// Picked experts graph. `post`: 0, 1 signs, 2 gate.
fn picked_graph_experts(count: usize, rotated: bool, post: u32, repeat: usize) -> Graph {
    picked_graph_sized([INP, OUT], count, rotated, post, repeat)
}

/// Picked experts graph with `[inputs, outputs]` per expert.
fn picked_graph_sized(
    io: [usize; 2],
    count: usize,
    rotated: bool,
    post: u32,
    repeat: usize,
) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, io[0] as u64),
        Dim::fixed(Ffn, io[1] as u64),
        Dim::fixed(Experts, count as u64),
    ];
    if repeat > 1 {
        dims.push(Dim::fixed(TopK, repeat as u64));
    }
    let m = Model::new(dims);
    let set: Set = tessera_trace::declare(&m);
    let role = Role::Logits;
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = if repeat > 1 {
        TensorType::new([Rows, TopK], DType::U32)
    } else {
        TensorType::new([Rows], DType::U32)
    };
    let gate_ty = if repeat > 1 {
        TensorType::new([Rows, TopK, Ffn], DType::F32)
    } else {
        TensorType::new([Rows, Ffn], DType::F32)
    };
    let (x, ids, extra) = if post == 2 {
        let [x, ids, g] = m.entry(
            EntryKind::Forward,
            [
                Port { role, ty: x_ty },
                Port { role, ty: id_ty },
                Port { role, ty: gate_ty },
            ],
        );
        (x, ids, Some(g))
    } else {
        let [x, ids] = m.entry(
            EntryKind::Forward,
            [Port { role, ty: x_ty }, Port { role, ty: id_ty }],
        );
        (x, ids, None)
    };
    let x_in = if repeat > 1 {
        x.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()])
            .expand(1, TopK)
    } else {
        x
    };
    let codes = m.pick(&set.codes, &ids);
    let mut out = match rotated {
        true => {
            let turned = x_in.mul(&m.embed(&ids, &set.su)).hadamard(128);
            let product = turned.matmul_rows(&codes).hadamard(128);
            product.mul(&m.embed(&ids, &set.sv))
        }
        false => x_in.matmul_rows(&codes),
    };
    match post {
        1 => out = out.mul_vector(&set.signs),
        2 => out = out.act(Act::Silu).mul(extra.as_ref().unwrap()),
        5 => {
            let r = out.act(Act::Relu);
            out = r.mul(&r);
        }
        _ => {}
    }
    m.finish([(Role::Logits, &out)])
}

/// Default-count picked graph. `post`: 0, 1 signs, 2 gate.
fn picked_graph(rotated: bool, post: u32, repeat: usize) -> Graph {
    picked_graph_experts(COUNT, rotated, post, repeat)
}

/// Rows on picked experts. `post` scales rotated rows by signs.
fn picked(rotated: bool, post: bool) -> Graph {
    picked_graph(rotated, u32::from(post), 1)
}

fn platform(backend: &'static str, arch: &str) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

fn plan_rows(g: &Graph, form: &str, rows: u64, on: Platform) -> Plan {
    let pins = Pins::default().pin("codes", named(form).unwrap());
    let device = Device::guess(&host()).on(on).pinned(pins);
    lower(g, 0, &[(Rows, rows)], &device).unwrap()
}

fn plan(g: &Graph, form: &str, on: Platform) -> Plan {
    plan_rows(g, form, 8, on)
}

/// The entry of each launch the Metal rule took.
fn entries(plan: &Plan) -> Vec<&'static str> {
    let taken = plan.steps.iter().filter(|s| s.rule == RULE);
    let entry = |s: &tessera_lower::Step| match s.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => panic!("a fixed kernel"),
    };
    taken.map(entry).collect()
}

fn apple() -> Platform {
    platform("metal", "apple9")
}

/// An M5 Max, whose matrix units run tensor ops.
fn tensor_platform() -> Platform {
    Platform::new(Asked {
        backend: "metal",
        arch: "applegpu_g17s".into(),
        name: "Apple M5 Max".into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits {
            tensor_ops: true,
            ..tessera_gpukit::Limits::assumed()
        },
        units: 40,
        bandwidth: 614e9,
        integrated: true,
        memory: 0,
    })
}

#[test]
fn mixed_takes_fast_entry() {
    for post in [false, true] {
        let plan = plan(&picked(true, post), "trellis_mix_pmcgx", apple());
        assert_eq!(entries(&plan), [MIXED], "post {post}");
        // The signs ride in the same launch.
        assert_eq!(plan.steps.len(), 1, "post {post}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(args[13].u32(), Some(0));
        assert_eq!(args[16].u32(), Some(u32::from(post)));
    }
}

#[test]
fn uniform_takes_general_entry() {
    for rotated in [false, true] {
        let plan = plan(&picked(rotated, false), "trellis_k3_pmcgx", apple());
        let want = if rotated { MIXED } else { GENERAL };
        assert_eq!(entries(&plan), [want], "rotated {rotated}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(args[13].u32(), Some(3));
        assert_eq!(args[15].u32(), Some(u32::from(rotated)));
    }
    let plain = plan(&picked(false, false), "trellis_mix_pmcgx", apple());
    assert_eq!(entries(&plain), [GENERAL]);
}

#[test]
fn prefill_takes_mma() {
    let pf16 = plan_rows(&picked(true, true), "trellis_mix_pmcgx", 64, apple());
    assert_eq!(
        entries(&pf16),
        ["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf16_pmcgx_t"]
    );
    let pf16_needs = pf16.steps[2].kernel.needs();
    assert_eq!(
        (pf16_needs.group_threads, pf16_needs.group_bytes),
        (256, 9536)
    );
    let pf32 = plan_rows(&picked(true, false), "trellis_mix_pmcgx", 80, apple());
    assert_eq!(
        entries(&pf32),
        ["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf32_pmcgx_t"]
    );
    let pf32_needs = pf32.steps[2].kernel.needs();
    assert_eq!(
        (pf32_needs.group_threads, pf32_needs.group_bytes),
        (256, 13952)
    );
    let wide = plan_rows(&picked(true, false), "trellis_mix_pmcgx", 256, apple());
    assert_eq!(
        entries(&wide),
        ["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf64_pmcgx_t"]
    );
    let needs = wide.steps[2].kernel.needs();
    assert_eq!((needs.group_threads, needs.group_bytes), (256, 22784));
    let plain = plan_rows(&picked(false, false), "trellis_k3_pmcgx", 80, apple());
    assert_eq!(entries(&plain), ["tm_pick_group", "tm_pick_pf32_gen"]);
}

#[test]
fn prefill_takes_tensor_ops() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let pins = Pins::default().pin("codes", form);
    let device = Device::guess(&host()).on(tensor_platform()).pinned(pins);
    let classic = device.clone().without(form.suffixed("picked_metal_pf_t"));
    let plan = lower(&picked(true, false), 0, &[(Rows, 256)], &classic).unwrap();
    assert_eq!(entries(&plan), TENSOR);
    let tx = plan.steps.iter().filter(|s| s.rule == RULE).nth(2).unwrap();
    let needs = tx.kernel.needs();
    assert!(needs.tensor_ops);
    // Unbarred, wide experts switch between 16 and 32 rows each.
    let pf16 = ["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf16_pmcgx_t"];
    for (count, want) in [(8, &TENSOR[..]), (16, &pf16[..])] {
        let wide = picked_graph_sized([2048, 2048], count, true, 0, 1);
        let plan = lower(&wide, 0, &[(Rows, 256)], &device).unwrap();
        assert_eq!(entries(&plan), want, "count={count}");
    }
}

#[test]
fn grouped_decode_select() {
    let mix = picked_graph_experts(128, true, 0, 8);
    assert_eq!(
        entries(&plan_rows(&mix, "trellis_mix_pmcgx", 1, apple())),
        [MIXED]
    );
    for m in [2u64, 4, 8, 16] {
        let p = plan_rows(&mix, "trellis_mix_pmcgx", m, apple());
        assert_eq!(
            entries(&p),
            ["tm_pick_group", "tm_pickgrp_pmcgx_t"],
            "m={m}"
        );
        let grouped = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let launch = grouped.kernel.launches(grouped).remove(0);
        assert_eq!(
            launch.shape,
            Shape::Grid {
                across: (m * 8) as usize,
                down: OUT / 128,
                threads: 256,
            },
            "tight max_pick_tiles for m={m}"
        );
    }
    assert_eq!(
        entries(&plan_rows(&mix, "trellis_mix_pmcgx", 32, apple())),
        ["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf16_pmcgx_t"]
    );
    assert_eq!(
        entries(&plan_rows(&mix, "trellis_k3_pmcgx", 8, apple())),
        ["tm_pick_group", "tm_pickgrp_pmcgx_t"]
    );
    let plain = picked_graph_experts(128, false, 0, 8);
    assert_eq!(
        entries(&plan_rows(&plain, "trellis_k3_pmcgx", 8, apple())),
        ["tm_pick_group", "tm_pickgrp_gen"]
    );
    assert_eq!(
        entries(&plan_rows(&plain, "trellis_mix_pmcgx", 4, apple())),
        ["tm_pick_group", "tm_pickgrp_gen"]
    );
}

#[test]
fn other_backends_skip() {
    for (backend, arch) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        for form in ["trellis_mix_pmcgx", "trellis_k3_pmcgx"] {
            let plan = plan(&picked(true, true), form, platform(backend, arch));
            assert!(entries(&plan).is_empty(), "{backend} {form}");
        }
    }
}

fn fill_f32(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

/// Packs `count` expert matrices, mixed or uniform.
fn pack_experts_book(
    count: usize,
    side: u32,
    mixed: bool,
    pmul1x: bool,
    draws: &mut Noise,
) -> (&'static str, Vec<u8>) {
    if mixed {
        let widths: Vec<u32> = (0..count).map(|i| [2u32, 3, 4][i % 3]).collect();
        let (mut bytes, at) = alloc_mixed(INP, OUT, side, &widths);
        for (k, pos) in widths.into_iter().zip(at) {
            let len = INP * OUT * k as usize / 8;
            for b in &mut bytes[pos..pos + len] {
                *b = (draws.draw() * 256.0) as u8;
            }
        }
        let name = if pmul1x {
            "trellis_mix_pmul1x"
        } else {
            "trellis_mix_pmcgx"
        };
        return (name, bytes);
    }
    let len = count * OUT * INP * 3 / 8;
    let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
    let name = if pmul1x {
        "trellis_k3_pmul1x"
    } else {
        "trellis_k3_pmcgx"
    };
    (name, packed(INP, OUT, side, &codes))
}

/// Each way's launches, by book.
const ONE_MIX: &[&str] = &[MIXED];
const ONE_GEN: &[&str] = &[GENERAL];
const ONE_P1X: &[&str] = &["tm_pickmix_pmul1x_t"];
const GRP: &[&str] = &["tm_pick_group", "tm_pickgrp_pmcgx_t"];
const GRP_GEN: &[&str] = &["tm_pick_group", "tm_pickgrp_gen"];
const PF16: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf16_pmcgx_t"];
const PF32: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf32_pmcgx_t"];
const PF64: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf64_pmcgx_t"];
const PF32_GEN: &[&str] = &["tm_pick_group", "tm_pick_pf32_gen"];
const GRP_P1X: &[&str] = &["tm_pick_group", "tm_pickgrp_pmul1x_t"];
const PF16_P1X: &[&str] = &[
    "tm_pick_group",
    "tm_pick_turn_x",
    "tm_pickmix_pf16_pmul1x_t",
];
const PF32_P1X: &[&str] = &[
    "tm_pick_group",
    "tm_pick_turn_x",
    "tm_pickmix_pf32_pmul1x_t",
];

#[test]
fn metal_picked_matches_cpu() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    const GRP_COUNT: usize = 24;
    // Hits nr = 1, 2, 3, 4, 5, 7, and 10.
    const GRP_IDS: [u32; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5,
        5, 6,
    ];
    let mut draws = Noise(53);
    let su_all = fill_f32(vec![GRP_COUNT, INP], &mut draws);
    let sv_all = fill_f32(vec![GRP_COUNT, OUT], &mut draws);
    let su_few = Tensor::f32(
        vec![COUNT, INP],
        su_all.floats().unwrap()[..COUNT * INP].to_vec(),
    );
    let sv_few = Tensor::f32(
        vec![COUNT, OUT],
        sv_all.floats().unwrap()[..COUNT * OUT].to_vec(),
    );
    let signs = fill_f32(vec![OUT], &mut draws);
    for side in [1u32, INPUT_SIDE] {
        for (count, mixed, rotated, post, repeat, rows, skew, want_entries) in [
            (COUNT, true, true, 0, 1, 5usize, 0u8, ONE_MIX),
            (COUNT, true, true, 1, 1, 5, 0, ONE_MIX),
            (COUNT, true, true, 2, 2, 5, 0, ONE_MIX),
            (COUNT, true, false, 0, 1, 5, 0, ONE_GEN),
            (COUNT, false, true, 1, 2, 5, 0, ONE_MIX),
            (COUNT, false, false, 0, 1, 5, 0, ONE_GEN),
            (GRP_COUNT, true, true, 0, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 2, 4, 8, 2, GRP),
            (GRP_COUNT, true, false, 0, 1, 32, 2, GRP_GEN),
            (GRP_COUNT, false, true, 1, 4, 8, 2, GRP),
            (GRP_COUNT, false, false, 0, 1, 32, 2, GRP_GEN),
            (COUNT, true, true, 0, 1, 64, 0, PF16),
            // Skewed counts force short tail tiles.
            (COUNT, true, true, 0, 1, 64, 1, PF16),
            (COUNT, true, true, 1, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 0, PF32),
            // Skewed counts hit all four pf32 TM sizes.
            (COUNT, true, true, 2, 2, 40, 1, PF32),
            // Uniform K3 codes take the same fast entry.
            (COUNT, false, true, 0, 2, 128, 0, PF64),
            // One expert spans multiple pf64/tensor-op tiles.
            (COUNT, true, true, 1, 2, 128, 1, PF64),
            (COUNT, true, true, 1, 2, 128, 0, PF64),
            (COUNT, false, false, 0, 1, 80, 0, PF32_GEN),
            (COUNT, true, true, 2, 2, 5, 0, ONE_P1X),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP_P1X),
            (COUNT, true, true, 0, 1, 64, 0, PF16_P1X),
            (COUNT, true, true, 2, 2, 40, 1, PF32_P1X),
        ] {
            let pmul1x = want_entries.iter().any(|e| e.contains("pmul1x"));
            let (form_name, bytes) = pack_experts_book(count, side, mixed, pmul1x, &mut draws);
            let form = named(form_name).unwrap();
            let g = picked_graph_experts(count, rotated, post, repeat);
            let x = fill_f32(vec![rows, INP], &mut draws);
            let id_vals: Vec<u32> = if skew == 2 {
                GRP_IDS.to_vec()
            } else {
                (0..rows * repeat)
                    .map(|i| {
                        if skew == 1 {
                            match i {
                                0..35 => 0,
                                35..48 => 1,
                                48..61 => 2,
                                _ => 3,
                            }
                        } else {
                            ((i * 3 + 1) % count) as u32
                        }
                    })
                    .collect()
            };
            let id_shape = if repeat > 1 {
                vec![rows, repeat]
            } else {
                vec![rows]
            };
            let ids = Tensor::u32(id_shape, id_vals);
            let extra = fill_f32(
                if repeat > 1 {
                    vec![rows, repeat, OUT]
                } else {
                    vec![rows, OUT]
                },
                &mut draws,
            );
            let mut ins = vec![x.clone(), ids.clone()];
            if post == 2 {
                ins.push(extra.clone());
            }
            let (su, sv) = if count == GRP_COUNT {
                (&su_all, &sv_all)
            } else {
                (&su_few, &sv_few)
            };
            let unpacked = Tensor::f32(vec![count, OUT, INP], form.unpack_all(&bytes));
            let weights = [unpacked, su.clone(), sv.clone(), signs.clone()];
            let want = run(&g, &weights, 0, &ins).unwrap();
            let pins = Pins::default().pin("codes", form);
            let device = Device::guess(&settings).pinned(pins);
            // A second leg checks tensor-op prefill where available.
            let mut legs = vec![(
                device.clone().without(form.suffixed("picked_metal_tx_t")),
                want_entries.to_vec(),
            )];
            let fast_pf = want_entries.iter().any(|e| e.starts_with("tm_pickmix_pf"));
            if device.platform.limits.tensor_ops && fast_pf {
                let classic = device.without(form.suffixed("picked_metal_pf_t"));
                let tx = if pmul1x {
                    vec!["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmul1x_t"]
                } else {
                    TENSOR.to_vec()
                };
                legs.push((classic, tx));
            }
            for (device, want_entries) in legs {
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let case = format!(
                    "side={side} mixed={mixed} rot={rotated} post={post} rep={repeat} rows={rows}"
                );
                if device.platform.backend == "metal" {
                    assert_eq!(entries(&plan), want_entries, "{case}");
                }
                let mut runner = open(plan, &settings).unwrap();
                runner
                    .load_weight(0, &Weight::Packed(form, bytes.clone()))
                    .unwrap();
                runner.load_weight(1, &Weight::Floats(su.clone())).unwrap();
                runner.load_weight(2, &Weight::Floats(sv.clone())).unwrap();
                runner
                    .load_weight(3, &Weight::Floats(signs.clone()))
                    .unwrap();
                let views: Vec<_> = ins.iter().map(Tensor::view).collect();
                let got = runner.run(&views).unwrap().remove(0);
                let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
                let cos = cosine_f32(got, want);
                assert!(cos > 0.99999, "{case}: cos {cos}");
                // A scaled output keeps its cosine.
                let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
                let norm: f32 = want.iter().map(|b| b * b).sum();
                assert!(err <= 1e-4 * norm, "{case}: error {}", (err / norm).sqrt());
            }
        }
    }
}

/// One rotated picked case on `form`, checked against the CPU.
struct Case<'a> {
    form: &'a str,
    io: [usize; 2],
    count: usize,
    rows: usize,
    repeat: usize,
    post: u32,
    want: &'a [&'a str],
    tensor: bool,
}

fn check_case(settings: &tessera_lower::Settings, c: Case<'_>, draws: &mut Noise) {
    let form = named(c.form).unwrap();
    let ([k, n], count, rows, repeat, post) = (c.io, c.count, c.rows, c.repeat, c.post);
    let k2 = tessera_mem::trellis::parse_form_half(c.form).unwrap().0 as usize;
    let g = picked_graph_sized(c.io, count, true, post, repeat);
    let len = count * n * k * k2 / 16;
    let codes: Vec<u8> = (0..len).map(|_| (draws.draw() * 256.0) as u8).collect();
    let bytes = packed(k, n, INPUT_SIDE, &codes);
    let su = fill_f32(vec![count, k], draws);
    let sv = fill_f32(vec![count, n], draws);
    let signs = fill_f32(vec![n], draws);
    let x = fill_f32(vec![rows, k], draws);
    let total = rows * repeat;
    let id_vals: Vec<u32> = (0..total).map(|i| ((i * 3 + 1) % count) as u32).collect();
    let id_shape = if repeat > 1 {
        vec![rows, repeat]
    } else {
        vec![rows]
    };
    let ids = Tensor::u32(id_shape, id_vals);
    let extra = fill_f32(
        if repeat > 1 {
            vec![rows, repeat, n]
        } else {
            vec![rows, n]
        },
        draws,
    );
    let mut ins = vec![x.clone(), ids.clone()];
    if post == 2 {
        ins.push(extra.clone());
    }
    let unpacked = Tensor::f32(vec![count, n, k], form.unpack_all(&bytes));
    let weights = [unpacked, su.clone(), sv.clone(), signs.clone()];
    let want = run(&g, &weights, 0, &ins).unwrap();
    let pins = Pins::default().pin("codes", form);
    let mut device = Device::guess(settings).pinned(pins);
    if c.tensor {
        device = device.without(form.suffixed("picked_metal_pf_t"));
    } else {
        device = device.without(form.suffixed("picked_metal_tx_t"));
    }
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
    let want_entries = c.want;
    assert_eq!(entries(&plan), want_entries);
    let mut runner = open(plan, settings).unwrap();
    runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
    runner.load_weight(1, &Weight::Floats(su)).unwrap();
    runner.load_weight(2, &Weight::Floats(sv)).unwrap();
    runner.load_weight(3, &Weight::Floats(signs)).unwrap();
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    let cos = cosine_f32(got, want);
    assert!(cos > 0.99999, "want={want_entries:?} cos={cos}");
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    assert!(
        err <= 1e-4 * norm,
        "want={want_entries:?} rel={}",
        (err / norm).sqrt()
    );
}

/// The first Metal run settings, if any.
fn metal_settings() -> Option<tessera_lower::Settings> {
    runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
}

/// Every picked way for `form`: decode, split-K, grouped and prefill.
fn check_ways(form: &str, book: &str, seed: u64) {
    let Some(settings) = metal_settings() else {
        return;
    };
    let tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    let mut draws = Noise(seed);
    let entry = |kind: &str| format!("tm_{kind}_{book}_t");
    let (direct, split) = (entry("pickmix"), entry("pick_sk"));
    let (grp, tx) = (entry("pickgrp"), entry("picktx"));
    let (pf16, pf32, pf64) = (
        entry("pickmix_pf16"),
        entry("pickmix_pf32"),
        entry("pickmix_pf64"),
    );
    let mut case = |io, count, rows, repeat, post, want: &[&str], tensor| {
        let c = Case {
            form,
            io,
            count,
            rows,
            repeat,
            post,
            want,
            tensor,
        };
        check_case(&settings, c, &mut draws);
    };
    // Direct decode (small K, no split-K), plain and ReLU^2.
    for post in [0, 5] {
        case([256, 256], 4, 2, 1, post, &[&direct], false);
    }
    // Split-K decode across all post modes, including prime-K uneven split.
    for post in [0, 1, 2, 5] {
        case(
            [1408, 512],
            8,
            1,
            8,
            post,
            &[&split, "tm_pick_reduce"],
            false,
        );
    }
    // Grouped decode, plain and ReLU^2.
    for post in [0, 5] {
        case([256, 256], 8, 4, 4, post, &["tm_pick_group", &grp], false);
    }
    // Half-MMA prefill, 16, 32 and 64 rows a tile.
    case(
        [256, 256],
        4,
        64,
        1,
        2,
        &["tm_pick_group", "tm_pick_turn_x", &pf16],
        false,
    );
    case(
        [256, 256],
        4,
        80,
        1,
        5,
        &["tm_pick_group", "tm_pick_turn_x", &pf32],
        false,
    );
    case(
        [256, 256],
        4,
        200,
        1,
        5,
        &["tm_pick_group", "tm_pick_turn_x", &pf64],
        false,
    );
    // Metal 4 tensor-op prefill.
    if tensor_ops {
        let want = ["tm_pick_group", "tm_pick_turn_x", &tx];
        case([256, 256], 4, 64, 1, 5, &want, true);
    }
}

#[test]
fn mul1_split_matches_cpu() {
    check_ways("trellis_k3_mul1", "mul1", 0x51a7_3001);
    check_ways("trellis_k4_mul1", "mul1", 0x51a7_4001);
}

#[test]
fn pmul1x_f16_matches_cpu() {
    check_ways("trellis_k4_pmul1x_f16", "pmul1xf16", 0x9f16_0004);
    check_ways("trellis_k2_pmul1x_f16", "pmul1xf16", 0x9f16_0002);
}
