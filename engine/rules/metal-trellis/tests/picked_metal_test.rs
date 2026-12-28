//! Which launch takes picked trellis matmuls on each backend.

use PickPost::*;
use tessera_codegen::trellis::{INPUT_SIDE, alloc_mixed, packed};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Device, Pins, Plan, Settings, Shape, Weight, lower};
use tessera_mem::trellis::{Q7X_BOOK, parse_form_any};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{
    any_gpu, asked, assert_cos, codes, gpu_runs, m5_max, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{PICK_CAP, PickPost, TrellisPick, picked_ffn, trellis_pick};
use tessera_trace::Graph;

const RULE: &str = "picked_trellis_metal";
const MIXED: &str = "tm_pickmix_pmcgx_t";
const GENERAL: &str = "tm_picked_gen";
/// The tensor-op prefill launches.
const TENSOR: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmcgx_t"];
const TENSOR16: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx16_pmcgx_t"];
const TENSOR32: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx32_pmcgx_t"];
const INP: usize = 256;
const OUT: usize = 256;
const COUNT: usize = 4;

const CAP: f32 = PICK_CAP;
/// Picked posts, in test numbering order.
const POSTS: [PickPost; 9] = [
    Plain,
    Signs,
    Gated,
    Softcap,
    Swing,
    Relu2,
    Clamp,
    ClampGated,
    ClampedRelu2,
];

/// Picked experts graph. `post`: 0..=7.
fn picked_graph_experts(count: usize, rotated: bool, post: u32, repeat: usize) -> Graph {
    picked_graph_sized([INP, OUT], count, rotated, post, repeat)
}

/// Picked experts graph with `[inputs, outputs]` per expert.
fn picked_graph_sized(io: [usize; 2], c: usize, turned: bool, p: u32, r: usize) -> Graph {
    let [k, n, experts, top_k] = [io[0], io[1], c, r].map(|v| v as u64);
    trellis_pick(&TrellisPick {
        experts,
        top_k,
        k,
        n,
        max_rows: 256,
        turned,
        post: POSTS[p as usize],
    })
}

/// Rows on picked experts. `post` scales rotated rows by signs.
fn picked(rotated: bool, post: bool) -> Graph {
    picked_graph_experts(COUNT, rotated, u32::from(post), 1)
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
    tessera_rule_cases::testing::trellis::entries(plan, |r| r == RULE)
}

fn apple() -> Platform {
    asked("metal", "apple9")
}

#[test]
fn mixed_takes_fast_entry() {
    for post in [false, true] {
        let plan = plan(&picked(true, post), "trellis_mix_pmcgx", apple());
        assert_eq!(entries(&plan), [MIXED], "post {post}");
        assert_eq!(plan.steps.len(), 1, "post {post}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(
            (args[13].u32(), args[16].u32()),
            (Some(0), Some(u32::from(post)))
        );
    }
}

#[test]
fn uniform_takes_general_entry() {
    for rotated in [false, true] {
        let plan = plan(&picked(rotated, false), "trellis_k3_pmcgx", apple());
        let want = [GENERAL, "tm_pick_pmcgx_k3_t"][usize::from(rotated)];
        assert_eq!(entries(&plan), [want], "rotated {rotated}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(
            (args[13].u32(), args[15].u32()),
            (Some(6), Some(u32::from(rotated)))
        );
    }
    assert_eq!(
        entries(&plan(&picked(false, false), "trellis_mix_pmcgx", apple())),
        [GENERAL]
    );
    let p = plan(&picked(true, false), "trellis_mix_pmul1x_f16", apple());
    assert_eq!(entries(&p), ["tm_pickmix_pmul1xf16_t"]);
}

#[test]
fn prefill_takes_mma() {
    for (post, rows, want, bytes) in [
        (true, 64, PF16, 9536),
        (false, 80, PF32, 13952),
        (false, 256, PF64, 22784),
    ] {
        let p = plan_rows(&picked(true, post), "trellis_mix_pmcgx", rows, apple());
        assert_eq!(entries(&p), want, "rows={rows}");
        let n = p.steps[2].kernel.needs();
        assert_eq!((n.group_threads, n.group_bytes), (256, bytes));
    }
    for post in [3u32, 4, 6, 7, 8] {
        let g = picked_graph_experts(COUNT, true, post, 1);
        let p = plan_rows(&g, "trellis_mix_pmcgx", 64, apple());
        assert_eq!(entries(&p), PF16, "post={post}");
        assert!(p.steps.iter().all(|s| s.rule != "map"), "post={post}");
        let a = p.steps[2].kernel.launches(&p.steps[2]).remove(0).args;
        assert_eq!(
            (a[16].u32(), a[17].u32()),
            (Some(post), Some(CAP.to_bits()))
        );
    }
    let plain = plan_rows(&picked(false, false), "trellis_k3_pmcgx", 80, apple());
    assert_eq!(entries(&plain), PF32_GEN);
}

#[test]
fn prefill_takes_tensor_ops() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let pins = Pins::default().pin("codes", form);
    let device = Device::guess(&host()).on(m5_max()).pinned(pins);
    let classic = device.clone().without(form.suffixed("picked_metal_pf_t"));
    let plan = lower(&picked(true, false), 0, &[(Rows, 256)], &classic).unwrap();
    assert_eq!(entries(&plan), TENSOR);
    assert!(
        plan.steps
            .iter()
            .filter(|s| s.rule == RULE)
            .nth(2)
            .unwrap()
            .kernel
            .needs()
            .tensor_ops
    );
    // Tensor-op tiers pick BM=64, BM=32, BM=16 by per-expert occupancy.
    for (count, want) in [(4, &TENSOR[..]), (8, &TENSOR32[..]), (16, &TENSOR16[..])] {
        let wide = picked_graph_sized([2048, 2048], count, true, 0, 1);
        let plan = lower(&wide, 0, &[(Rows, 256)], &device).unwrap();
        assert_eq!(entries(&plan), want, "count={count}");
    }
}

#[test]
fn grouped_decode_select() {
    let mix = picked_graph_experts(128, true, 0, 8);
    for m in [2u64, 4, 8, 16] {
        let p = plan_rows(&mix, "trellis_mix_pmcgx", m, apple());
        assert_eq!(entries(&p), GRP, "m={m}");
        let grouped = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let launch = grouped.kernel.launches(grouped).remove(0);
        let want = Shape::grid((OUT / 128, (m * 8) as usize), 256);
        assert_eq!(launch.shape, want, "tight max_pick_tiles for m={m}");
    }
    // Uniform pmul1x_f16 k2 selects fixed-width direct and grouped entries.
    let wide = picked_graph_experts(512, true, 8, 10);
    let p1 = plan_rows(&wide, "trellis_k2_pmul1x_f16", 1, apple());
    assert_eq!(entries(&p1), ["tm_pick_pmul1xf16_k2_t"]);
    let p4 = plan_rows(&wide, "trellis_k2_pmul1x_f16", 4, apple());
    assert_eq!(entries(&p4), ["tm_pick_group", "tm_pickgrp_pmul1xf16_k2_t"]);
    // Shared PickGroup deduplicates across sibling gate/up projections.
    let ffn = picked_ffn(64, [16, 4, 256, 256], true, true);
    let k2 = named("trellis_k2_pmul1x_f16").unwrap();
    let ffn_dev = Device::guess(&host())
        .on(apple())
        .pinned(Pins::default().pin("gate", k2).pin("up", k2));
    let ffn_plan = lower(&ffn, 0, &[(Rows, 8)], &ffn_dev).unwrap();
    assert_eq!(
        entries(&ffn_plan).into_iter().filter(|&e| e == PG).count(),
        1
    );
    // Capped decode posts fuse in grouped, direct, and split-K paths.
    let dev_for = |f| {
        Device::guess(&host())
            .on(apple())
            .pinned(Pins::default().pin("codes", named(f).unwrap()))
    };
    let dev = dev_for("trellis_mix_pmcgx");
    for post in [7u32, 8] {
        let capped = picked_graph_experts(128, true, post, 8);
        let pg = lower(&capped, 0, &[(Rows, 4)], &dev).unwrap();
        assert_eq!(entries(&pg), GRP, "grp post={post}");
        assert!(pg.steps.iter().all(|s| s.rule != "map"));
        let pd = lower(&capped, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(entries(&pd), [MIXED], "dir post={post}");
        assert!(pd.steps.iter().all(|s| s.rule != "map"));
        let sk_dev = tuned(&dev, &["picked_trellis_metal:dec_splits=2"]);
        let ps = lower(&capped, 0, &[(Rows, 1)], &sk_dev).unwrap();
        assert_eq!(entries(&ps), ["tm_pick_sk_pmcgx_t", RED]);
        let red = ps.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let a = red.kernel.launches(red).remove(0).args;
        assert_eq!(
            (a[10].u32(), a[11].u32()),
            (Some(post), Some(CAP.to_bits()))
        );
    }
    // Grouped split-K activates only on small-N, large-K shapes when tuned.
    let k3_dev = dev_for("trellis_k3_pmul1x_f16");
    let gsk_dev = tuned(&k3_dev, &["picked_trellis_metal:grp_splits=2"]);
    for (io, want) in [
        ([7168, 1536], &[PG, "tm_pickgrp_sk_pmul1xf16_k3_t", RED][..]),
        ([1536, 7168], &[PG, "tm_pickgrp_pmul1xf16_k3_t"][..]),
    ] {
        let g = picked_graph_sized(io, 128, true, 0, 10);
        assert_eq!(
            entries(&lower(&g, 0, &[(Rows, 16)], &gsk_dev).unwrap()),
            want
        );
    }
    // Uneven-K grouped split-K lowering for k3 and mixed forms.
    for (fname, sk) in [
        ("trellis_k3_pmul1x_f16", "tm_pickgrp_sk_pmul1xf16_k3_t"),
        ("trellis_mix_pmcgx", "tm_pickgrp_sk_pmcgx_t"),
    ] {
        let (b, g) = (
            dev_for(fname),
            picked_graph_sized([1408, 512], 8, true, 0, 4),
        );
        for k in GRP_SK_KNOBS {
            let p = lower(&g, 0, &[(Rows, 8)], &tuned(&b, &k)).unwrap();
            assert_eq!(entries(&p), [PG, sk, RED]);
        }
    }
}

/// Packs `count` expert matrices of shape `[k, n]`.
fn pack_codes(form: &str, [k, n]: [usize; 2], count: usize, side: u32, d: &mut Noise) -> Vec<u8> {
    if let Some((width, book)) = parse_form_any(form) {
        let per_byte = if book == Q7X_BOOK { 32 } else { 16 };
        return packed(
            k,
            n,
            side,
            &codes(count * n * k * width as usize / per_byte, d),
        );
    }
    let widths: Vec<u32> = (0..count).map(|i| [2u32, 3, 4][i % 3]).collect();
    let (mut bytes, at) = alloc_mixed(k, n, side, &widths);
    for (w, pos) in widths.into_iter().zip(at) {
        bytes[pos..pos + k * n * w as usize / 8].copy_from_slice(&codes(k * n * w as usize / 8, d));
    }
    bytes
}

/// Inputs `x` and ids. The gate joins at `post` 2.
fn picked_inputs(
    x: Tensor,
    ids: Vec<u32>,
    [r, n]: [usize; 2],
    post: u32,
    d: &mut Noise,
) -> Vec<Tensor> {
    let mut lead = if r > 1 {
        vec![x.shape[0], r]
    } else {
        vec![x.shape[0]]
    };
    let ids = Tensor::u32(lead.clone(), ids);
    lead.push(n);
    let mut ins = vec![x, ids];
    if matches!(post, 2 | 4 | 7) {
        ins.push(d.tensor(lead));
    }
    ins
}

/// Packed codes in a form, then `su`, `sv` and `signs`.
type Coded<'a> = (&'static dyn Load, &'a [u8], [&'a Tensor; 3]);

/// `plan` on `settings` matches the CPU on `g` and `ins`.
fn matches_cpu(settings: &Settings, plan: Plan, g: &Graph, c: Coded, ins: &[Tensor], case: &str) {
    let (form, bytes, scales) = c;
    let [su, sv, _] = scales;
    let (count, k, n) = (su.shape[0], su.shape[1], sv.shape[1]);
    let mut floats = vec![Tensor::f32(vec![count, n, k], form.unpack_all(bytes))];
    let mut weights = vec![Weight::Packed(form, bytes.to_vec())];
    for t in scales {
        floats.push(t.clone());
        weights.push(Weight::Floats(t.clone()));
    }
    let want = run(g, &floats, 0, ins).unwrap();
    let got = run_on(plan, settings, &weights, ins);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert_cos(got, want, 0.99999, case); // A scaled output keeps its cosine.
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    assert!(err <= 1e-4 * norm, "{case}: error {}", (err / norm).sqrt());
}

const PG: &str = "tm_pick_group";
const PT: &str = "tm_pick_turn_x";
const RED: &str = "tm_pick_reduce";
const K_MIN: &str = "picked_trellis_metal:grp_split_min_k=256";
/// Each way's launches, by book.
const GRP: &[&str] = &[PG, "tm_pickgrp_pmcgx_t"];
const GRP_K3: &[&str] = &[PG, "tm_pickgrp_pmcgx_k3_t"];
const GRP_GEN: &[&str] = &[PG, "tm_pickgrp_gen"];
const GRP_P1X: &[&str] = &[PG, "tm_pickgrp_pmul1x_t"];
const PF16: &[&str] = &[PG, PT, "tm_pickmix_pf16_pmcgx_t"];
const PF32: &[&str] = &[PG, PT, "tm_pickmix_pf32_pmcgx_t"];
const PF64: &[&str] = &[PG, PT, "tm_pickmix_pf64_pmcgx_t"];
const PF32_GEN: &[&str] = &[PG, "tm_pick_pf32_gen"];
const PF16_P1X: &[&str] = &[PG, PT, "tm_pickmix_pf16_pmul1x_t"];
const PF32_P1X: &[&str] = &[PG, PT, "tm_pickmix_pf32_pmul1x_t"];

/// Hits nr = 1..4 across 32 rows.
const GRP_IDS: [u32; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6,
];
/// Grouped split-K knobs for uneven K=1408.
const GRP_SK_KNOBS: [[&str; 2]; 2] = [
    ["picked_trellis_metal:grp_splits=2", K_MIN],
    ["picked_trellis_metal:grp_splits=4", K_MIN],
];

#[test]
fn metal_picked_matches_cpu() {
    let Some(settings) = any_gpu() else {
        return;
    };
    const GRP_COUNT: usize = 24;
    const TX: [[&str; 2]; 3] = [
        ["tm_picktx16_pmcgx_t", "tm_picktx16_pmul1x_t"],
        ["tm_picktx32_pmcgx_t", "tm_picktx32_pmul1x_t"],
        ["tm_picktx_pmcgx_t", "tm_picktx_pmul1x_t"],
    ];
    let mut draws = Noise(53);
    let su_all = draws.tensor(vec![GRP_COUNT, INP]);
    let sv_all = draws.tensor(vec![GRP_COUNT, OUT]);
    let few = |t: &Tensor, w, c| Tensor::f32(vec![c, w], t.floats().unwrap()[..c * w].to_vec());
    let (su_few, sv_few) = (few(&su_all, INP, COUNT), few(&sv_all, OUT, COUNT));
    let (su7, sv7) = (few(&su_all, INP, 7), few(&sv_all, OUT, 7));
    let signs = draws.tensor(vec![OUT]);
    for side in [1u32, INPUT_SIDE] {
        for (count, mixed, rotated, post, repeat, rows, skew, want_entries) in [
            (COUNT, true, true, 0, 1, 5usize, 0u8, &[MIXED][..]),
            (COUNT, true, true, 1, 1, 5, 0, &[MIXED]),
            (COUNT, true, true, 2, 2, 5, 0, &[MIXED]),
            (COUNT, true, false, 0, 1, 5, 0, &[GENERAL]),
            (COUNT, false, true, 1, 2, 5, 0, &["tm_pick_pmcgx_k3_t"]),
            (COUNT, false, false, 0, 1, 5, 0, &[GENERAL]),
            (GRP_COUNT, true, true, 0, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 2, 4, 8, 2, GRP),
            (GRP_COUNT, true, false, 0, 1, 32, 2, GRP_GEN),
            (GRP_COUNT, false, true, 1, 4, 8, 2, GRP_K3),
            (GRP_COUNT, false, false, 0, 1, 32, 2, GRP_GEN),
            (COUNT, true, true, 0, 1, 64, 0, PF16),
            (COUNT, true, true, 0, 1, 64, 1, PF16),
            (COUNT, true, true, 1, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 1, PF32),
            (COUNT, false, true, 0, 2, 128, 0, PF64),
            (COUNT, true, true, 1, 2, 128, 1, PF64),
            (COUNT, true, true, 1, 2, 128, 0, PF64),
            (COUNT, false, false, 0, 1, 80, 0, PF32_GEN),
            (COUNT, true, true, 2, 2, 5, 0, &["tm_pickmix_pmul1x_t"]),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP_P1X),
            (COUNT, true, true, 0, 1, 64, 0, PF16_P1X),
            (COUNT, true, true, 2, 2, 40, 1, PF32_P1X),
            (7, false, true, 0, 1, 228, 3, PF64),
        ] {
            let pmul1x = want_entries.iter().any(|e| e.contains("pmul1x"));
            let names = [
                ["trellis_k3_pmcgx", "trellis_k3_pmul1x"],
                ["trellis_mix_pmcgx", "trellis_mix_pmul1x"],
            ];
            let form_name = names[usize::from(mixed)][usize::from(pmul1x)];
            let bytes = pack_codes(form_name, [INP, OUT], count, side, &mut draws);
            let form = named(form_name).unwrap();
            let g = picked_graph_experts(count, rotated, post, repeat);
            let x = draws.tensor(vec![rows, INP]);
            let id_vals: Vec<u32> = match skew {
                3 => [1usize, 16, 17, 33, 48, 49, 64]
                    .into_iter()
                    .enumerate()
                    .flat_map(|(e, c)| std::iter::repeat_n(e as u32, c))
                    .collect(),
                2 => GRP_IDS.to_vec(),
                1 => (0..rows * repeat)
                    .map(|i| usize::from(i >= 35) + usize::from(i >= 48) + usize::from(i >= 61))
                    .map(|v| v as u32)
                    .collect(),
                _ => (0..rows * repeat)
                    .map(|i| ((i * 3 + 1) % count) as u32)
                    .collect(),
            };
            let ins = picked_inputs(x, id_vals, [repeat, OUT], post, &mut draws);
            let (su, sv) = match count {
                7 => (&su7, &sv7),
                GRP_COUNT => (&su_all, &sv_all),
                _ => (&su_few, &sv_few),
            };
            let device = Device::guess(&settings).pinned(Pins::default().pin("codes", form));
            let mut legs = vec![(
                device.clone().without(form.suffixed("picked_metal_tx_t")),
                want_entries.to_vec(),
            )];
            if device.platform.limits.tensor_ops
                && want_entries.iter().any(|e| e.starts_with("tm_pickmix_pf"))
            {
                let classic = device.without(form.suffixed("picked_metal_pf_t"));
                let tier = usize::from(rows * repeat > count * 16)
                    + usize::from(rows * repeat > count * 32);
                legs.push((classic, vec![PG, PT, TX[tier][usize::from(pmul1x)]]));
            }
            for (device, want_entries) in legs {
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let case = format!("s={side} m={mixed} r={rotated} p={post} k={repeat} n={rows}");
                if device.platform.backend == "metal" {
                    assert_eq!(entries(&plan), want_entries, "{case}");
                }
                matches_cpu(
                    &settings,
                    plan,
                    &g,
                    (form, &bytes[..], [su, sv, &signs]),
                    &ins,
                    &case,
                );
            }
        }
    }
}

/// `[k, n]`, count, rows, repeat and post.
type Sizes = ([usize; 2], usize, usize, usize, u32);
/// Form, sizes, launches and tensor ops.
type Case<'a> = (&'a str, Sizes, &'a [&'a str], bool);
/// Runtime knobs and optional row IDs.
type Extra<'a> = (&'a [&'a str], Option<&'a [u32]>);

/// One rotated picked case, checked against the CPU.
fn check_case(settings: &Settings, c: Case<'_>, (knobs, ids): Extra<'_>, draws: &mut Noise) {
    let (form_name, ([k, n], count, rows, repeat, post), want, tensor) = c;
    let form = named(form_name).unwrap();
    let g = picked_graph_sized([k, n], count, true, post, repeat);
    let bytes = pack_codes(form_name, [k, n], count, INPUT_SIDE, draws);
    let su = draws.tensor(vec![count, k]);
    let sv = draws.tensor(vec![count, n]);
    let signs = draws.tensor(vec![n]);
    let x = draws.tensor(vec![rows, k]);
    let ids = match ids {
        Some(s) => s.to_vec(),
        None => (0..rows * repeat)
            .map(|i| ((i * 3 + 1) % count) as u32)
            .collect(),
    };
    let ins = picked_inputs(x, ids, [repeat, n], post, draws);
    let barred = ["picked_metal_tx_t", "picked_metal_pf_t"][usize::from(tensor)];
    let base = Device::guess(settings)
        .pinned(Pins::default().pin("codes", form))
        .without(form.suffixed(barred));
    let device = if knobs.is_empty() {
        base
    } else {
        tuned(&base, knobs)
    };
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
    let label = format!("{form_name} post={post} knobs={knobs:?} want={want:?}");
    assert_eq!(entries(&plan), want, "{label}");
    let coded = (form, &bytes[..], [&su, &sv, &signs]);
    matches_cpu(settings, plan, &g, coded, &ins, &label);
}

/// Every picked way for `form`.
fn check_ways(form: &str, book: &str, seed: u64) {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    let mut draws = Noise(seed);
    let fixed_k = match (book, form.split('_').nth(1)) {
        ("mul1" | "pmcgx", Some(k @ ("k2" | "k3" | "k4"))) => Some(k),
        ("pmul1xf16", Some(k @ ("k2" | "k2p5" | "k3" | "k4"))) => Some(k),
        ("mul1f16", Some(k @ "k6")) => Some(k),
        ("q7x", Some(k @ ("k1" | "k1p25"))) => Some(k),
        _ => None,
    };
    let entry = |kind: &str| format!("tm_{kind}_{book}_t");
    let pick = |k: &str| fixed_k.map_or_else(|| entry(k), |w| format!("tm_{k}_{book}_{w}_t"));
    let direct = fixed_k.map_or_else(|| entry("pickmix"), |w| format!("tm_pick_{book}_{w}_t"));
    let [split, grp, grp_sk] = ["pick_sk", "pickgrp", "pickgrp_sk"].map(pick);
    let fixed_tx = fixed_k.filter(|_| book != "pmcgx");
    let tx_entry = |kind: &str| match fixed_tx {
        Some(k) if book != "mul1" || kind == "picktx" => format!("tm_{kind}_{book}_{k}_t"),
        _ => entry(kind),
    };
    let [tx16, tx32, tx64] = ["picktx16", "picktx32", "picktx"].map(tx_entry);
    let [pf16, pf32, pf64] = ["pf16", "pf32", "pf64"].map(|t| entry(&format!("pickmix_{t}")));
    let mut case = |io, count, rows, repeat, post, want: &[&str], tensor| {
        let c = (form, (io, count, rows, repeat, post), want, tensor);
        check_case(&settings, c, (&[], None), &mut draws);
    };
    let extra: &[u32] = if form == "trellis_k4_pmcgx" {
        &[3, 4, 6, 7, 8]
    } else {
        &[]
    };
    for post in [0, 5, 8] {
        if post < 8 || extra.contains(&post) {
            case([256, 256], 4, 2, 1, post, &[&direct], false);
            case([256, 256], 8, 4, 4, post, &[PG, &grp], false);
        }
    }
    let sk = [&split[..], RED];
    for &post in [0, 1, 2, 5].iter().chain(extra) {
        case([1408, 512], 8, 1, 8, post, &sk, false);
    }
    for &post in [2].iter().chain(extra) {
        case([256, 256], 4, 64, 1, post, &[PG, PT, &pf16], false);
    }
    for &post in [5].iter().chain(extra) {
        case([256, 256], 4, 80, 1, post, &[PG, PT, &pf32], false);
        case([256, 256], 4, 200, 1, post, &[PG, PT, &pf64], false);
        if tensor_ops {
            case([256, 256], 4, 64, 1, post, &[PG, PT, &tx16], true);
            case([256, 256], 4, 80, 1, post, &[PG, PT, &tx32], true);
            case([256, 256], 4, 200, 1, post, &[PG, PT, &tx64], true);
        }
    }
    let gsk = [PG, &grp_sk[..], RED];
    for knobs in GRP_SK_KNOBS {
        for &post in [0, 1, 2, 5].iter().chain(extra) {
            let c = (form, ([1408, 512], 8, 8, 4, post), &gsk[..], false);
            check_case(&settings, c, (&knobs, Some(&GRP_IDS)), &mut draws);
        }
    }
}

#[test]
fn mcg_matches_cpu() {
    check_ways("trellis_k2", "mcg", 0x51a7_2000);
    check_ways("trellis_k3", "mcg", 0x51a7_3000);
    check_ways("trellis_k4", "mcg", 0x51a7_4000);
}

#[test]
fn mul1_split_matches_cpu() {
    check_ways("trellis_k2_mul1", "mul1", 0x51a7_2001);
    check_ways("trellis_k3_mul1", "mul1", 0x51a7_3001);
    check_ways("trellis_k4_mul1", "mul1", 0x51a7_4001);
}

#[test]
fn pmul1x_f16_matches_cpu() {
    check_ways("trellis_k4_pmul1x_f16", "pmul1xf16", 0x9f16_0004);
    check_ways("trellis_k3_pmul1x_f16", "pmul1xf16", 0x9f16_0006);
    check_ways("trellis_k2_pmul1x_f16", "pmul1xf16", 0x9f16_0002);
    check_ways("trellis_k4p5_pmul1x_f16", "pmul1xf16", 0x9f16_0009);
    check_ways("trellis_k2p5_pmul1x_f16", "pmul1xf16", 0x9f16_0005);
    check_ways("trellis_k1p5_pmul1x_f16", "pmul1xf16", 0x9f16_0003);
    check_ways("trellis_k2p5_pmcgx", "pmcgx", 0x9f16_0105);
    check_ways("trellis_k4_pmcgx", "pmcgx", 0x9f16_0108);
    check_ways("trellis_k1p5_pmul1x", "pmul1x", 0x9f16_0203);
}

#[test]
fn grp_sk_matches_cpu() {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut draws = Noise(0x9f16_5c00);
    // In-rank (nr=1..4) plus off-rank (>= count=8) IDs.
    let mut off_ids = GRP_IDS;
    (off_ids[4], off_ids[7], off_ids[13]) = (8, 99, 8);
    let mix = [PG, "tm_pickgrp_sk_pmcgx_t", RED];
    let k3 = [PG, "tm_pickgrp_sk_pmul1xf16_k3_t", RED];
    for knobs in GRP_SK_KNOBS {
        for post in [0, 1, 2, 5] {
            for (form, want, ids) in [
                ("trellis_mix_pmcgx", &mix[..], &GRP_IDS[..]),
                ("trellis_k3_pmul1x_f16", &k3[..], &off_ids[..]),
            ] {
                let c = (form, ([1408, 512], 8, 8, 4, post), want, false);
                check_case(&settings, c, (&knobs, Some(ids)), &mut draws);
            }
        }
    }
}

#[test]
fn mul1_f16_matches_cpu() {
    check_ways("trellis_k2_mul1_f16", "mul1f16", 0x51a7_0205);
    check_ways("trellis_k3_mul1_f16", "mul1f16", 0x51a7_0305);
    check_ways("trellis_k4_mul1_f16", "mul1f16", 0x51a7_0405);
    check_ways("trellis_k5_mul1_f16", "mul1f16", 0x51a7_0505);
    check_ways("trellis_k6_mul1_f16", "mul1f16", 0x51a7_0605);
}

#[test]
fn q7x_matches_cpu() {
    check_ways("trellis_k0p75_q7x", "q7x", 0x51a7_0306);
    check_ways("trellis_k1_q7x", "q7x", 0x51a7_0406);
    check_ways("trellis_k1p25_q7x", "q7x", 0x51a7_0506);
}

#[test]
fn compact_scales() {
    use tessera_rule_cases::testing::trellis::{MoeSpec, low, moe_graph, set_knobs};
    use tessera_rule_cases::testing::{check_compact_parity, compact_scale_pins};
    let spec = MoeSpec {
        bf16_io: false,
        ..Default::default()
    };
    let (fname, g) = ("trellis_k3_mul1", moe_graph(spec, None));
    let base = Device::guess(&host()).pinned(compact_scale_pins(fname, false));
    let gsk = [
        "group_min_rows=4",
        "pf_min_rows=64",
        "grp_splits=2",
        "grp_split_min_k=256",
    ];
    let cases: &[(usize, &str, &[&str])] = &[
        (1, RULE, &["dec_splits=1", "group_min_rows=16"]),
        (1, RULE, &["dec_splits=2", "group_min_rows=16"]),
        (8, RULE, &["group_min_rows=4", "pf_min_rows=64"]),
        (8, RULE, &gsk),
        (64, RULE, &["pf_min_rows=16", "pf_density=1"]),
    ];
    for tx in [false, true] {
        for &(rows, _, knobs) in cases {
            let mut plat = apple();
            plat.limits.tensor_ops = tx;
            let mut dev = base.clone().on(plat);
            set_knobs(&mut dev, RULE, knobs.iter().copied());
            let pl = low(&g, rows as u64, &dev);
            assert!(
                pl.steps.iter().any(|s| s.rule == RULE)
                    && pl.steps.iter().all(|s| s.kernel.name() != "widen")
            );
        }
    }
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let mut plat = apple();
    plat.limits.tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    check_compact_parity(&(settings.clone(), plat.clone()), spec, fname, cases);
    if plat.limits.tensor_ops {
        plat.limits.tensor_ops = false;
        check_compact_parity(&(settings, plat), spec, fname, &cases[4..]);
    }
}

#[test]
fn picked_a8_dispatch() {
    let f = named("trellis_k2p5_pmul1x_f16").unwrap();
    let (g, m5) = (picked_graph_sized([512, 128], 4, true, 0, 1), m5_max());
    let base = Device::guess(&host())
        .on(m5.clone())
        .pinned(Pins::default().pin("codes", f))
        .without(f.suffixed("picked_metal_pf_t"));
    let mut a8 = base.clone();
    a8.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
    let blk = tuned(&a8, &["picked_trellis_metal:a8_scale=1"]);
    let pe = |gr: &Graph, d: &Device| entries(&lower(gr, 0, &[(Rows, 200)], d).unwrap());
    let g2 = picked_graph_sized([512, 128], 2, true, 0, 1);
    for (gr, d, w) in [
        (&g, &base, ["tm_pick_turn_x", "tm_picktx_pmul1xf16_k2p5_t"]),
        (&g, &a8, ["tm_picka8_prep_tok", "tm_picktx_a8tok_k2p5"]),
        (&g2, &a8, ["tm_picka8_prep_tok", "tm_picktx128_a8tok_k2p5"]),
        (&g, &blk, ["tm_picka8_prep_blk", "tm_picktx32_a8blk_k2p5"]),
    ] {
        assert_eq!(pe(gr, d)[1..], w);
    }
    let mut no_tx = m5;
    no_tx.limits.tensor_ops = false;
    assert!(!pe(&g, &a8.on(no_tx)).iter().any(|e| e.contains("a8")));
}
