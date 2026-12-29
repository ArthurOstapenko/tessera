//! Verifies native Metal grouped-Q split-K MLA attention.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_metal_flash as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal, rows};
use tessera_rule_cases::testing::{has_step as has, rule_step, tuned};

use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Segments, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F16_FORM, FP8_FORM, Load, named};
use tessera_lower::{Device, Pins, Plan, lower};

use tessera_run_device::testing::host;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn metal_dev(arch: &str, specs: &[&str]) -> Device {
    let dev = Device::guess(&host())
        .on(apple(arch, &format!("Apple {arch}"), 20, 273e9))
        .pinned(Pins::default().kept(BF16_FORM));
    tuned(&dev, specs)
}

const MLA: &str = "mla_metal_reduce";

fn mla_entry(p: &Plan) -> String {
    rule_step(p, "mla_metal", Some("mla_metal"))
        .kernel
        .source()
        .entry()
        .to_string()
}

/// The split count of the `reduce` step, or 1.
fn splits(plan: &Plan, reduce: &str) -> usize {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == reduce)
        .map_or(1, |s| s.kernel.sizes()[1])
}

#[test]
fn knobs_override_mla_schedule() {
    let g = graphs::mla_attend_rows(&[Dim::bounded(Rows, 64)], 16, 2048, 2);
    let run_plan = |arch: &str, rows: u64, ctx: u64, spec: &str| {
        let k: &[&str] = if spec.is_empty() { &[] } else { &[spec] };
        let sizes = [(Seqs, 2), (Rows, rows), (Context, ctx), (Segments, 1)];
        splits(&lower(&g, 0, &sizes, &metal_dev(arch, k)).unwrap(), MLA)
    };
    for (arch, rows, ctx, spec, want) in [
        ("apple9", 1, 2048, "", 16),
        ("apple9", 1, 2048, "mla_metal:splits=4", 4),
        ("apple9", 1, 2048, "mla_metal:split_goal=8", 8),
        ("apple9", 1, 384, "", 3),
        ("apple9", 1, 384, "mla_metal:split_min_keys=512", 1),
    ] {
        assert_eq!(
            run_plan(arch, rows, ctx, spec),
            want,
            "{arch} {rows} {spec}"
        );
    }
}

fn mla_sunk_swa_graph(heads: u64, width: u64, out_width: u64, ctx: u64, back: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, width),
    ]);
    let ids = TensorType::new([Rows], DType::U32);
    let one = DimExpr::Const(1);
    let port = |role, ty| Port { role, ty };
    let kv_ty = TensorType::new(vec![Rows.into(), one.clone(), HeadDim.into()], DType::F32);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let [q, kv, slots, pos] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, q_ty),
            port(Role::Tokens, kv_ty),
            port(Role::Slots, ids.clone()),
            port(Role::Positions, ids),
        ],
    );
    let sinks = m.weight(
        &[tessera_graph::PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    let k_ty = TensorType::new(
        vec![Seqs.into(), Context.into(), one, HeadDim.into()],
        DType::F32,
    );
    let k = kv.append(&m.kept(k_ty), [&slots, &pos]);
    let raw = m.attend_rows_sinks(
        Mask::Back(back),
        1.0 / (width as f32).sqrt(),
        [&q, &k, &k],
        [&slots, &pos],
        None,
        &sinks,
    );
    let out = if out_width < width {
        raw.slice(2, 0u64, out_width)
    } else {
        raw
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn mla_swa_sinks_dispatch() {
    let g = mla_sunk_swa_graph(64, 576, 512, 131_072, 511);
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    for sink_form in [BF16_FORM, F16_FORM] {
        let mut pins = Pins::default().kept(BF16_FORM);
        pins.weights = sink_form;
        let dev = Device::guess(&host()).on(m5.clone()).pinned(pins);
        for rows in [1u64, 6] {
            let sizes = [(Seqs, 4), (Rows, rows), (Context, 131_072), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let mla = rule_step(&plan, "mla_metal", Some("mla_metal"));
            assert_eq!(mla.kernel.sizes()[5], 512, "seen must reflect SWA window");
            assert!(!has(&plan, "listed_split"), "SWA must keep mla_metal");
            assert!(!has(&plan, "widen"), "narrow sinks must stay narrow");
            assert!(splits(&plan, MLA) <= 4, "splits must be bounded by window");
        }
    }
    (m5.limits.tensor_ops, m5.limits.msl_bfloat) = (true, true);
    let g_sg = mla_sunk_swa_graph(64, 512, 512, 4096, 4095);
    let sz = [(Seqs, 4), (Rows, 256), (Context, 4096), (Segments, 1)];
    for (kv, sfx) in [(BF16_FORM, "bf16"), (F16_FORM, "f16"), (FP8_FORM, "fp8")] {
        let mut pins = Pins::default().kept(kv);
        pins.activations = BF16_FORM;
        let d = Device::guess(&host()).on(m5.clone()).pinned(pins);
        let p0 = lower(&g_sg, 0, &sz, &d).unwrap();
        let p1 = lower(&g_sg, 0, &sz, &tuned(&d, &["mla_metal:sg=0"])).unwrap();
        assert_eq!(mla_entry(&p0), format!("mla_sg_nope_512_{sfx}"));
        assert_eq!(mla_entry(&p1), format!("mla_tx_nope_512_bk32_{sfx}"));
    }
}

#[test]
fn mla_bf16_sinks_parity() {
    let Some(settings) = metal() else {
        return;
    };
    for (heads, width, out_width, back) in [
        (32u64, 576, 512, 127),
        (64, 576, 512, 127),
        (8, 128, 128, 63),
    ] {
        let g = mla_sunk_swa_graph(heads, width, out_width, 512, back);
        let mut draws = Noise(409 + heads);
        let fill = |shape: Vec<usize>, d: &mut Noise| {
            let len: usize = shape.iter().product();
            Tensor::f32(shape, (0..len).map(|_| d.draw() * 0.5).collect())
        };
        let sinks_f32: Vec<f32> = (0..heads).map(|_| draws.draw() * 2.0).collect();
        let sinks_bf16_bytes: Vec<u8> = BF16_FORM.pack(&sinks_f32);
        let sinks_ref: Vec<f32> = (0..heads as usize)
            .map(|i| BF16_FORM.unpack(&sinks_bf16_bytes, i))
            .collect();
        let ref_weights = [Tensor::f32(vec![heads as usize], sinks_ref)];
        let sinks_w = Tensor::f32(vec![heads as usize], sinks_f32);

        let mut store = Store::default();
        let mut runner = None;
        type StepCase<'a> = (&'a [(u32, u32, u32)], &'a [&'a str]);
        let steps: &[StepCase<'_>] = &[
            (&[(0, 0, 160), (1, 0, 96)], &["mla_metal:splits=1"]),
            (&[(0, 160, 1), (1, 96, 1)], &["mla_metal:splits=2"]),
            (&[(0, 161, 4), (1, 97, 2)], &["mla_metal:splits=1"]),
        ];
        for &(segs, specs) in steps {
            let (slots, positions) = rows(segs);
            let n = slots.len();
            let inputs = [
                fill(vec![n, heads as usize, width as usize], &mut draws),
                fill(vec![n, 1, width as usize], &mut draws),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want = run_kept(&g, &ref_weights, &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default().kept(BF16_FORM);
            pins.weights = BF16_FORM;
            let dev = tuned(&Device::guess(&settings).pinned(pins), specs);
            let sizes = [(Seqs, 4), (Rows, n as u64), (Context, 512), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(has(&plan, "mla_metal"), "h={heads} w={width}");
            let got = advance(&mut runner, plan, &settings, Some(&sinks_w), &inputs).remove(0);
            let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(off < 5e-2, "mla bf16 h={heads} w={width} n={n}: {off:e}");
        }
    }
}

#[test]
fn mla_nope512_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let f32_form = named("f32").expect("f32 form");
    let int4 = named("int4").expect("int4 form");
    let q_bf = Some(BF16_FORM);
    // Heads, width, KV form, query pin, tensor ops, entry, tolerance.
    type F = &'static dyn Load;
    type Case = (u64, u64, F, Option<F>, bool, &'static str, f32);
    let cases: [Case; 9] = [
        (64, 512, f32_form, None, true, "mla_mma_nope_512_f32", 5e-3),
        (64, 512, BF16_FORM, None, true, "mla_tx_nope_512_bf16", 5e-2),
        (64, 512, BF16_FORM, q_bf, true, "mla_tx_nope_512_bf16", 5e-2),
        (64, 512, F16_FORM, None, true, "mla_tx_nope_512_f16", 5e-2),
        (64, 512, FP8_FORM, None, true, "mla_tx_nope_512_fp8", 1e-1),
        (64, 512, int4, None, true, "mla_tx_nope_512_int4", 2e-1),
        (64, 512, int4, None, false, "mla_mma_nope_512_int4", 2e-1),
        (64, 576, int4, None, true, "mla_tx_512_int4", 2e-1),
        (32, 512, int4, None, true, "mla_tx32_nope_512_int4", 2e-1),
    ];
    type StepCase<'a> = (&'a [(u32, u32, u32)], &'a [&'a str]);
    let s0 = &["mla_metal:sg=0", "mla_metal:splits=1"][..];
    let s2 = &[
        "mla_metal:sg=1",
        "mla_metal:bk32_min_rows=1",
        "mla_metal:splits=2",
    ][..];
    let steps: &[StepCase<'_>] = &[
        (&[(0, 0, 128), (1, 0, 64)], &["mla_metal:splits=1"]),
        (&[(0, 128, 1), (1, 64, 1)], &["mla_metal:split_min_keys=64"]),
        (&[(0, 129, 128), (1, 65, 64)], s0),
        (&[(0, 257, 4), (1, 129, 4)], s2),
    ];
    for (heads, width, kv_form, q_pin, want_tx, want_entry, tol) in cases {
        let g = mla_sunk_swa_graph(heads, width, 512, 512, 511);
        let mut draws = Noise(701 + heads + width);
        let fill = |shape: Vec<usize>, d: &mut Noise| {
            let len: usize = shape.iter().product();
            Tensor::f32(shape, (0..len).map(|_| d.draw() * 0.4).collect())
        };
        let sinks_w = Tensor::f32(vec![heads as usize], vec![-1e9; heads as usize]);
        let mut store = Store::default();
        let mut runner = None;
        let has_sg = want_entry.starts_with("mla_tx_nope_512_") && kv_form.name() != "int4";
        for &(segs, specs) in if has_sg { steps } else { &steps[..2] } {
            let (slots, positions) = rows(segs);
            let n = slots.len();
            let inputs = [
                fill(vec![n, heads as usize, width as usize], &mut draws),
                fill(vec![n, 1, width as usize], &mut draws),
                Tensor::u32(vec![n], slots),
                Tensor::u32(vec![n], positions),
            ];
            let want =
                run_kept(&g, std::slice::from_ref(&sinks_w), &mut store, 0, &inputs).unwrap();
            let mut pins = Pins::default().kept(kv_form);
            if let Some(qf) = q_pin {
                pins.activations = qf;
            }
            let mut dev = Device::guess(&settings).pinned(pins);
            if !want_tx {
                dev.platform.limits.tensor_ops = false;
            }
            let dev = tuned(&dev, specs);
            let sizes = [(Seqs, 4), (Rows, n as u64), (Context, 512), (Segments, 1)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let entry = mla_entry(&plan);
            if (dev.platform.limits.tensor_ops || !want_entry.starts_with("mla_tx"))
                && (heads > 32 || splits(&plan, MLA) <= 2)
            {
                let bk = n >= 128 || specs.contains(&"mla_metal:bk32_min_rows=1");
                let sg = bk && !specs.contains(&"mla_metal:sg=0") && kv_form.name() != "int4";
                let expect = match (want_entry.strip_prefix("mla_tx_nope_512_"), sg, bk) {
                    (Some(s), true, _) => format!("mla_sg_nope_512_{s}"),
                    (Some(s), false, true) => format!("mla_tx_nope_512_bk32_{s}"),
                    _ => want_entry.to_string(),
                };
                assert_eq!(entry, expect, "w={} kv={}", width, kv_form.name());
                if n >= 128 && want_entry == "mla_tx_nope_512_bf16" && q_pin.is_none() {
                    let td = tuned(&dev, &["mla_metal:bk32_min_rows=256"]);
                    let tp = lower(&g, 0, &sizes, &td).unwrap();
                    assert_eq!(mla_entry(&tp), want_entry);
                }
            }
            let got = advance(&mut runner, plan, &settings, Some(&sinks_w), &inputs).remove(0);
            let got_f = got.floats().unwrap();
            assert!(got_f.iter().all(|v| v.is_finite()), "non-finite {entry}");
            let off = max_abs_diff(got_f, want[0].floats().unwrap());
            assert!(off < tol, "{entry} h={heads} w={width} n={n}: off={off:e}");
        }
    }
}
