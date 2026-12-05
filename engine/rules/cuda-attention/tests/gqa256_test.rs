//! CUDA listed GQA-256 checks that `cases/gqa256.json` cannot state.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;

use common::{SKIP, max_abs_diff, ragged_gqa256_graph, whole_gqa256_graph};
use tessera_device::Backend;
use tessera_graph::DType;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;

/// The q dtype of the case format is f32 only.
#[test]
fn gqa256_bf16_query_entries() {
    let mut entries = Vec::new();
    let mut keys = Vec::new();
    for (q_dt, y_form, splits, want_entry) in [
        (DType::Bf16, F32_FORM, 1, "bf16x_tessera_gqa256_attend_bf16"),
        (
            DType::Bf16,
            BF16_FORM,
            1,
            "bf16xy_tessera_gqa256_attend_bf16",
        ),
        (
            DType::Bf16,
            BF16_FORM,
            2,
            "bf16x_tessera_gqa256_attend_bf16",
        ),
        (DType::F32, F32_FORM, 1, "tessera_gqa256_attend_bf16"),
    ] {
        let mut g_io = ragged_gqa256_graph(1, 64, 4, 24, 2, 32, false);
        g_io.entries[0].inputs[0].ty.dtype = q_dt;
        g_io.nodes[0].ty.dtype = q_dt;
        let pins = Pins::default().kept(BF16_FORM).outputs(y_form);
        let mut dev = common::cuda_dev("sm_121", Compute::Bf16).pinned(pins);
        dev.knobs
            .parse(&format!("fast_gqa256_attend:splits={splits}"))
            .unwrap();
        let plan = lower(&g_io, 0, &[(Seqs, 1), (Context, 64), (Rows, 4)], &dev).unwrap();
        let step = common::step_named(&plan, "fast_gqa256_attend");
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry);
        if splits == 1 {
            entries.push(entry);
            keys.push(step.kernel.load_key().unwrap());
        }
    }
    entries.sort_unstable();
    entries.dedup();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(entries.len(), 3, "each I/O variant needs its own entry");
    assert_eq!(keys.len(), 3, "each I/O variant needs its own load key");
}

/// Live CUDA on crafted holes, exact values, sinks and range.
#[test]
fn gqa256_crafted_parity() {
    let g_whole = whole_gqa256_graph(1, 64, 24, 2, 32);
    let (ctx, heads, kv, picks) = (64usize, 24usize, 2usize, 32usize);
    let z = |r, h, val| Tensor::f32(vec![1, r, h, 256], vec![val; r * h * 256]);
    let mut hole_ids = vec![SKIP; ctx * picks];
    for (r, row) in hole_ids.chunks_mut(picks).enumerate() {
        row[23] = 0;
        if r >= 2 {
            row[29] = (r.min(ctx - 1)) as u32;
        }
    }
    let hole_ins = vec![
        z(ctx, heads, 0.0),
        z(ctx, kv, 0.0),
        z(ctx, kv, 12.5),
        Tensor::u32(vec![1, ctx, picks], hole_ids),
    ];
    let hole_want = run(&g_whole, &[], 0, &hole_ins).unwrap();
    let hole_views: Vec<_> = hole_ins.iter().map(Tensor::view).collect();

    let mut exact_ids = vec![SKIP; ctx * picks];
    for row in exact_ids.chunks_mut(picks) {
        row[0] = 0;
    }
    let exact_ins = [
        z(ctx, heads, 0.0),
        z(ctx, kv, 0.0),
        z(ctx, kv, 257.0),
        Tensor::u32(vec![1, ctx, picks], exact_ids),
    ];
    let exact_views: Vec<_> = exact_ins.iter().map(Tensor::view).collect();

    // An empty sink split must not read stale partials.
    let sink = common::empty_sink_case();
    let v0: Vec<_> = sink.f0.iter().map(Tensor::view).collect();
    let v1: Vec<_> = sink.f1.iter().map(Tensor::view).collect();

    // FP8 KV keeps BF16 queries past the FP16 range (Q=131072).
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let g_fp8 = ragged_gqa256_graph(1, 64, 1, 24, 2, 16, false);
    let mut fp8_ids = vec![SKIP; 16];
    fp8_ids[0] = 0;
    let fp8_feeds = [
        z1(24, 131_072.0),
        z1(2, 0.0),
        z1(2, 2.0),
        Tensor::u32(vec![1, 16], fp8_ids),
        Tensor::u32(vec![1], vec![0]),
        Tensor::u32(vec![1], vec![0]),
    ];
    let fp8_exp = run_kept(&g_fp8, &[], &mut Store::default(), 0, &fp8_feeds).unwrap();
    let fp8_views: Vec<_> = fp8_feeds.iter().map(Tensor::view).collect();
    let step_sz = [(Seqs, 1), (Context, 64), (Rows, 1)];
    let whole_sz = [(Seqs, 1), (Context, ctx as u64)];

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev = |pins: Pins, compute| Device::guess(&settings).pinned(pins).with_compute(compute);
        let has = |p: &tessera_lower::Plan, name| p.steps.iter().any(|s| s.kernel.name() == name);

        let plan_h = lower(
            &g_whole,
            0,
            &whole_sz,
            &dev(Pins::all(F32_FORM), Compute::Bf16),
        );
        let plan_h = plan_h.unwrap();
        assert!(has(&plan_h, "fast_gqa256_attend"));
        let got_h = open(plan_h, &settings).unwrap().run(&hole_views).unwrap();
        let (d, at) = max_abs_diff(got_h[0].floats().unwrap(), hole_want[0].floats().unwrap());
        assert!(d <= 1.0e-2, "holes: max_abs={d:.5} at {at}");

        let plan_e = lower(
            &g_whole,
            0,
            &whole_sz,
            &dev(Pins::all(F32_FORM), Compute::Exact),
        );
        let got_e = open(plan_e.unwrap(), &settings)
            .unwrap()
            .run(&exact_views)
            .unwrap();
        assert!(
            got_e[0].floats().unwrap().iter().all(|&v| v == 257.0),
            "Compute::Exact must keep 257.0 exact"
        );

        let mut dev_s = dev(Pins::all(F32_FORM), Compute::Bf16);
        dev_s.knobs.parse("fast_gqa256_attend:splits=2").unwrap();
        let plan_s = lower(&sink.graph, 0, &step_sz, &dev_s).unwrap();
        assert!(has(&plan_s, "fast_gqa256_reduce"));
        let mut runner = open(plan_s, &settings).unwrap();
        runner.load(0, sink.weight.view()).unwrap();
        for (i, (v, w)) in [(&v0, &sink.w0), (&v1, &sink.w1)].into_iter().enumerate() {
            let got = runner.run(v).unwrap();
            let (d, at) = max_abs_diff(got[0].floats().unwrap(), w[0].floats().unwrap());
            assert!(d <= 1.0e-2, "sink call {i}: max_abs={d:.5} at {at}");
        }

        let pins_f = Pins::all(F32_FORM).kept(FP8_FORM);
        let plan_f = lower(&g_fp8, 0, &step_sz, &dev(pins_f, Compute::Bf16)).unwrap();
        assert!(has(&plan_f, "fast_gqa256_attend"));
        let got_f = open(plan_f, &settings).unwrap().run(&fp8_views).unwrap();
        let (d, at) = max_abs_diff(got_f[0].floats().unwrap(), fp8_exp[0].floats().unwrap());
        assert!(d <= 1.0e-2, "fp8 Q=131072: max_abs={d:.5} at {at}");
    }
}
