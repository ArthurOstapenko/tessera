//! CUDA listed GQA-256 checks that `cases/gqa256.json` cannot state.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;

use common::{SKIP, assert_close, ragged_gqa256_graph, whole_gqa256_graph};
use tessera_device::Backend;
use tessera_graph::DType;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;

/// The q dtype of the case format is f32 only.
#[test]
fn gqa256_bf16_query_entries() {
    let variants = [
        (DType::Bf16, F32_FORM, 1, "bf16x_"),
        (DType::Bf16, BF16_FORM, 1, "bf16xy_"),
        (DType::Bf16, BF16_FORM, 2, "bf16x_"),
        (DType::F32, F32_FORM, 1, ""),
    ];
    let distinct = common::io_entries(BF16_FORM, 32, &variants);
    assert_eq!(
        distinct,
        (3, 3),
        "each I/O variant needs its own entry and key"
    );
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
        let close = |label: &str, got: &[Tensor], want: &[Tensor]| {
            assert_close(
                label,
                got[0].floats().unwrap(),
                want[0].floats().unwrap(),
                1.0e-2,
            );
        };

        let dev_h = dev(Pins::all(F32_FORM), Compute::Bf16);
        let plan_h = lower(&g_whole, 0, &whole_sz, &dev_h).unwrap();
        common::step_named(&plan_h, "fast_gqa256_attend");
        let got_h = open(plan_h, &settings).unwrap().run(&hole_views).unwrap();
        close("holes", &got_h, &hole_want);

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
        common::step_named(&plan_s, "fast_gqa256_reduce");
        let mut runner = open(plan_s, &settings).unwrap();
        runner.load(0, sink.weight.view()).unwrap();
        for (i, (v, w)) in [(&v0, &sink.w0), (&v1, &sink.w1)].into_iter().enumerate() {
            close(&format!("sink call {i}"), &runner.run(v).unwrap(), w);
        }

        let pins_f = Pins::all(F32_FORM).kept(FP8_FORM);
        let plan_f = lower(&g_fp8, 0, &step_sz, &dev(pins_f, Compute::Bf16)).unwrap();
        common::step_named(&plan_f, "fast_gqa256_attend");
        let got_f = open(plan_f, &settings).unwrap().run(&fp8_views).unwrap();
        close("fp8 Q=131072", &got_f, &fp8_exp);
    }
}
