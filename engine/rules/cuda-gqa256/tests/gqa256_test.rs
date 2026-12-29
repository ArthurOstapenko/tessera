//! CUDA listed attention checks that JSON cases cannot state.

mod common;

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;

use common::{SKIP, assert_out, ragged_gqa256_graph, whole_gqa256_graph};
use tessera_graph::DType;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, NVFP4_FORM};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_text};
use tessera_rule_cases::testing::test_platform;
use tessera_run::open;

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
    assert_eq!(distinct, (3, 3), "one entry and key per variant");
}

#[test]
fn gqa256_sm120_defaults() {
    let plat = test_platform("cuda", "sm_120", 96 << 10);
    let dev = |kv| {
        Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(
                Pins::default()
                    .kept(kv)
                    .activations(BF16_FORM)
                    .outputs(BF16_FORM),
            )
    };
    let g_bf = ragged_gqa256_graph(1, 4096, 256, 24, 2, 4096, false);
    let p1 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 4096), (Rows, 1)],
        &dev(BF16_FORM),
    )
    .unwrap();
    assert_eq!(find_step(&p1, "fast_gqa256_attend").kernel.sizes()[5], 32);
    let p256 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 4096), (Rows, 256)],
        &dev(FP8_FORM),
    )
    .unwrap();
    let s256 = find_step(&p256, "fast_gqa256_attend");
    assert_eq!(s256.kernel.sizes()[5], 1);
    assert!(step_text(s256).contains("#define GQA256_FP8_MMA 1"));
    let p32_fp8 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 4096), (Rows, 32)],
        &dev(FP8_FORM),
    )
    .unwrap();
    assert!(
        !step_text(find_step(&p32_fp8, "fast_gqa256_attend")).contains("#define GQA256_FP8_MMA 1")
    );
    let p32_n4 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 4096), (Rows, 32)],
        &dev(NVFP4_FORM),
    )
    .unwrap();
    assert!(
        step_text(find_step(&p32_n4, "fast_gqa256_attend"))
            .contains("#define GQA256_NVFP4_MIN_BLOCKS 2")
    );
    let p64_n4 = lower(
        &g_bf,
        0,
        &[(Seqs, 1), (Context, 4096), (Rows, 64)],
        &dev(NVFP4_FORM),
    )
    .unwrap();
    assert!(
        !step_text(find_step(&p64_n4, "fast_gqa256_attend"))
            .contains("#define GQA256_NVFP4_MIN_BLOCKS 2")
    );
}

/// Live CUDA on crafted holes, sinks and range.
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

    // An empty sink split must not read stale partials.
    let sinks = [
        common::empty_sink_case(),
        common::mla_sink_case(16),
        common::mla_sink_case(64),
    ];
    let mla = ["fast_mla_attend", "fast_mla_attend_64"].map(|r| (r, "fast_mla_reduce"));
    let rules = [("fast_gqa256_attend", "fast_gqa256_reduce"), mla[0], mla[1]];

    // FP8 KV keeps BF16 queries past the FP16 range (Q=131072).
    let z1 = |h, val| Tensor::f32(vec![1, h, 256], vec![val; h * 256]);
    let g_fp8 = ragged_gqa256_graph(1, 64, 1, 24, 2, 16, false);
    let mut fp8_ids = vec![SKIP; 16];
    fp8_ids[0] = 0;
    let fp8_qkv = [z1(24, 131_072.0), z1(2, 0.0), z1(2, 2.0)];
    let fp8_feeds = common::pack_feeds(fp8_qkv, fp8_ids, vec![0], vec![0], 16);
    let fp8_exp = run_kept(&g_fp8, &[], &mut Store::default(), 0, &fp8_feeds).unwrap();
    let fp8_views: Vec<_> = fp8_feeds.iter().map(Tensor::view).collect();
    let step_sz = [(Seqs, 1), (Context, 64), (Rows, 1)];
    let whole_sz = [(Seqs, 1), (Context, ctx as u64)];

    for settings in cuda_runs() {
        let dev = |pins: Pins, compute| Device::guess(&settings).pinned(pins).with_compute(compute);

        let dev_h = dev(Pins::all(F32_FORM), Compute::Bf16);
        let plan_h = lower(&g_whole, 0, &whole_sz, &dev_h).unwrap();
        find_step(&plan_h, "fast_gqa256_attend");
        let got_h = open(plan_h, &settings).unwrap().run(&hole_views).unwrap();
        assert_out("holes", &got_h, &hole_want, 1.0e-2);

        for (sink, (rule, reduce)) in sinks.iter().zip(rules) {
            let mut dev_s = dev(Pins::all(F32_FORM), Compute::Bf16).favoring(rule);
            dev_s.knobs.parse(&format!("{rule}:splits=2")).unwrap();
            let plan_s = lower(&sink.graph, 0, &step_sz, &dev_s).unwrap();
            find_step(&plan_s, rule);
            find_step(&plan_s, reduce);
            let mut runner = open(plan_s, &settings).unwrap();
            runner.load(0, sink.weight.view()).unwrap();
            for (i, f, w) in [(0, &sink.f0, &sink.w0), (1, &sink.f1, &sink.w1)] {
                let v: Vec<_> = f.iter().map(Tensor::view).collect();
                let got = runner.run(&v).unwrap();
                assert_out(&format!("{rule} sink call {i}"), &got, w, 1.0e-2);
            }
        }

        let pins_f = Pins::all(F32_FORM).kept(FP8_FORM);
        let plan_f = lower(&g_fp8, 0, &step_sz, &dev(pins_f, Compute::Bf16)).unwrap();
        find_step(&plan_f, "fast_gqa256_attend");
        let got_f = open(plan_f, &settings).unwrap().run(&fp8_views).unwrap();
        assert_out("fp8 Q=131072", &got_f, &fp8_exp, 1.0e-2);
    }
}
