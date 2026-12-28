//! Verifies `sm_121` CUDA lowering for Nano and Flash step graphs.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Parts};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, own_rows, shard_mode};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{
    Cluster, Compute, Device, Pins, Platform, Recipe, Settings, Source, ZoneKind, lower,
};
use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper};
use tessera_parity::{sliced_k_head, sliced_k_rules};

fn entry_count(plan: &tessera_lower::Plan, want: &str) -> usize {
    plan.steps
        .iter()
        .filter(|s| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == want))
        .count()
}

fn check_cuda_plan(cfg: &Config, want_gdp: usize, want_dsa: usize, want_moe: usize, ranks: usize) {
    let g = stepper::<Moe>(cfg);
    let _ = tessera_graph::trim(&g, 0).expect("trim mistral5 stepper");
    let platform = Platform::preset("cuda", "sm_121").expect("sm_121 preset");
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(platform)
        .with(&recipe);
    // Both fuse a layer's three convolutions, SiLU and norms.
    let (few, many) = ("conv_silu_tri_cuda_bf16", "conv_walk_tri_cuda_bf16");
    for (rows, conv) in [(1u64, few), (16, few), (32, many)] {
        let sizes = [(Seqs, 1), (Rows, rows), (Context, 4096)];
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let count = |name: &str| plan.steps.iter().filter(|s| s.rule == name).count();
        assert_eq!(count("cuda_delta_hh"), want_gdp, "rows={rows}");
        let convs = plan.steps.iter().filter(|s| s.rule.starts_with("conv_"));
        let convs: Vec<_> = convs.map(|s| s.kernel.name()).collect();
        assert_eq!(convs, vec![conv; want_gdp], "rows={rows}");
        assert_eq!(count("cuda_ssm_gate_norm"), want_gdp, "rows={rows}");
        assert_eq!(count("fast_indexer"), want_dsa, "rows={rows}");
        assert_eq!(count("fast_top_k"), want_dsa, "rows={rows}");
        assert!(count("fast_gqa256_attend") >= want_dsa, "rows={rows}");
        assert_eq!(count("cuda_route"), want_moe, "rows={rows}");
    }
    let pf1 = lower(&g, 0, &[(Seqs, 1), (Rows, 256), (Context, 4096)], &dev).unwrap();
    assert_eq!(entry_count(&pf1, "cuda_delta_hh_wy_scan_v2"), want_gdp);
    assert_eq!(entry_count(&pf1, "cuda_delta_hh_wy_prep"), want_gdp);
    assert_eq!(entry_count(&pf1, "cuda_delta_hh_wy_v16_v2"), want_gdp);
    assert_eq!(entry_count(&pf1, "cuda_delta_hh_wy"), 0);
    let sh = shard_mode(&g, &Parts::even(ranks), &|_, _, _, _| true, MoeShard::Tp)
        .unwrap()
        .graph
        .wired(DType::F32);
    let coal = coalesce_moe_sums(&sh, ranks);
    let rdev = dev
        .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
        .ranked((0..ranks as u32).collect())
        .as_rank(0);
    let pf_tp = lower(&sh, 0, &[(Seqs, 1), (Rows, 256), (Context, 4096)], &rdev).unwrap();
    assert_eq!(entry_count(&pf_tp, "cuda_delta_hh_wy_v8_v2"), want_gdp);
    let sz = [(Seqs, 1), (Rows, 1), (Context, 4096)];
    let sums = |gr| {
        lower(gr, 0, &sz, &rdev)
            .unwrap()
            .steps
            .iter()
            .filter(|s| s.kernel.wire().is_some() && s.kernel.name() != "all_gather")
            .count()
    };
    // Mixers + 4 dense + 2 per MoE (latent + merged up_proj/shared).
    let want_sums = want_gdp + want_dsa + 4 + 2 * want_moe;
    assert_eq!(sums(&sh), want_sums, "ranks={ranks}");
    assert_eq!(sums(&coal), want_sums, "ranks={ranks}");
}

#[test]
fn sp_wide_residual_plan() {
    let g = stepper::<Moe>(&Config::flash(1, 4096));
    let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp)
        .unwrap()
        .graph
        .wired(DType::F32);
    let ow = own_rows(&sh).unwrap();
    let platform = Platform::preset("cuda", "sm_121").expect("sm_121 preset");
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let base = Device::guess(&Settings::default())
        .on(platform)
        .with(&recipe)
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1]);
    for rank in [0u32, 1] {
        let dev = base.clone().as_rank(rank);
        let plan = lower(&ow, 0, &[(Seqs, 1), (Rows, 2048), (Context, 4096)], &dev).unwrap();
        let by_rule = |r: &str| plan.steps.iter().filter(|s| s.rule == r).count();
        let by_name = |n: &str| plan.steps.iter().filter(|s| s.kernel.name() == n).count();
        assert_eq!(by_rule("cuda_wide_residual"), 93, "rank={rank}");
        assert_eq!(by_name("cuda_wide_write_read_norm"), 56, "rank={rank}");
        assert_eq!(by_name("cuda_wide_wr2_norm"), 36, "rank={rank}");
        assert_eq!(by_name("cuda_wide_read_norm"), 1, "rank={rank}");
        assert!(
            by_rule("view") <= 45,
            "rank={rank} views={}",
            by_rule("view")
        );
    }
}

#[test]
fn cuda_fast_paths() {
    check_cuda_plan(&Config::nano(1, 4096), 32, 8, 28, 2);
    check_cuda_plan(&Config::flash(1, 4096), 40, 12, 36, 4);
}

#[test]
fn sliced_k_shard() {
    let mut base = Config::mistral5_small();
    base.stack.ffn = 512;
    base.stack.taps = vec![mtp_tap_layer(&base)];
    sliced_k_head(&stepper::<Moe>(&base), base.stack.hidden as usize);
    sliced_k_rules();
}

#[test]
fn k6_wide_plan() {
    use tessera_lower::form::named;
    use tessera_models::mistral5::RotatedMoe;

    let g = stepper::<RotatedMoe>(&Config::flash(1, 4096));
    let k6 = named("trellis_k6_mul1_f16_rot").unwrap();
    let k2 = named("trellis_k2_mul1_f16").unwrap();
    let mx8 = named("mxfp8").unwrap();
    let mut pins = Pins::all(BF16_FORM)
        .pin("*.wq", mx8)
        .pin("*.wk", mx8)
        .pin("*.wv", mx8)
        .pin("*.wo", mx8)
        .pin("*.wo_gate", mx8)
        .pin("*.dense.w*", mx8)
        .pin("*.down_proj", mx8)
        .pin("*.up_proj", mx8)
        .pin("*shared.w*", k6)
        .pin("*experts.up", k2)
        .pin("*experts.down", k2)
        .pin("head", named("int4_g32").unwrap());
    (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    let sh = shard_mode(&g, &Parts::even(2), &pins.shares(&g), MoeShard::Tp)
        .unwrap()
        .graph
        .wired(DType::Fp8);
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").expect("sm_121 preset"))
        .with(&Recipe {
            pins,
            compute: Compute::Bf16,
            ..Recipe::default()
        })
        .zoned(Cluster::mesh(2, ZoneKind::Gpu))
        .ranked(vec![0, 1])
        .as_rank(0);
    let p_pf = lower(&sh, 0, &[(Seqs, 1), (Rows, 2048), (Context, 4096)], &dev).unwrap();
    let by_name =
        |p: &tessera_lower::Plan, n: &str| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    let wide_wr = |p: &tessera_lower::Plan| {
        by_name(p, "cuda_wide_write_read_norm") + by_name(p, "cuda_wide_wr2_norm")
    };
    assert_eq!(wide_wr(&p_pf), 92);
    assert_eq!(by_name(&p_pf, "cuda_wide_write"), 0);
    assert!(by_name(&p_pf, "mix") <= 36);
    assert_eq!(by_name(&p_pf, "trellis_prep_rms"), 0);
    assert_eq!(by_name(&p_pf, "trellis_prep_f16"), 36);
    assert_eq!(entry_count(&p_pf, "dtr_pre_m1f_16r"), 36);
    let p_dec = lower(&sh, 0, &[(Seqs, 1), (Rows, 1), (Context, 4096)], &dev).unwrap();
    assert_eq!(wide_wr(&p_dec), 92);
    assert_eq!(by_name(&p_dec, "trellis_prep_rms"), 0);
}

#[test]
fn indexer_bf16_scores() {
    let g = stepper::<Moe>(&Config::flash(1, 131_072));
    let sh = shard_mode(&g, &Parts::even(2), &|_, _, _, _| true, MoeShard::Tp)
        .unwrap()
        .graph
        .wired(DType::F32);
    let ow = own_rows(&sh).unwrap();
    tessera_parity::check_indexer_bf16(&sh, &ow);
}
