//! Unit tests for preserving BF16 KV on drafter recipes.

use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_engine::{Compute, DimName, Dtype, Pins, Recipe, Settings, Site, keep_bf16_kept};
use tessera_engine_hooks::{resolve_activations, resolve_engine, resolve_for};
use tessera_lower::{Device, Platform};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_rules as _;
use tessera_run::testing::host;
use tessera_trace::Norm;

#[test]
fn keep_bf16_kept_guards() {
    let mut recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![
            Dtype::parse("@kept=fp8").unwrap(),
            Dtype::parse("*@kept=int4").unwrap(),
        ],
        ..Recipe::default()
    };
    recipe.settle();
    assert_eq!(recipe.pins.kept.name(), FP8_FORM.name());
    keep_bf16_kept(&mut recipe);
    assert_eq!(recipe.pins.kept.name(), BF16_FORM.name());
    assert!(
        recipe
            .pins
            .spots
            .iter()
            .all(|s| s.kept.is_none_or(|f| f.name() == BF16_FORM.name()))
    );

    let mut f32_recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![Dtype::parse("@kept=f32").unwrap()],
        ..Recipe::default()
    };
    f32_recipe.settle();
    keep_bf16_kept(&mut f32_recipe);
    assert_eq!(f32_recipe.pins.kept.name(), F32_FORM.name());
}

#[test]
fn native_activations_cost() {
    let mut cfg = Config::qwen3_small();
    cfg.stack = tessera_models::shared::Stack::sized(
        [cfg.stack.vocab, 2048, 1, 16, 128, 2048],
        cfg.stack.max_seqs,
        cfg.stack.max_context,
    );
    cfg.kv_heads = 4;
    let g = stepper::<Norm, Swiglu>(&cfg);
    let base = Pins::all(BF16_FORM)
        .pin("*norm*", F32_FORM)
        .kept(BF16_FORM)
        .native_activations();
    let decode = [
        (DimName::Seqs, 1),
        (DimName::Rows, 1),
        (DimName::Context, 256),
    ];
    let prefill = [
        (DimName::Seqs, 1),
        (DimName::Rows, 64),
        (DimName::Context, 256),
    ];
    let probes: [&[(DimName, u64)]; 2] = [&decode, &prefill];

    for (backend, arch, want) in [
        ("cuda", "sm_121", "bf16"),
        ("cuda", "sm_75", "f32"),
        ("rocm", "gfx1151", "f32"),
        ("intel", "0xe223", "f32"),
        ("metal", "applegpu_g15s", "f32"),
    ] {
        let plat = Platform::preset(backend, arch).unwrap();
        let dev = Device::stored(plat, &Settings::default())
            .unwrap()
            .pinned(base.clone());
        let resolved = resolve_for(&dev, &g, 0, &probes).unwrap();
        assert_eq!(resolved.pins.activations.name(), want, "{backend} {arch}");
        assert!(!resolved.pins.is_native());
        if want == "bf16" {
            assert_eq!(resolved.compute, Compute::Bf16);
            for site in [Site::Residual, Site::Router, Site::Logits, Site::Softmax] {
                assert_eq!(resolved.pins.site_form(site).map(|f| f.name()), Some("f32"));
            }
        }
    }

    let cpu = Device::guess(&host()).pinned(base.clone());
    let cpu_res = resolve_activations(&cpu, &g, 0, &decode).unwrap();
    assert_eq!(cpu_res.pins.activations.name(), "f32");

    let mut exact = Recipe {
        pins: base,
        dtype: vec![Dtype::parse(":operand=f32").unwrap()],
        ..Default::default()
    };
    exact.settle();
    let gb10 = Device::stored(
        Platform::preset("cuda", "sm_121").unwrap(),
        &Settings::default(),
    )
    .unwrap()
    .with(&exact);
    assert_eq!(
        resolve_for(&gb10, &g, 0, &probes).unwrap().compute,
        Compute::Exact
    );

    // Sparse MoE with :operand=bf16 resolves bf16 via scaled prefill.
    let mut mla_cfg = tessera_models::mla::Config::deepseek_v3(1, 4096);
    mla_cfg.stack.layers = 2;
    mla_cfg.dense_layers = 1;
    let mla_g = tessera_models::mla::stepper::<tessera_models::mla::Moe>(&mla_cfg);
    let mut op_bf16 = Recipe {
        pins: Pins::all(BF16_FORM)
            .pin("*norm*", F32_FORM)
            .kept(BF16_FORM)
            .native_activations(),
        dtype: vec![Dtype::parse(":operand=bf16").unwrap()],
        kept: tessera_engine::Engine::paged_layout(),
        ..Default::default()
    };
    op_bf16.settle();
    let moe_dev = Device::stored(
        Platform::preset("cuda", "sm_121").unwrap(),
        &Settings::default(),
    )
    .unwrap()
    .with(&op_bf16);
    let moe_decode = [
        (DimName::Seqs, 1),
        (DimName::Rows, 1),
        (DimName::Context, 2048),
    ];
    let moe_res = resolve_engine(&moe_dev, &mla_g, 0, &moe_decode).unwrap();
    assert_eq!(moe_res.pins.activations.name(), "bf16");
    assert_eq!(moe_res.compute, Compute::Bf16);
}
