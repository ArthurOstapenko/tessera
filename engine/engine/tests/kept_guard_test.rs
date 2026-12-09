//! Unit tests for preserving BF16 KV on drafter recipes.

use tessera_engine::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_engine::{Dtype, Pins, Recipe, keep_bf16_kept};
use tessera_rules as _;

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
fn split_kept_multi_step() {
    use std::collections::HashSet;
    use tessera_engine::drama3::{Config, tower_stepper, tts_stepper};
    use tessera_engine::shared::PlainExperts;
    use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
    use tessera_lower::{Device, lower};

    let cfg = Config::small();
    let dev = Device::default();
    let sizes = [(Seqs, 2), (Rows, 1), (Context, 16), (Segments, 1)];

    // Single-step graph packs kept tensors into one arena.
    let single = lower(&tts_stepper::<PlainExperts>(&cfg), 0, &sizes, &dev).unwrap();
    let single_bufs: HashSet<u32> = single.kept.iter().map(|(_, s)| s.buffer).collect();
    assert!(single.kept.len() > 1);
    assert_eq!(single_bufs.len(), 1);

    // Multi-step graph gives each kept tensor its own buffer.
    let tower = tower_stepper(&cfg.tower, 2, 16);
    for entry in [0, 1] {
        let plan = lower(&tower, entry, &sizes, &dev).unwrap();
        let bufs: HashSet<u32> = plan.kept.iter().map(|(_, s)| s.buffer).collect();
        assert!(plan.kept.len() > 1);
        assert_eq!(bufs.len(), plan.kept.len());
        assert!(plan.kept.iter().all(|(_, s)| s.offset == 0));
    }
}

#[test]
fn vision_native_exact() {
    use tessera_engine::nemotron_parse::{Config, MERGED, VisionConfig, vision_program};
    use tessera_engine::{Compute, Linear, Site};
    use tessera_engine_hooks::resolve_activations;
    use tessera_gpukit::Platform;
    use tessera_lower::{Device, lower};

    let vcfg = VisionConfig {
        depth: 2,
        ..Config::nemotron_parse_vision(3200)
    };
    let g = vision_program::<Linear>(&vcfg);
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM)
            .native_activations()
            .site(Site::Residual, BF16_FORM),
        dtype: vec![Dtype::new(":operand", "f32").unwrap()],
        ..Recipe::default()
    };
    recipe.settle();
    let probe = [(MERGED, vcfg.max_merged)];

    for (be, arch, kernel) in [
        ("cuda", "sm_121", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ] {
        let dev = Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe);
        let resolved = resolve_activations(&dev, &g, 0, &probe).unwrap();
        assert_eq!(
            resolved.pins.activations.name(),
            BF16_FORM.name(),
            "{be} {arch}"
        );
        assert_eq!(resolved.compute, Compute::Exact, "{be} {arch}");
        assert_eq!(
            resolved.pins.site_form(Site::Residual).map(|f| f.name()),
            Some(BF16_FORM.name()),
            "{be} {arch}"
        );
        let plan = lower(&g, 0, &probe, &resolved).unwrap();
        let packed: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.kernel.name() == kernel)
            .collect();
        assert_eq!(packed.len(), vcfg.depth as usize, "{be} {arch}");
        for s in packed {
            assert_eq!(s.reads[0], s.reads[1], "{be} {arch}");
            assert_eq!(s.reads[1], s.reads[2], "{be} {arch}");
        }
    }

    for (be, arch) in [("cuda", "sm_75"), ("metal", "applegpu_g15s")] {
        let dev = Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe);
        let got = resolve_activations(&dev, &g, 0, &probe).unwrap();
        assert_eq!(got.pins.activations.name(), F32_FORM.name(), "{be} {arch}");
        assert!(got.pins.site_form(Site::Residual).is_none(), "{be} {arch}");
    }
    let host = Device::default().with(&recipe);
    let got_host = resolve_activations(&host, &g, 0, &probe).unwrap();
    assert_eq!(got_host.pins.activations.name(), F32_FORM.name());
    assert!(got_host.pins.site_form(Site::Residual).is_none());
}
