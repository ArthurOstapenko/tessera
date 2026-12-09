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
