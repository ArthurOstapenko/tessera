use super::mla::{host_embed, validate_vision_slices, vision_rules};
use crate::names::resolve;
use crate::names_test::{St, slice};
use tessera_checkpoint::{Slice, Stored};
use tessera_engine::glm53_vision::{Config as VisionConfig, vision_program};
use tessera_engine::mla::Config as MlaConfig;
use tessera_engine::{Linear, PleStore};

fn released_slices(out_hidden: usize) -> Vec<Slice> {
    let s = |name: String, shape: Vec<usize>| slice(name, shape, Stored::F32);
    let top: [(&str, Vec<usize>); 12] = [
        ("patch_embed.proj.weight", vec![1024, 3, 2, 14, 14]),
        ("patch_embed.proj.bias", vec![1024]),
        ("post_layernorm.weight", vec![1024]),
        ("downsample.weight", vec![4096, 1024, 2, 2]),
        ("downsample.bias", vec![4096]),
        ("merger.proj.weight", vec![4096, 4096]),
        ("merger.post_projection_norm.weight", vec![4096]),
        ("merger.post_projection_norm.bias", vec![4096]),
        ("merger.gate_proj.weight", vec![10_240, 4096]),
        ("merger.up_proj.weight", vec![10_240, 4096]),
        ("merger.down_proj.weight", vec![out_hidden, 10_240]),
        ("row_break_embed", vec![1, out_hidden]),
    ];
    let mut out: Vec<Slice> = top
        .into_iter()
        .map(|(k, sh)| s(format!("model.visual.{k}"), sh))
        .collect();
    for l in 0..24 {
        for (name, shape) in [
            ("norm1.weight", vec![1024]),
            ("attn.qkv.weight", vec![3072, 1024]),
            ("attn.qkv.bias", vec![3072]),
            ("attn.q_norm.weight", vec![64]),
            ("attn.k_norm.weight", vec![64]),
            ("attn.proj.weight", vec![1024, 1024]),
            ("attn.proj.bias", vec![1024]),
            ("norm2.weight", vec![1024]),
            ("mlp.gate_proj.weight", vec![4096, 1024]),
            ("mlp.gate_proj.bias", vec![4096]),
            ("mlp.up_proj.weight", vec![4096, 1024]),
            ("mlp.up_proj.bias", vec![4096]),
            ("mlp.down_proj.weight", vec![1024, 4096]),
            ("mlp.down_proj.bias", vec![1024]),
        ] {
            out.push(s(format!("model.visual.blocks.{l}.{name}"), shape));
        }
    }
    out
}

#[test]
fn glm53_vision_rules_resolve() {
    let slices = released_slices(6144);
    assert_eq!(slices.len(), 348);
    validate_vision_slices(&slices).unwrap();
    assert!(validate_vision_slices(&released_slices(4096)).is_err());
    assert!(validate_vision_slices(&slices[..347]).is_err());

    let cfg = VisionConfig::glm53(64);
    let claims = resolve(
        &vision_program::<Linear>(&cfg),
        &slices,
        &[&vision_rules(cfg.depth)],
    )
    .unwrap();
    assert_eq!(claims.len(), 347);
    assert!(
        !claims
            .iter()
            .any(|c| c.name == "model.visual.row_break_embed")
    );
}

#[test]
fn mla_host_embed_table() {
    let mut cfg = MlaConfig::deepseek_small();
    (cfg.stack.vocab, cfg.stack.hidden) = (4, 8);
    let dir = tessera_testkit::Scratch::new("mla-emb");
    St::default()
        .f32(
            "model.language_model.embed_tokens.weight",
            &[4, 8],
            &[1.0; 32],
        )
        .f32("model.embed_tokens.weight", &[4, 8], &[2.0; 32])
        .write(&dir.join("model.safetensors"));
    let ple = host_embed(&dir, None, &[], &cfg).unwrap().unwrap();
    assert_eq!(
        PleStore::open(ple)
            .unwrap()
            .fill_tokens(&[0], 1)
            .unwrap()
            .floats()
            .unwrap(),
        &[2.0f32; 8]
    );
    cfg.stack.vocab = 5;
    assert!(host_embed(&dir, None, &[], &cfg).unwrap().is_none());
}
