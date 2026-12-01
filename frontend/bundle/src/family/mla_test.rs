use super::mla::{host_embed, validate_vision_slices, vision_rules};
use crate::names::resolve;
use tessera_checkpoint::{Slice, Stored};
use tessera_engine::glm53_vision::{Config as VisionConfig, vision_program};
use tessera_engine::mla::Config as MlaConfig;
use tessera_engine::{Linear, PleStore};

fn released_slices(out_hidden: usize) -> Vec<Slice> {
    let s = |name: String, shape: Vec<usize>| Slice {
        name,
        shape,
        stored: Stored::F32,
    };
    let mut out = vec![
        s(
            "model.visual.patch_embed.proj.weight".into(),
            vec![1024, 3, 2, 14, 14],
        ),
        s("model.visual.patch_embed.proj.bias".into(), vec![1024]),
        s("model.visual.post_layernorm.weight".into(), vec![1024]),
        s(
            "model.visual.downsample.weight".into(),
            vec![4096, 1024, 2, 2],
        ),
        s("model.visual.downsample.bias".into(), vec![4096]),
        s("model.visual.merger.proj.weight".into(), vec![4096, 4096]),
        s(
            "model.visual.merger.post_projection_norm.weight".into(),
            vec![4096],
        ),
        s(
            "model.visual.merger.post_projection_norm.bias".into(),
            vec![4096],
        ),
        s(
            "model.visual.merger.gate_proj.weight".into(),
            vec![10_240, 4096],
        ),
        s(
            "model.visual.merger.up_proj.weight".into(),
            vec![10_240, 4096],
        ),
        s(
            "model.visual.merger.down_proj.weight".into(),
            vec![out_hidden, 10_240],
        ),
        s("model.visual.row_break_embed".into(), vec![1, out_hidden]),
    ];
    for l in 0..24 {
        let p = format!("model.visual.blocks.{l}");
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
            out.push(s(format!("{p}.{name}"), shape));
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
    let graph = vision_program::<Linear>(&cfg);
    let rules = vision_rules(cfg.depth);
    let claims = resolve(&graph, &slices, &[&rules]).unwrap();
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
    let n = 4 * 8;
    let b1: Vec<u8> = vec![1.0f32; n]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b2: Vec<u8> = vec![2.0f32; n]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let hdr = format!(
        r#"{{"model.language_model.embed_tokens.weight":{{"dtype":"F32","shape":[4,8],"data_offsets":[0,{s}]}},"model.embed_tokens.weight":{{"dtype":"F32","shape":[4,8],"data_offsets":[{s},{e}]}}}}"#,
        s = b1.len(),
        e = b1.len() + b2.len()
    );
    let mut raw = (hdr.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(hdr.as_bytes());
    raw.extend_from_slice(&b1);
    raw.extend_from_slice(&b2);
    let dir = tessera_testkit::scratch(&format!("{}-mla-emb", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), raw).unwrap();
    let ple = host_embed(&dir, None, &[], &cfg).unwrap().unwrap();
    let mut store = PleStore::open(ple).unwrap();
    let row = store.fill_tokens(&[0], 1).unwrap();
    assert_eq!(row.floats().unwrap(), &[2.0f32; 8]);
    cfg.stack.vocab = 5;
    assert!(host_embed(&dir, None, &[], &cfg).unwrap().is_none());
}
