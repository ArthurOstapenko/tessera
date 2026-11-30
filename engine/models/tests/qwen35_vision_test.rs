use serde_json::json;
use tessera_graph::{Role, verify};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_models::keys::{Keys, Offered};
use tessera_models::qwen3_vl::{VisionConfig, vision_program};
use tessera_models::qwen35::{Config, mtp_tap_layer, small, stepper, stepper_host_embed};
use tessera_testkit::{Noise, weights};
use tessera_trace::Linear;

#[test]
fn qwen35_multimodal_parity() {
    let mut plain_cfg = small();
    plain_cfg.stack.max_context = 16;
    let plain = stepper(&plain_cfg);
    verify(&plain).expect("plain stepper verifies");

    let mut mm_cfg = plain_cfg.clone();
    mm_cfg.multimodal = true;
    let mm = stepper(&mm_cfg);
    verify(&mm).expect("multimodal stepper verifies");
    let roles: Vec<Role> = mm.entries[0].inputs.iter().map(|p| p.role).collect();
    assert_eq!(
        roles,
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Mrope,
            Role::Visual,
            Role::VisualMask,
        ]
    );

    let mut tapped_cfg = mm_cfg.clone();
    tapped_cfg.stack.taps = vec![mtp_tap_layer(&tapped_cfg)];
    let host_mm = stepper_host_embed(&tapped_cfg);
    verify(&host_mm).expect("tapped host-embed multimodal stepper verifies");
    let host_roles: Vec<Role> = host_mm.entries[0].inputs.iter().map(|p| p.role).collect();
    assert_eq!(
        host_roles,
        [
            Role::Tokens,
            Role::Positions,
            Role::Slots,
            Role::Ple,
            Role::Mrope,
            Role::Visual,
            Role::VisualMask,
        ]
    );

    let ws = weights(&mm, &mut Noise(19));
    let hidden = mm_cfg.stack.hidden as usize;
    let rows = 4usize;
    let toks = vec![1u32, 2, 3, 4];
    let pos: Vec<u32> = (0..rows as u32).collect();
    let slots = vec![0u32; rows];
    let mrope_1d: Vec<u32> = (0..rows as u32).flat_map(|p| [p, p, p]).collect();

    let mut store_plain = Store::default();
    let base = run_kept(
        &plain,
        &ws,
        &mut store_plain,
        0,
        &[
            Tensor::u32(vec![rows], toks.clone()),
            Tensor::u32(vec![rows], pos.clone()),
            Tensor::u32(vec![rows], slots.clone()),
        ],
    )
    .unwrap();

    let mut store_mm = Store::default();
    let same = run_kept(
        &mm,
        &ws,
        &mut store_mm,
        0,
        &[
            Tensor::u32(vec![rows], toks.clone()),
            Tensor::u32(vec![rows], pos.clone()),
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows, 3], mrope_1d.clone()),
            Tensor::f32(vec![rows, hidden], vec![0.0; rows * hidden]),
            Tensor::f32(vec![rows, 1], vec![1.0; rows]),
        ],
    )
    .unwrap();
    let base_f = base[1].floats().unwrap();
    let same_f = same[1].floats().unwrap();
    assert_eq!(base_f.len(), same_f.len());
    let max_diff = base_f
        .iter()
        .zip(same_f)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "text-only multimodal parity diff {max_diff}"
    );

    let mut vis = vec![0.0f32; rows * hidden];
    vis[hidden..2 * hidden].fill(1.25);
    let mask = vec![1.0f32, 0.0, 1.0, 1.0];
    let mut store_vis = Store::default();
    let with_vis = run_kept(
        &mm,
        &ws,
        &mut store_vis,
        0,
        &[
            Tensor::u32(vec![rows], toks.clone()),
            Tensor::u32(vec![rows], pos.clone()),
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows, 3], mrope_1d.clone()),
            Tensor::f32(vec![rows, hidden], vis.clone()),
            Tensor::f32(vec![rows, 1], mask.clone()),
        ],
    )
    .unwrap();
    assert_ne!(with_vis[1].floats().unwrap(), same_f);

    let mut alt_toks = toks.clone();
    alt_toks[1] = 17;
    let mut store_alt = Store::default();
    let with_alt = run_kept(
        &mm,
        &ws,
        &mut store_alt,
        0,
        &[
            Tensor::u32(vec![rows], alt_toks),
            Tensor::u32(vec![rows], pos.clone()),
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows, 3], mrope_1d),
            Tensor::f32(vec![rows, hidden], vis.clone()),
            Tensor::f32(vec![rows, 1], mask.clone()),
        ],
    )
    .unwrap();
    assert_eq!(with_vis[1].floats().unwrap(), with_alt[1].floats().unwrap());

    let mrope_3d = vec![0u32, 0, 0, 1, 1, 2, 1, 2, 1, 3, 3, 3];
    let mut store_3d = Store::default();
    let with_3d = run_kept(
        &mm,
        &ws,
        &mut store_3d,
        0,
        &[
            Tensor::u32(vec![rows], toks),
            Tensor::u32(vec![rows], pos),
            Tensor::u32(vec![rows], slots),
            Tensor::u32(vec![rows, 3], mrope_3d),
            Tensor::f32(vec![rows, hidden], vis),
            Tensor::f32(vec![rows, 1], mask),
        ],
    )
    .unwrap();
    assert_ne!(with_3d[1].floats().unwrap(), with_vis[1].floats().unwrap());
}

#[test]
fn qwen35_vision_config() {
    let raw = json!({
        "model_type": "qwen3_5",
        "image_token_id": 248056,
        "text_config": {
            "vocab_size": 248320,
            "hidden_size": 5120,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "intermediate_size": 17408,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": false,
            "attn_output_gate": true,
            "output_gate_type": "swish",
            "rope_scaling": null,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "rope_type": "default"
            }
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 5120,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    });
    let offered = [Offered::parse("config.json", &raw.to_string()).unwrap()];
    let mut keys = Keys::new(&offered);
    let cfg = Config::read(&mut keys, 4, 262_144);
    assert_eq!(cfg.rotary, 64);
    assert_eq!(cfg.mrope_section, [11, 11, 10]);
    assert!(cfg.mrope_interleaved);
    assert!(!cfg.multimodal);

    let vcfg = VisionConfig::read(&mut keys, 4096).expect("vision config parsed");
    assert_eq!(vcfg.depth, 27);
    assert_eq!(vcfg.hidden, 1152);
    assert_eq!(vcfg.intermediate, 4304);
    assert_eq!(vcfg.heads, 16);
    assert_eq!(vcfg.out_hidden, 5120);
    assert_eq!(vcfg.pos_grid(), 48);
    assert!(vcfg.deepstack_indexes.is_empty());

    let mut tiny = tessera_models::qwen3_vl::Config::small().vision;
    tiny.deepstack_indexes.clear();
    let g = vision_program::<Linear>(&tiny);
    verify(&g).expect("qwen35 vision tower verifies");
    assert_eq!(g.entries[0].outputs.len(), 1);
}
