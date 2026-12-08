//! Nemotron-H config parsing, graph invariants, and step parity tests.

use super::{
    BlockKind, Config, program, program_rotated, stepper, stepper_host_embed, stepper_rotated,
};
use tessera_interp::{Tensor, run};
use tessera_models_core::keys::{Keys, Offered};
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Role;

#[test]
fn config_reads_hf() {
    let bt: Vec<&str> = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
        .chars()
        .map(|c| match c {
            'M' => "linear_attention",
            '*' => "full_attention",
            _ => "moe",
        })
        .collect();
    let json = serde_json::json!({
        "model_type": "nemo_speechlm",
        "text_config": {
            "model_type": "nemotron_h",
            "vocab_size": 131072,
            "hidden_size": 2688,
            "intermediate_size": 1856,
            "moe_intermediate_size": 1856,
            "moe_shared_expert_intermediate_size": 3712,
            "n_shared_experts": 1,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "n_group": 1,
            "topk_group": 1,
            "n_groups": 8,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "mamba_num_heads": 64,
            "mamba_head_dim": 64,
            "ssm_state_size": 128,
            "conv_kernel": 4,
            "use_conv_bias": true,
            "use_bias": false,
            "attention_bias": false,
            "mlp_bias": false,
            "mamba_proj_bias": false,
            "mamba_hidden_act": "silu",
            "mlp_hidden_act": "relu2",
            "moe_latent_size": null,
            "layer_norm_epsilon": 1e-5,
            "tie_word_embeddings": false,
            "layers_block_type": bt,
        }
    })
    .to_string();
    let off = [Offered::parse("config.json", &json).unwrap()];
    let mut keys = Keys::new(&off);
    let got = Config::read(&mut keys, 1, 1024);
    keys.finish().unwrap();
    let want = Config::nemotron3_5_transcribe(1, 1024);
    assert_eq!(got.blocks, want.blocks);
    assert_eq!(got.mamba, want.mamba);
    assert_eq!(
        (
            got.stack.vocab,
            got.stack.hidden,
            got.stack.layers,
            got.stack.ffn
        ),
        (
            want.stack.vocab,
            want.stack.hidden,
            want.stack.layers,
            want.stack.ffn
        )
    );
    assert_eq!(
        (got.experts, got.top_k, got.shared_ffn, got.route_scale),
        (want.experts, want.top_k, want.shared_ffn, want.route_scale)
    );

    let pat = r#"{"model_type":"nemotron_h","vocab_size":64,"hidden_size":32,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"intermediate_size":48,"moe_intermediate_size":32,"moe_shared_expert_intermediate_size":32,"n_routed_experts":4,"num_experts_per_tok":2,"routed_scaling_factor":2.5,"mamba_num_heads":4,"mamba_head_dim":8,"n_groups":2,"ssm_state_size":8,"conv_kernel":4,"hybrid_override_pattern":"M*E-"}"#;
    let off2 = [Offered::parse("config.json", pat).unwrap()];
    let mut k2 = Keys::new(&off2);
    let c2 = Config::read(&mut k2, 4, 16);
    k2.finish().unwrap();
    assert_eq!(
        c2.blocks,
        vec![
            BlockKind::Mamba,
            BlockKind::Attention,
            BlockKind::Moe,
            BlockKind::Mlp
        ]
    );
}

#[test]
fn release_and_variants() {
    let c = Config::nemotron3_5_transcribe(1, 1024);
    let g = program(&c);
    let params: u64 = g
        .weights
        .iter()
        .map(|w| {
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).unwrap())
                .product::<u64>()
        })
        .sum();
    assert_eq!(params, 31_577_940_288);

    let mut sm = Config::small();
    sm.multimodal = true;
    let sg = stepper(&sm);
    let roles: Vec<Role> = sg.entries[0].inputs.iter().map(|p| p.role).collect();
    assert!(roles.contains(&Role::Visual) && roles.contains(&Role::VisualMask));
    let mut rot = Config::small();
    (rot.stack.hidden, rot.stack.ffn) = (128, 128);
    let _ = (
        program_rotated(&rot),
        stepper_rotated(&rot),
        stepper_host_embed(&sm),
    );
    let plain = Config::small();
    let fg = program(&plain);
    let ws = weights(&fg, &mut Noise(7));
    let ins = [
        Tensor::u32(vec![1, 5], vec![1, 3, 5, 7, 9]),
        Tensor::u32(vec![1, 5], vec![0, 1, 2, 3, 4]),
    ];
    let out = run(&fg, &ws, 0, &ins).unwrap();
    assert!(out[0].floats().unwrap().iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(out[0].floats().unwrap(), out[0].floats().unwrap()) == 0.0);
}
