use super::*;
use std::collections::HashSet;
use tessera_bundle_core::pins;
use tessera_checkpoint::{Error as CpError, Stored};
use tessera_engine::drama3::{Config, tts_stepper, tts_stepper_rotated};
use tessera_engine::shared::PlainExperts;

struct Mem(Vec<Slice>);

impl Offer for Mem {
    fn slices(&self) -> Vec<Slice> {
        self.0.clone()
    }
    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        Err(CpError::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        Err(CpError::Missing(name.into()))
    }
}

fn push(out: &mut Vec<Slice>, prefix: &str, table: &str) {
    for entry in table.split_whitespace() {
        let (tail, dims) = entry.split_once(':').unwrap();
        let name = if prefix.is_empty() {
            tail.into()
        } else {
            format!("{prefix}.{tail}")
        };
        let shape = dims.split(',').map(|n| n.parse().unwrap()).collect();
        out.push(Slice {
            name,
            shape,
            stored: Stored::F32,
        });
    }
}

fn small_offer(head: usize) -> Box<dyn Offer> {
    let mut out = Vec::new();
    push(
        &mut out,
        "",
        &format!(
            "model.language_model.embed_tokens.weight:64,128 model.language_model.norm.weight:128 lm_head.weight:{head},128"
        ),
    );
    let common = "input_layernorm.weight:128 post_attention_layernorm.weight:128 mlp.gate.weight:4,128 mlp.shared_expert_gate.weight:1,128 mlp.shared_experts.gate_proj.weight:128,128 mlp.shared_experts.up_proj.weight:128,128 mlp.shared_experts.down_proj.weight:128,128 mlp.experts.signs_in:128 mlp.experts.signs_out:128";
    let lin = "in_proj_qkv.weight:64,128 in_proj_z.weight:32,128 in_proj_a.weight:4,128 in_proj_b.weight:4,128 conv1d.weight:64,1,4 dt_bias:4 A_log:4 norm.weight:8 out_proj.weight:128,32";
    let full = "q_proj.weight:128,128 k_proj.weight:32,128 v_proj.weight:32,128 q_norm.weight:16 k_norm.weight:16 o_proj.weight:128,64";
    for i in 0..2 {
        let p = format!("model.language_model.layers.{i}");
        push(&mut out, &p, common);
        for n in ["gate", "up", "down"] {
            push(
                &mut out,
                &format!("{p}.mlp.experts.{n}"),
                "weight:4,128,128 su:4,128 sv:4,128",
            );
        }
        if i == 0 {
            push(&mut out, &format!("{p}.linear_attn"), lin);
        } else {
            push(&mut out, &format!("{p}.self_attn"), full);
        }
    }
    SplitQkvOffer::wrap_sizes(Box::new(Mem(out)), 16, 32)
}

#[test]
fn config_and_rules_resolve() {
    let json = r#"{"architectures":["FishOmniModel"],"model_type":"fish_omni","eos_token_id":248046,"pad_token_id":248044,"audio_pad_token_id":248076,"semantic_start_token_id":248099,"semantic_end_token_id":252194,"text_config":{"model_type":"fish_omni_text","vocab_size":252288,"hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,"norm_topk_prob":true,"rms_norm_eps":1e-6,"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_value_head_dim":128,"rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":10000000.0,"rope_type":"default"},"layernorm_zero_centered_gamma":true,"attn_output_gate":true,"use_qk_norm":true,"rotary_interleaved":false,"shared_expert_gate":true,"hidden_act":"silu","tie_word_embeddings":false},"audio_decoder_config":{"decoder_type":"codebook_mtp_shared","dim":2048,"intermediate_size":6144,"n_head":16,"n_local_heads":2,"head_dim":256,"rotary_percent":0.25,"rope_base":10000000.0,"norm_eps":1e-6,"vocab_size":4096,"num_codebooks":10,"shared_enrichment_layers":4,"vq_backbone_codebooks":1,"attention_output_gate":true,"layernorm_zero_centered_gamma":true,"rotary_interleaved":true}}"#;
    let cfg = parse_config(json, [8, 4096]).unwrap();
    assert_eq!(
        (cfg.stack.layers, cfg.rotary, cfg.special.main_head_rows()),
        (40, 64, 4112)
    );
    assert_eq!((cfg.tower.shared_layers, cfg.tower.residual_layers), (4, 9));

    let mut small = Config::small();
    (small.stack.hidden, small.stack.ffn, small.shared_ffn) = (128, 128, 128);
    let shared: HashSet<usize> = (0..2).collect();
    let rules = rules_for(&small, true, "model.language_model", &shared, false);
    pins(&program_rotated(&small), &*small_offer(64), 2, &[&rules]).unwrap();
    let tts_rules = rules_for(&small, true, "model.language_model", &shared, true);
    let rows = small.special.main_head_rows() as usize;
    pins(
        &tts_stepper_rotated(&small),
        &*small_offer(rows),
        2,
        &[&tts_rules],
    )
    .unwrap();
    assert_eq!(tts_stepper::<PlainExperts>(&small).entries.len(), 2);
}
