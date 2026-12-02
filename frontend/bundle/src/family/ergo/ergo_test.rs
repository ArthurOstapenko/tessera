use super::{ErgoOffer, parse_config, rules};
use crate::names::resolve;
use std::collections::HashMap;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::block;
use tessera_engine::ergo::{Config, program, stepper};
use tessera_engine::storage::Form;

struct MemOffer {
    slices: Vec<Slice>,
    floats: HashMap<String, Vec<f32>>,
    packed: HashMap<String, Vec<u8>>,
}

impl Offer for MemOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        self.floats
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        self.packed
            .get(name)
            .cloned()
            .ok_or_else(|| CpError::Missing(name.into()))
    }
}

fn sl(name: impl Into<String>, shape: Vec<usize>, stored: Stored) -> Slice {
    Slice {
        name: name.into(),
        shape,
        stored,
    }
}

fn mock_official(c: &Config, expert_stored: Stored) -> MemOffer {
    let (v, h, q, kv) = (
        c.stack.vocab as usize,
        c.stack.hidden as usize,
        (c.stack.heads * c.stack.head_dim) as usize,
        (c.kv_heads * c.stack.head_dim) as usize,
    );
    let (hd, df, sf, ef, e) = (
        c.stack.head_dim as usize,
        c.dense_ffn as usize,
        c.shared_ffn as usize,
        c.stack.ffn as usize,
        c.experts as usize,
    );
    let mut slices = vec![
        sl("tok_embeddings.weight", vec![v, h], Stored::F32),
        sl("norm.weight", vec![h], Stored::F32),
        sl("output.weight", vec![v, h], Stored::BF16),
    ];
    let mut floats = HashMap::new();
    let mut packed = HashMap::new();
    let qkv_vals: Vec<f32> = (0..(q + 2 * kv) * h).map(|i| i as f32).collect();
    let router_vals: Vec<f32> = (0..h * e).map(|i| i as f32).collect();
    let up_vals: Vec<f32> = (0..e * h * ef).map(|i| i as f32).collect();
    for l in 0..c.stack.layers as usize {
        let p = format!("layers.{l}");
        let wqkv = format!("{p}.attention.wqkv.weight");
        if l == 0 {
            floats.insert(wqkv.clone(), qkv_vals.clone());
            packed.insert(wqkv.clone(), tessera_engine::storage::Bf16.pack(&qkv_vals));
        }
        slices.extend([
            sl(format!("{p}.attention_norm.weight"), vec![h], Stored::F32),
            sl(wqkv, vec![q + 2 * kv, h], Stored::BF16),
            sl(
                format!("{p}.attention.q_norm.weight"),
                vec![hd],
                Stored::F32,
            ),
            sl(
                format!("{p}.attention.k_norm.weight"),
                vec![hd],
                Stored::F32,
            ),
            sl(format!("{p}.attention.wo.weight"), vec![h, q], Stored::BF16),
            sl(
                format!("{p}.post_attention_norm.weight"),
                vec![h],
                Stored::F32,
            ),
            sl(
                format!("{p}.post_attention_residual.scale"),
                vec![h],
                Stored::F32,
            ),
            sl(format!("{p}.ffn_norm.weight"), vec![h], Stored::F32),
            sl(format!("{p}.post_ffn_norm.weight"), vec![h], Stored::F32),
            sl(format!("{p}.post_ffn_residual.scale"), vec![h], Stored::F32),
        ]);
        if (l as u64) < c.dense_layers {
            slices.extend([
                sl(
                    format!("{p}.feed_forward.up.weight"),
                    vec![df, h],
                    Stored::BF16,
                ),
                sl(
                    format!("{p}.feed_forward.down.weight"),
                    vec![h, df],
                    Stored::BF16,
                ),
            ]);
        } else {
            let quant = !matches!(expert_stored.name(), "bf16" | "f32" | "f16");
            let (up_shape, down_shape) = if quant {
                (vec![e, ef, h], vec![e, h, ef])
            } else {
                (vec![e, h, ef], vec![e, ef, h])
            };
            let up_name = format!("{p}.feed_forward.up_proj.weight");
            let down_name = format!("{p}.feed_forward.down_proj.weight");
            let gk = format!("{p}.feed_forward.gate_kernel");
            if l == 1 {
                floats.insert(gk.clone(), router_vals.clone());
                packed.insert(gk.clone(), tessera_engine::storage::Bf16.pack(&router_vals));
                if !quant {
                    floats.insert(up_name.clone(), up_vals.clone());
                    packed.insert(
                        up_name.clone(),
                        tessera_engine::storage::Bf16.pack(&up_vals),
                    );
                }
            }
            slices.extend([
                sl(gk, vec![h, e], Stored::BF16),
                sl(
                    format!("{p}.feed_forward.router_bias"),
                    vec![e],
                    Stored::F32,
                ),
                sl(up_name, up_shape, expert_stored),
                sl(down_name, down_shape, expert_stored),
                sl(
                    format!("{p}.feed_forward.expert_output_norm.scale"),
                    vec![e, h],
                    Stored::F32,
                ),
                sl(
                    format!("{p}.feed_forward.shared_up_proj"),
                    vec![h, sf],
                    Stored::BF16,
                ),
                sl(
                    format!("{p}.feed_forward.shared_down_proj"),
                    vec![sf, h],
                    Stored::BF16,
                ),
                sl(
                    format!("{p}.feed_forward.shared_expert_output_norm.scale"),
                    vec![h],
                    Stored::F32,
                ),
            ]);
        }
    }
    MemOffer {
        slices,
        floats,
        packed,
    }
}

#[test]
fn release_config_parses() {
    let json = r#"{
        "architectures": ["ErgoForCausalLM"],
        "first_dense_intermediate_size": 32768,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": null,
        "head_dim": 128,
        "hidden_size": 8192,
        "intermediate_size": 4096,
        "local_attention_window": 512,
        "model_type": "ergo",
        "moe_expert_output_rms_norm": true,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 64,
        "num_dense_blocks": 1,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 64,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 8192,
        "tie_word_embeddings": false,
        "vocab_size": 262144
    }"#;
    let c = parse_config(json, [1, 1024]).unwrap();
    assert_eq!(c.stack.layers, 64);
    assert_eq!(c.dense_layers, 1);
    assert_eq!(c.window, 512);
    assert_eq!(c.full_layers.iter().filter(|&&f| f).count(), 16);
    assert!(c.full_layers[3] && !c.full_layers[0] && c.full_layers[63]);
}

#[test]
fn offer_resolves_and_transforms() {
    let mut c = Config::ergo_small();
    c.stack.ffn = 32;
    for stored in [
        Stored::BF16,
        Stored::Form(&block::MXFP4),
        Stored::Form(&block::MXFP8),
    ] {
        let offer = ErgoOffer::new(Box::new(mock_official(&c, stored)), &c);
        let slices = offer.slices();
        let r = rules(&c, &slices);
        let g = program(&c);
        let claims = resolve(&g, &slices, &[&r]).unwrap();
        assert_eq!(claims.len(), g.weights.len());
        let sg = stepper(&c);
        assert_eq!(
            resolve(&sg, &slices, &[&r]).unwrap().len(),
            sg.weights.len()
        );
        if stored == Stored::BF16 {
            let (h, e, ef) = (
                c.stack.hidden as usize,
                c.experts as usize,
                c.stack.ffn as usize,
            );
            let q = offer.floats("layers.0.attention.wq.weight").unwrap();
            let k = offer.floats("layers.0.attention.wk.weight").unwrap();
            assert_eq!(q[0], 0.0);
            assert_eq!(
                k[0],
                (c.stack.heads * c.stack.head_dim * c.stack.hidden) as f32
            );
            let gk = offer.floats("layers.1.feed_forward.gate_kernel").unwrap();
            assert_eq!(gk[1], e as f32);
            let up = offer
                .floats("layers.1.feed_forward.up_proj.weight")
                .unwrap();
            assert_eq!(up[1], ef as f32);
            let row1 = offer
                .packed_rows("layers.1.feed_forward.up_proj.weight", (1, 1))
                .unwrap();
            assert_eq!(row1.len(), ef * h * 2);
        }
    }
}
