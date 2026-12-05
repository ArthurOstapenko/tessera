//! Flux2, BFL and Kohya overlay key mapping.

use crate::merge::SliceOp;

fn kohya_stem(stem: &str) -> Option<String> {
    let rest = stem.strip_prefix("lora_unet_")?;
    if let Some(tail) = rest.strip_prefix("double_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "img_attn_qkv" => "img_attn.qkv",
            "img_attn_proj" => "img_attn.proj",
            "txt_attn_qkv" => "txt_attn.qkv",
            "txt_attn_proj" => "txt_attn.proj",
            "img_mlp_0" => "img_mlp.0",
            "img_mlp_2" => "img_mlp.2",
            "txt_mlp_0" => "txt_mlp.0",
            "txt_mlp_2" => "txt_mlp.2",
            "img_attn_norm_query_norm" => "img_attn.norm.query_norm",
            "img_attn_norm_key_norm" => "img_attn.norm.key_norm",
            "txt_attn_norm_query_norm" => "txt_attn.norm.query_norm",
            "txt_attn_norm_key_norm" => "txt_attn.norm.key_norm",
            _ => return None,
        };
        return Some(format!("double_blocks.{idx}.{mapped}"));
    }
    if let Some(tail) = rest.strip_prefix("single_blocks_") {
        let (idx, field) = tail.split_once('_')?;
        let mapped = match field {
            "linear1" => "linear1",
            "linear2" => "linear2",
            "norm_query_norm" => "norm.query_norm",
            "norm_key_norm" => "norm.key_norm",
            _ => return None,
        };
        return Some(format!("single_blocks.{idx}.{mapped}"));
    }
    let top = match rest {
        "img_in" => "img_in",
        "txt_in" => "txt_in",
        "time_in_in_layer" => "time_in.in_layer",
        "time_in_out_layer" => "time_in.out_layer",
        "final_layer_linear" => "final_layer.linear",
        "final_layer_adaLN_modulation_1" => "final_layer.adaLN_modulation.1",
        "single_stream_modulation_lin" => "single_stream_modulation.lin",
        "double_stream_modulation_img_lin" => "double_stream_modulation_img.lin",
        "double_stream_modulation_txt_lin" => "double_stream_modulation_txt.lin",
        _ => return None,
    };
    Some(top.into())
}

/// Maps one overlay stem to Flux2 or direct checkpoint targets.
pub fn flux2_targets(raw: &str) -> Vec<(String, SliceOp)> {
    let owned = kohya_stem(raw);
    let stem = owned.as_deref().unwrap_or(raw);
    if let Some(rest) = stem.strip_prefix("sformer_blocks.") {
        return vec![(format!("transformer_blocks.{rest}.weight"), SliceOp::Full)];
    }
    if let Some(rest) = stem.strip_prefix("double_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("transformer_blocks.{idx}");
        return match field {
            "img_attn.qkv" => vec![
                (format!("{p}.attn.to_q.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.to_k.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.to_v.weight"), SliceOp::Third(2)),
            ],
            "txt_attn.qkv" => vec![
                (format!("{p}.attn.add_q_proj.weight"), SliceOp::Third(0)),
                (format!("{p}.attn.add_k_proj.weight"), SliceOp::Third(1)),
                (format!("{p}.attn.add_v_proj.weight"), SliceOp::Third(2)),
            ],
            "img_attn.proj" => vec![(format!("{p}.attn.to_out.0.weight"), SliceOp::Full)],
            "txt_attn.proj" => vec![(format!("{p}.attn.to_add_out.weight"), SliceOp::Full)],
            "img_attn.norm.query_norm" => vec![(format!("{p}.attn.norm_q.weight"), SliceOp::Full)],
            "img_attn.norm.key_norm" => vec![(format!("{p}.attn.norm_k.weight"), SliceOp::Full)],
            "txt_attn.norm.query_norm" => {
                vec![(format!("{p}.attn.norm_added_q.weight"), SliceOp::Full)]
            }
            "txt_attn.norm.key_norm" => {
                vec![(format!("{p}.attn.norm_added_k.weight"), SliceOp::Full)]
            }
            "img_mlp.0" => vec![(format!("{p}.ff.linear_in.weight"), SliceOp::Full)],
            "img_mlp.2" => vec![(format!("{p}.ff.linear_out.weight"), SliceOp::Full)],
            "txt_mlp.0" => vec![(format!("{p}.ff_context.linear_in.weight"), SliceOp::Full)],
            "txt_mlp.2" => vec![(format!("{p}.ff_context.linear_out.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        };
    }
    if let Some(rest) = stem.strip_prefix("single_blocks.")
        && let Some((idx, field)) = rest.split_once('.')
    {
        let p = format!("single_transformer_blocks.{idx}.attn");
        return match field {
            "linear1" => vec![(format!("{p}.to_qkv_mlp_proj.weight"), SliceOp::Full)],
            "linear2" => vec![(format!("{p}.to_out.weight"), SliceOp::Full)],
            "norm.query_norm" => vec![(format!("{p}.norm_q.weight"), SliceOp::Full)],
            "norm.key_norm" => vec![(format!("{p}.norm_k.weight"), SliceOp::Full)],
            _ => vec![(format!("{stem}.weight"), SliceOp::Full)],
        };
    }
    let mapped = match stem {
        "img_in" => ("x_embedder.weight", SliceOp::Full),
        "txt_in" => ("context_embedder.weight", SliceOp::Full),
        "time_in.in_layer" => (
            "time_guidance_embed.timestep_embedder.linear_1.weight",
            SliceOp::Full,
        ),
        "time_in.out_layer" => (
            "time_guidance_embed.timestep_embedder.linear_2.weight",
            SliceOp::Full,
        ),
        "double_stream_modulation_img.lin" => {
            ("double_stream_modulation_img.linear.weight", SliceOp::Full)
        }
        "double_stream_modulation_txt.lin" => {
            ("double_stream_modulation_txt.linear.weight", SliceOp::Full)
        }
        "single_stream_modulation.lin" => ("single_stream_modulation.linear.weight", SliceOp::Full),
        "final_layer.linear" => ("proj_out.weight", SliceOp::Full),
        "final_layer.adaLN_modulation.1" => ("norm_out.linear.weight", SliceOp::SwapHalves),
        _ if stem.ends_with(".bias") => return vec![(stem.to_string(), SliceOp::Full)],
        _ => return vec![(format!("{stem}.weight"), SliceOp::Full)],
    };
    vec![(mapped.0.into(), mapped.1)]
}
