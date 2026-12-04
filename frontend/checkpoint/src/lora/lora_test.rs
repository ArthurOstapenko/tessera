use crate::lora::{LoraOffer, LoraSpec};
use crate::st_write::{StTensor, as_le_bytes, write_file};
use crate::{File, Offer};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use tessera_engine::Bf16;

fn save_f32(path: &Path, meta: BTreeMap<String, String>, items: &[(&str, &[usize], &[f32])]) {
    let raw: Vec<_> = items.iter().map(|(_, _, d)| as_le_bytes(d)).collect();
    let tensors: Vec<_> = items
        .iter()
        .zip(&raw)
        .map(|((name, shape, _), bytes)| StTensor {
            name,
            dtype: "F32",
            shape: shape.to_vec(),
            data: bytes,
        })
        .collect();
    write_file(path, &meta, &tensors).unwrap();
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
    out
}

fn base_file() -> Box<dyn Offer> {
    let path = tessera_testkit::scratch("flux2_lora_base.safetensors");
    let ones4 = as_le_bytes(&[1.0f32; 4]);
    let norm = as_le_bytes(&[1.0f32, 2.0]);
    let zeros8 = as_le_bytes(&[0.0f32; 8]);
    let bf16_ten = bf16_bytes(&[1.0; 10]);
    let tensors = [
        StTensor {
            name: "transformer_blocks.0.attn.to_q.weight",
            dtype: "F32",
            shape: vec![2, 2],
            data: &ones4,
        },
        StTensor {
            name: "transformer_blocks.0.attn.to_k.weight",
            dtype: "F32",
            shape: vec![2, 2],
            data: &ones4,
        },
        StTensor {
            name: "transformer_blocks.0.attn.to_v.weight",
            dtype: "F32",
            shape: vec![2, 2],
            data: &ones4,
        },
        StTensor {
            name: "transformer_blocks.0.attn.norm_q.weight",
            dtype: "F32",
            shape: vec![2],
            data: &norm,
        },
        StTensor {
            name: "norm_out.linear.weight",
            dtype: "F32",
            shape: vec![4, 2],
            data: &zeros8,
        },
        StTensor {
            name: "single_transformer_blocks.0.attn.to_out.weight",
            dtype: "BF16",
            shape: vec![5, 2],
            data: &bf16_ten,
        },
        StTensor {
            name: "proj_out.weight",
            dtype: "BF16",
            shape: vec![5, 2],
            data: &bf16_ten,
        },
    ];
    write_file(&path, &BTreeMap::new(), &tensors).unwrap();
    Box::new(File::open(&path).unwrap())
}

#[test]
fn merges_flux2_loras() {
    assert_eq!(LoraSpec::parse("a.safetensors:0.5").unwrap().scale, 0.5);
    assert!(LoraSpec::parse("a.safetensors:NaN").is_err());

    let p1 = tessera_testkit::scratch("flux2_lora_bfl.safetensors");
    save_f32(
        &p1,
        BTreeMap::new(),
        &[
            (
                "diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight",
                &[1, 2],
                &[1.0, 2.0],
            ),
            (
                "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight",
                &[6, 1],
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ),
            (
                "diffusion_model.double_blocks.0.img_attn.norm.query_norm.diff",
                &[2],
                &[0.5, -0.5],
            ),
            (
                "diffusion_model.final_layer.adaLN_modulation.1.lora_A.weight",
                &[1, 2],
                &[1.0, 1.0],
            ),
            (
                "diffusion_model.final_layer.adaLN_modulation.1.lora_B.weight",
                &[4, 1],
                &[10.0, 20.0, 30.0, 40.0],
            ),
        ],
    );
    let p2 = tessera_testkit::scratch("flux2_lora_meta.safetensors");
    let mut meta = BTreeMap::new();
    meta.insert(
        "lora_adapter_metadata".into(),
        json!({"transformer.lora_alpha": 1.0}).to_string(),
    );
    save_f32(
        &p2,
        meta,
        &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[2, 2],
                &[1.0, 0.0, 0.0, 1.0],
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
                &[2, 2],
                &[2.0, 0.0, 0.0, 2.0],
            ),
            (
                "lora_unet_single_blocks_0_linear2.lora_down.weight",
                &[1, 2],
                &[1.0, 1.0],
            ),
            (
                "lora_unet_single_blocks_0_linear2.lora_up.weight",
                &[5, 1],
                &[2.0; 5],
            ),
            ("lora_unet_single_blocks_0_linear2.alpha", &[], &[0.5]),
        ],
    );

    let specs = [
        LoraSpec {
            path: p1,
            scale: 1.0,
        },
        LoraSpec {
            path: p2,
            scale: 0.5,
        },
    ];
    let merged = LoraOffer::open(base_file(), &specs).unwrap();
    // Q combines base, BFL split QKV, and metadata alpha LoRA.
    assert_eq!(
        merged
            .floats("transformer_blocks.0.attn.to_q.weight")
            .unwrap(),
        vec![2.5, 3.0, 3.0, 5.5]
    );
    assert_eq!(
        merged
            .floats("transformer_blocks.0.attn.to_k.weight")
            .unwrap(),
        vec![4.0, 7.0, 5.0, 9.0]
    );
    assert_eq!(
        merged
            .floats("transformer_blocks.0.attn.to_v.weight")
            .unwrap(),
        vec![6.0, 11.0, 7.0, 13.0]
    );
    assert_eq!(
        merged
            .floats("transformer_blocks.0.attn.norm_q.weight")
            .unwrap(),
        vec![1.5, 1.5]
    );
    // SwapHalves swaps shift and scale halves on norm_out.
    assert_eq!(
        merged.floats("norm_out.linear.weight").unwrap(),
        vec![30.0, 30.0, 40.0, 40.0, 10.0, 10.0, 20.0, 20.0]
    );
    // BF16 single block merges in place and clears filed().
    assert!(
        merged
            .filed("single_transformer_blocks.0.attn.to_out.weight")
            .is_none()
    );
    assert!(merged.filed("proj_out.weight").is_some());
    assert_eq!(
        merged
            .packed("single_transformer_blocks.0.attn.to_out.weight")
            .unwrap(),
        bf16_bytes(&[1.5; 10])
    );

    let bad = tessera_testkit::scratch("flux2_lora_bad.safetensors");
    save_f32(
        &bad,
        BTreeMap::new(),
        &[(
            "transformer.transformer_blocks.0.attn.to_q.dora_scale",
            &[2],
            &[1.0, 1.0],
        )],
    );
    assert!(
        LoraOffer::open(
            base_file(),
            &[LoraSpec {
                path: bad,
                scale: 1.0
            }]
        )
        .is_err()
    );
}
