//! Unit tests for `SplitQkvOffer` virtual slicing and bounds checks.

use super::{SplitQkvOffer, parse_config, ple_table, prefix_of, rules_for, split_ngram_parts};
use tessera_bundle_core::Overrides;
use tessera_bundle_core::arch::mlp_shared_layers;
use tessera_bundle_core::arch::{Ask, spot};
use tessera_bundle_core::testing::{St, slice};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::dflash::{self, MixAsk, TargetSpec};
use tessera_engine::form::BF16_FORM;
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::qwen4_exp::{Config, Ple};
use tessera_engine::qwen35::Mixing::{Full, Linear};
use tessera_engine::storage::Form;
use tessera_engine::{PleRowFormat, block};

const FUSED: &str = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
const Q: &str = "model.language_model.layers.0.linear_attn.in_proj_q.weight";
const K: &str = "model.language_model.layers.0.linear_attn.in_proj_k.weight";
const V: &str = "model.language_model.layers.0.linear_attn.in_proj_v.weight";

struct StubOffer {
    slices: Vec<Slice>,
    bytes: Vec<u8>,
    floats: Vec<f32>,
    rows_err: Option<String>,
}

impl Offer for StubOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, CpError> {
        assert_eq!(name, FUSED);
        Ok(self.floats.clone())
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, CpError> {
        assert_eq!(name, FUSED);
        Ok(self.bytes.clone())
    }
    fn packed_rows(&self, name: &str, _: (usize, usize)) -> Result<Vec<u8>, CpError> {
        if let Some(msg) = &self.rows_err {
            return Err(CpError::Format(msg.clone()));
        }
        Err(CpError::DType(format!("{name} cannot be read in rows")))
    }
    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        (name == "experts").then(|| vec![2, 3])
    }
}

fn stub_offer(
    form: &'static dyn Form,
    vals: Vec<f32>,
    bytes: Vec<u8>,
    rows_err: Option<&str>,
) -> Box<dyn Offer> {
    let stub = StubOffer {
        slices: vec![slice(FUSED, [4, 16], Stored::Form(form))],
        bytes,
        floats: vals,
        rows_err: rows_err.map(Into::into),
    };
    SplitQkvOffer::wrap_sizes(Box::new(stub), 1, 2)
}

#[test]
fn nvfp4_fallback_slices() {
    let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.125).collect();
    let packed = block::NVFP4.pack(&vals);
    assert_eq!(packed.len(), 40);
    let exp = block::NVFP4.unpack_all(&packed);
    let off = stub_offer(&block::NVFP4, vals, packed, None);
    let (qb, kb, vb) = (
        off.packed(Q).unwrap(),
        off.packed(K).unwrap(),
        off.packed(V).unwrap(),
    );
    assert_eq!((qb.len(), kb.len(), vb.len()), (13, 13, 22));
    assert_eq!(block::NVFP4.unpack_all(&qb), exp[0..16]);
    assert_eq!(block::NVFP4.unpack_all(&kb), exp[16..32]);
    assert_eq!(block::NVFP4.unpack_all(&vb), exp[32..64]);
    let (v0, v1) = (
        off.packed_share(V, (0, 1)).unwrap(),
        off.packed_rows(V, (1, 1)).unwrap(),
    );
    assert_eq!((v0.len(), v1.len()), (13, 13));
    assert_eq!(block::NVFP4.unpack_all(&v0), exp[32..48]);
    assert_eq!(block::NVFP4.unpack_all(&v1), exp[48..64]);
    // Non-DType errors from inner.packed_rows must propagate.
    let err_off = stub_offer(&block::NVFP4, Vec::new(), Vec::new(), Some("corrupt shard"));
    assert!(matches!(err_off.packed(Q), Err(CpError::Format(_))));
}

#[test]
fn axis_and_axes() {
    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let offer = stub_offer(BF16_FORM, vals.clone(), BF16_FORM.pack(&vals), None);
    assert_eq!(offer.packed_axis(Q, 0, (0, 1)).unwrap().len(), 32);
    assert_eq!(offer.packed_axis(Q, 1, (0, 8)).unwrap().len(), 32);
    assert_eq!(offer.packed_axes(Q, (0, 1), (1, 0, 8)).unwrap().len(), 32);
    let v_axes = offer.packed_axes(V, (0, 1), (1, 0, 8)).unwrap();
    assert_eq!((v_axes.len(), v_axes), (64, offer.packed(V).unwrap()));
}

#[test]
fn rejects_oob_slices() {
    let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let off = stub_offer(BF16_FORM, vals.clone(), BF16_FORM.pack(&vals), None);
    for res in [
        off.packed_rows(Q, (0, 3)),
        off.packed_share(Q, (1, 1)),
        off.packed_axis(Q, 0, (0, 2)),
        off.packed_rows(Q, (usize::MAX, 1)),
    ] {
        assert!(matches!(res, Err(CpError::Format(_))));
    }
    let short = stub_offer(&block::NVFP4, vec![0.0; 10], vec![0u8; 8], None);
    assert!(matches!(short.floats(V), Err(CpError::Format(_))));
    assert!(matches!(short.packed(Q), Err(CpError::Format(_))));
}

#[test]
fn multimodal_config_and_vision() {
    let vl_json = r#"{"model_type":"qwen4","image_token_id":248056,"text_config":{"vocab_size":248320,"hidden_size":5120,"num_hidden_layers":4,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"intermediate_size":17408,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":false,"mlp_bias":false,"output_gate_type":"sigmoid","hc_count":4,"hc_lowrank":640,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000.0}},"vision_config":{"deepstack_visual_indexes":[],"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"out_hidden_size":5120,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}"#;
    let parsed = parse_config(vl_json, [1, 2048]).unwrap();
    assert_eq!(parsed.mrope_section, [11, 11, 10]);
    assert!(parsed.mrope_interleaved && !parsed.multimodal && parsed.qsa.is_some());
    let sc_json = vl_json.replace(
        r#""rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"#,
        r#""rope_scaling":{"mrope_interleaved":false,"mrope_section":[12,10,10]},"rope_parameters":{"#,
    );
    let sc = parse_config(&sc_json, [1, 2048]).unwrap();
    assert_eq!(
        (sc.mrope_section, sc.mrope_interleaved),
        ([12, 10, 10], false)
    );
    let arch = spot(vl_json).unwrap();
    assert_eq!(arch.name, "qwen4_exp");
    let vis_fn = arch.vision.expect("qwen4_exp registers vision hook");
    let dir = tessera_testkit::Scratch::new("qwen4-vis");
    St::default()
        .zeros("model.visual.patch_embed.proj.weight", "F32", &[1])
        .write(&dir.join("model.safetensors"));
    let ov = Overrides::default();
    let ask = Ask::plain(&dir, [1, 2048], &ov, vl_json);
    let vis = vis_fn(&ask).unwrap().expect("qwen4 vision detected");
    assert_eq!(
        (vis.kind, vis.pos_grid, vis.image_token),
        ("qwen35", 48, 248_056)
    );
    assert!(tessera_bundle_core::family::has_vision(&dir, vl_json, None, &ov).unwrap());
}

#[test]
fn sharded_ple_tables() {
    let ple_cfg = Ple {
        layers: vec![1],
        dim: 8,
        window: 4,
        dilation: 3,
        heads: 2,
        seed: 42,
        ngram_vocab_size_base: 7,
    };
    let base = "model.language_model.layers.1.ple.ple_embedding";
    let bases = [base, "model.layers.1.ple.ple_embedding"];
    for (json, want) in [
        (r#"{"text_config":{"split_ngram_parts":3}}"#, Some(3)),
        (r#"{"split_ngram_parts":2}"#, Some(2)),
        (r#"{}"#, None),
    ] {
        assert_eq!(split_ngram_parts(json).unwrap(), want);
    }
    assert!(split_ngram_parts(r#"{"split_ngram_parts":0}"#).is_err());

    let dir = tessera_testkit::Scratch::new("qwen4-ple");
    let (pa, pb) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    let s = |i| format!("{base}.ngram_embedding.shard_{i}.weight");
    let (s0, s1, s2) = (s(0), s(1), s(2));

    // Out-of-order multi-file BF16 shards sort numerically and check split_ngram_parts.
    St::default().zeros(&s2, "BF16", &[3, 4]).write(&pa);
    St::default()
        .zeros(&s1, "BF16", &[2, 4])
        .zeros(&s0, "BF16", &[4, 4])
        .write(&pb);
    let mut opened = None;
    let (sh, fmt, dim) = ple_table(&dir, &mut opened, 1, &ple_cfg, bases, Some(3)).unwrap();
    assert_eq!((fmt, dim, sh.len()), (PleRowFormat::Bf16, 4, 3));
    assert_eq!((sh[0].rows, sh[1].rows, sh[2].rows), (4, 2, 3));
    assert_eq!((&sh[0].path, &sh[1].path, &sh[2].path), (&pb, &pb, &pa));
    assert!(ple_table(&dir, &mut opened, 1, &ple_cfg, bases, Some(4)).is_err());
    let _ = std::fs::remove_file(&pb);

    // FP8 parent scale sets uniform PleRowFormat::Fp8 across shards.
    let psc = format!("{base}.ngram_embedding.weight_scale");
    St::default()
        .zeros(&s1, "F8_E4M3", &[2, 4])
        .zeros(&s0, "F8_E4M3", &[3, 4])
        .f32(&psc, &[1], &[0.5])
        .write(&pa);
    let (sh, fmt, _) = ple_table(&dir, &mut None, 1, &ple_cfg, bases, Some(2)).unwrap();
    assert_eq!(
        (fmt, sh[0].fp8_scale, sh[1].fp8_scale),
        (PleRowFormat::Fp8(0.5), None, None)
    );

    // FP8 falls back to per-shard scales when parent is absent.
    let sc0 = format!("{base}.ngram_embedding.shard_0.weight_scale");
    let sc1 = format!("{base}.ngram_embedding.shard_1.weight_scale_inv");
    St::default()
        .zeros(&s0, "F8_E4M3", &[2, 4])
        .zeros(&s1, "F8_E4M3", &[2, 4])
        .f32(&sc0, &[1], &[0.25])
        .f32(&sc1, &[], &[0.75])
        .write(&pa);
    let (sh, fmt, _) = ple_table(&dir, &mut None, 1, &ple_cfg, bases, Some(2)).unwrap();
    assert_eq!(
        (fmt, sh[0].fp8_scale, sh[1].fp8_scale),
        (PleRowFormat::Fp8(0.25), Some(0.25), Some(0.75))
    );

    // Non-contiguous shard indices fail loudly.
    St::default()
        .zeros(&s0, "BF16", &[2, 4])
        .zeros(&s2, "BF16", &[2, 4])
        .write(&pa);
    assert!(ple_table(&dir, &mut None, 1, &ple_cfg, bases, None).is_err());
}

#[test]
fn probes_shared_experts() {
    let sl = |n: &str| slice(n, [4, 4], Stored::BF16);
    let mut cfg = Config::tiny();
    (cfg.stack.layers, cfg.layers) = (2, vec![Linear, Full]);
    // Layer 0 BF16 singular, layer 1 EXLR8 plural.
    let mm = vec![
        sl("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"),
        sl("model.language_model.layers.1.mlp.shared_experts.gate_proj.weight"),
    ];
    let lm = prefix_of(&mm);
    let rules = rules_for(&cfg, true, lm, &mlp_shared_layers(&mm, lm));
    for (dst, tail) in [
        (
            "layers.0.moe.shared.gate",
            "layers.0.mlp.shared_expert.gate_proj",
        ),
        (
            "layers.0.moe.shared.scale",
            "layers.0.mlp.shared_expert_gate",
        ),
        (
            "layers.1.moe.shared.gate",
            "layers.1.mlp.shared_experts.gate_proj",
        ),
        (
            "layers.1.moe.shared.up",
            "layers.1.mlp.shared_experts.up_proj",
        ),
        (
            "layers.1.moe.shared.down",
            "layers.1.mlp.shared_experts.down_proj",
        ),
        (
            "layers.1.moe.shared.scale",
            "layers.1.mlp.shared_expert_gate",
        ),
    ] {
        assert_eq!(
            &rules.iter().find(|(k, _)| k == dst).unwrap().1,
            &format!("{lm}.{tail}")
        );
    }
    let plain = vec![sl("model.layers.0.mlp.shared_experts.up_proj.weight")];
    let plm = prefix_of(&plain);
    let pr = rules_for(&cfg, true, plm, &mlp_shared_layers(&plain, plm));
    let down = "model.layers.0.mlp.shared_experts.down_proj";
    assert!(
        pr.iter()
            .any(|(k, v)| k == "layers.0.moe.shared.down" && v == down)
    );
}

#[test]
fn forwards_mixed_widths() {
    let offer = stub_offer(&block::NVFP4, vec![], vec![], None);
    assert_eq!(offer.mixed_widths("experts"), Some(vec![2, 3]));
}

const DRAFT: &str = r#"{"hidden_size":64,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"num_hidden_layers":1,"rms_norm_eps":1e-6,"rope_theta":1e6,"num_target_layers":null,"dflash_config":{"mask_token_id":9,"target_layer_ids":[1,IDS]}TOP}"#;
const SG: &str = r#","specforge_artifact":{"format":"sglang"}"#;
const NAMED: &str = r#","feature_source":"post_next_hc_mix""#;
const TARGET: TargetSpec = TargetSpec {
    vocab: 256,
    hidden: 64,
    layers: 40,
    tied: false,
};
/// DFlash config for `ids` and `top`, or `None` on misfit.
fn draft(ids: &str, top: &str) -> Option<dflash::Config> {
    let offer = Offered::parse("c", &DRAFT.replace("IDS", ids).replace("TOP", top)).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let cfg = dflash::Config::read(&mut keys, &TARGET, 1, 64);
    keys.finish().ok().map(|_| cfg)
}
/// Settled tap ids, or `None` for a refused ask.
fn settled(ids: &str, top: &str, mixes: bool, veto: &str) -> Option<Vec<u64>> {
    let mut cfg = draft(ids, top).unwrap();
    cfg.kfly_tap_ffn = (veto == "kfly").then_some(8);
    let ok = cfg.settle_taps(40, mixes, veto == "meld").is_ok();
    ok.then(|| cfg.tap_layers())
}

#[test]
fn dflash_next_mix() {
    assert_eq!(settled("5", "", true, ""), Some(vec![2, 6]));
    assert_eq!(settled("5", SG, true, ""), Some(vec![3002, 3006]));
    assert_eq!(settled("5", NAMED, true, "meld"), Some(vec![3002, 3006]));
    assert_eq!(settled("5", SG, true, "meld"), Some(vec![2, 6]));
    assert_eq!(settled("5", SG, true, "kfly"), Some(vec![2, 6]));
    assert_eq!(settled("5", NAMED, true, "kfly"), Some(vec![3002, 3006]));
    assert!(settled("5", NAMED, false, "").is_none() && settled("40", SG, true, "").is_none());
    assert_eq!(settled("40", SG, false, ""), Some(vec![2, 41]));
    let ask = |top| draft("5", top).unwrap().mix_ask;
    assert_eq!(ask(SG), MixAsk::Sglang);
    assert_eq!(ask(r#","feature_source":"pre""#), MixAsk::No);
    assert_eq!(ask(r#","specforge_artifact":{"format":1}"#), MixAsk::No);
}
