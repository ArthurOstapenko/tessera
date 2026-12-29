use super::runner::{Drama3Runner, tower_rules};
use super::sample::FrameSampling;
use super::sliced::{ArcOffer, SlicedHeadOffer};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::pins;
use tessera_bundle_core::testing::{ScaledOffer, slice};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Settings;
use tessera_engine::drama3::{Config, tower_stepper};
use tessera_tokenize::hf::Hf;

type Read<T> = Result<T, CpError>;

fn le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(super) struct Mem(pub(super) Vec<(Slice, Vec<f32>)>);

impl Offer for Mem {
    fn slices(&self) -> Vec<Slice> {
        self.0.iter().map(|(s, _)| s.clone()).collect()
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let hit = self.0.iter().find(|(s, _)| s.name == name);
        hit.filter(|(_, v)| !v.is_empty())
            .map(|(_, v)| v.clone())
            .ok_or_else(|| CpError::Missing(name.into()))
    }
    fn float_rows(&self, name: &str, (first, count): (usize, usize)) -> Read<Vec<f32>> {
        let hit = self.0.iter().find(|(s, _)| s.name == name);
        let (s, v) = hit.ok_or_else(|| CpError::Missing(name.into()))?;
        let cols: usize = s.shape[1..].iter().product();
        Ok(v[first * cols..(first + count) * cols].to_vec())
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        Ok(le_bytes(&self.floats(name)?))
    }
    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        Ok(le_bytes(&self.float_rows(name, rows)?))
    }
}

pub(super) fn push(out: &mut Vec<(Slice, Vec<f32>)>, prefix: &str, table: &str, seed: &mut u64) {
    for entry in table.split_whitespace() {
        let (tail, dims) = entry.split_once(':').unwrap();
        let name = if prefix.is_empty() {
            tail.into()
        } else {
            format!("{prefix}.{tail}")
        };
        let shape: Vec<usize> = dims.split(',').map(|n| n.parse().unwrap()).collect();
        let len: usize = shape.iter().product();
        let vals: Vec<f32> = (0..len)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.1
            })
            .collect();
        out.push((slice(name, shape, Stored::F32), vals));
    }
}

fn tiny_offer() -> Arc<dyn Offer> {
    Arc::new(tiny_checkpoint())
}

fn tiny_checkpoint() -> Mem {
    let (h, f, v, e) = (32, 8, 64, 4);
    let mut seed = 17u64;
    let mut out = Vec::new();
    let top = format!(
        "model.language_model.embed_tokens.weight:{v},{h} model.language_model.norm.weight:{h} lm_head.weight:{v},{h} audio_decoder.codebook_embeddings.weight:48,{h}"
    );
    push(&mut out, "", &top, &mut seed);
    let common = format!(
        "input_layernorm.weight:{h} post_attention_layernorm.weight:{h} mlp.gate.weight:{e},{h} mlp.shared_expert_gate.weight:1,{h} mlp.shared_experts.gate_proj.weight:{f},{h} mlp.shared_experts.up_proj.weight:{f},{h} mlp.shared_experts.down_proj.weight:{h},{f}"
    );
    let lin = format!(
        "in_proj_qkv.weight:64,{h} in_proj_z.weight:32,{h} in_proj_a.weight:4,{h} in_proj_b.weight:4,{h} conv1d.weight:64,1,4 dt_bias:4 A_log:4 norm.weight:8 out_proj.weight:{h},32"
    );
    let full = format!(
        "q_proj.weight:128,{h} k_proj.weight:32,{h} v_proj.weight:32,{h} q_norm.weight:16 k_norm.weight:16 o_proj.weight:{h},64"
    );
    let ex = format!("gate_proj.weight:{f},{h} up_proj.weight:{f},{h} down_proj.weight:{h},{f}");
    for i in 0..2 {
        let p = format!("model.language_model.layers.{i}");
        push(&mut out, &p, &common, &mut seed);
        for exp in 0..e {
            push(&mut out, &format!("{p}.mlp.experts.{exp}"), &ex, &mut seed);
        }
        let (sub, spec) = if i == 0 {
            ("linear_attn", lin.as_str())
        } else {
            ("self_attn", full.as_str())
        };
        push(&mut out, &format!("{p}.{sub}"), spec, &mut seed);
    }
    let tw = format!(
        "enorm.weight:{h} hnorm.weight:{h} eh_proj.weight:{h},64 transformer_layer.attention_norm.weight:{h} transformer_layer.attention.wqkv.weight:192,{h} transformer_layer.attention.q_norm.weight:16 transformer_layer.attention.k_norm.weight:16 transformer_layer.attention.wo.weight:{h},64 transformer_layer.ffn_norm.weight:{h} transformer_layer.feed_forward.w1.weight:64,{h} transformer_layer.feed_forward.w2.weight:{h},64 transformer_layer.feed_forward.w3.weight:64,{h} final_layernorm.weight:{h}"
    );
    let shared = format!("semantic_embedding.weight:16,{h} {tw}");
    let at = "audio_decoder_mtp_shared.layers.0";
    push(&mut out, at, &shared, &mut seed);
    let residual = format!("codebook_embedding.weight:16,{h} {tw}");
    for r in 0..2 {
        let at = format!("audio_decoder_mtp.layers.{r}");
        push(&mut out, &at, &residual, &mut seed);
        let head = format!("audio_decoder_mtp.heads.{r}.weight:16,{h}");
        push(&mut out, "", &head, &mut seed);
    }
    Mem(out)
}

type Made = Result<Drama3Runner, Box<dyn Error + Send + Sync>>;

fn runner(cfg: &Config, offer: &Arc<dyn Offer>, ctx: usize) -> Made {
    let json = r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
    let (tok, s) = (Hf::from_json(json.as_bytes()).unwrap(), Settings::default());
    Drama3Runner::from_parts(cfg.clone(), tok, Arc::clone(offer), 2, ctx, &s)
}

fn sampling(seed: u64) -> FrameSampling {
    FrameSampling {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 8,
        repetition_penalty: 1.0,
        seed,
    }
}

#[test]
fn sparse_expert_sizing() {
    let mut checkpoint = tiny_checkpoint();
    for (slice, data) in &mut checkpoint.0 {
        if slice.name.contains(".mlp.experts.") {
            data.clear();
        }
    }
    let offer: Arc<dyn Offer> = Arc::new(checkpoint);
    let open = || runner(&Config::small(), &offer, 16);
    let guard = tessera_engine::sizer::sizing();
    let _runner = open().unwrap();
    let sized = guard.sized();
    assert!(sized.weights > 0 && sized.largest > 0);
    drop(guard);
    assert!(open().is_err());
}

#[test]
fn sliced_head_pins() {
    let vals: Vec<f32> = (0..8).flat_map(|r| [r as f32, r as f32 + 0.5]).collect();
    let head = slice("lm_head.weight", [8, 2], Stored::F32);
    let inner = Box::new(Mem(vec![(head, vals)]));
    let wrapped = SlicedHeadOffer::wrap(inner, "lm_head.weight", &[1, 4, 5], 4).unwrap();
    assert_eq!(wrapped.slices()[0].shape, [4, 2]);
    let got = wrapped.floats("lm_head.weight").unwrap();
    assert_eq!(got, [1.0, 1.5, 4.0, 4.5, 5.0, 5.5, 0.0, 0.0]);
    assert_eq!(wrapped.packed("lm_head.weight").unwrap(), le_bytes(&got));

    let cfg = Config::small();
    let offer = tiny_offer();
    let heads = vec![
        ("audio_decoder_mtp.heads.0.weight".into(), 16),
        ("audio_decoder_mtp.heads.1.weight".into(), 16),
    ];
    let tw_offer = SlicedHeadOffer::wrap_prefixes(Box::new(ArcOffer(offer)), &heads).unwrap();
    pins(
        &tower_stepper(&cfg.tower, 2, 16),
        &*tw_offer,
        3,
        &[&tower_rules(1, 2)],
    )
    .unwrap();
}

#[test]
fn runner_prefill_and_step() {
    let cfg = Config::small();
    let offer = tiny_offer();
    let settings = Settings::default();
    let mut r1 = runner(&cfg, &offer, 16).unwrap();
    let mut r2 = runner(&cfg, &offer, 16).unwrap();

    let mut prompt = vec![0i32; 3 * 11];
    (
        prompt[0], prompt[11], prompt[12], prompt[13], prompt[14], prompt[22],
    ) = (3, 17, 1, 2, 3, 5);
    let samp = sampling(99);
    r1.prefill_slot(0, &prompt, 3, &samp).unwrap();
    r2.prefill_slot(0, &prompt, 3, &samp).unwrap();
    let f0_a = r1.step_tower(&[0]).unwrap();
    let f0_b = r2.step_tower(&[0]).unwrap();
    assert_eq!(f0_a, f0_b);
    r1.step_backbone(&[0]).unwrap();
    r2.step_backbone(&[0]).unwrap();
    let f1_a = r1.step_frames(&[0]).unwrap();
    let f1_b = r2.step_frames(&[0]).unwrap();
    assert_eq!(f1_a, f1_b);
    let valid_main = |t: i32| t == cfg.special.eos as i32 || cfg.special.is_semantic(t as u32);
    assert!(valid_main(f0_a[0][0]) && valid_main(f1_a[0][0]));
    // Bucketed prefill (10 paired rows -> bucket 12) matches deterministically.
    let mut long_prompt = vec![0i32; 11 * 11];
    for i in 0..11 {
        long_prompt[i * 11] = if i % 2 == 0 { 3 } else { 17 };
        if i % 2 == 1 {
            long_prompt[i * 11 + 1..i * 11 + 4].copy_from_slice(&[1, 2, 3]);
        }
    }
    r1.prefill_slot(1, &long_prompt, 11, &samp).unwrap();
    r2.prefill_slot(1, &long_prompt, 11, &samp).unwrap();
    assert_eq!(r1.step_frames(&[1]).unwrap(), r2.step_frames(&[1]).unwrap());

    r1.deactivate_slot(0);
    assert_eq!(r1.step_tower(&[0]).unwrap()[0][0], cfg.special.eos as i32);
    assert!(Drama3Runner::open(Path::new("/nonexistent/drama3"), None, 1, 16, &settings).is_err());
    let (m, s) = (r1.meta(), &cfg.special);
    assert_eq!((m.eos_token_id, m.pad_token_id), (s.eos, s.pad));
    assert_eq!(m.semantic_start_id, s.semantic_start);
    assert_eq!(m.semantic_end_id, s.semantic_end);
    assert_eq!((m.num_codebooks, m.vocab_size), (3, 64));
    assert!(r1.tokenizer().encode("a").is_ok());
}

#[test]
fn prefix_cache_matches_uncached() {
    let mut cfg_cached = Config::small();
    cfg_cached.stack.max_seqs = 4;
    let offer = tiny_offer();
    let mut cached = runner(&cfg_cached, &offer, 16).unwrap();
    let mut plain = runner(&Config::small(), &offer, 16).unwrap();
    let eos = cfg_cached.special.eos as i32;
    let build = |mains: &[i32]| -> Vec<i32> {
        let mut flat = vec![0i32; mains.len() * 11];
        for (i, &t) in mains.iter().enumerate() {
            flat[i * 11] = t;
            if cfg_cached.special.is_semantic(t as u32) {
                (flat[i * 11 + 1], flat[i * 11 + 2], flat[i * 11 + 3]) = (1, 2, 3);
            }
        }
        flat
    };
    let samp = sampling(123);
    // Exercises turn save, LCP upgrade, exact hit, and 1-row.
    let prompts = [
        build(&[3, 17, 18, 19, eos, 4, 5, 6, 7, 8, eos, 9]),
        build(&[3, 17, 18, 19, eos, 4, 5, 10, 11, 12, 13, eos, 9]),
        build(&[3, 17, 18, 19, eos, 4, 5, 14, 15, eos, 9]),
        build(&[3, 17, 18, 19, eos, 4, 5]),
        build(&[9]),
    ];
    for (idx, p) in prompts.iter().enumerate() {
        let n = p.len() / 11;
        let slot = idx % 2;
        cached.prefill_slot(slot, p, n, &samp).unwrap();
        plain.prefill_slot(slot, p, n, &samp).unwrap();
        for frame in 0..2 {
            let (got, want) = (cached.step_frames(&[slot]), plain.step_frames(&[slot]));
            assert_eq!(got.unwrap(), want.unwrap(), "frame {frame}, prompt {idx}");
        }
    }
}

#[test]
fn append_matches_prefill() {
    let cfg = Config::small();
    let offer = tiny_offer();
    let open = || runner(&cfg, &offer, 64).unwrap();
    let (mut live, mut fresh) = (open(), open());
    let samp = sampling(7);
    let text_rows = |mains: &[i32]| -> Vec<i32> {
        let mut flat = vec![0i32; mains.len() * 11];
        for (i, &t) in mains.iter().enumerate() {
            flat[i * 11] = t;
        }
        flat
    };
    let mut prompt = text_rows(&[3, 17, 18, 19, 4]);
    // 17 text rows fill the sampler history.
    let suffix = text_rows(&[5; 17]);
    // The second pass leaves one frame unfed.
    for feed_last in [true, false] {
        live.prefill_slot(0, &prompt, 5, &samp).unwrap();
        let mut history = prompt.clone();
        for step in 0..3 {
            let row = live.step_tower(&[0]).unwrap()[0];
            if row[0] == cfg.special.eos as i32 {
                break;
            }
            history.extend_from_slice(&row);
            if feed_last || step < 2 {
                live.step_backbone(&[0]).unwrap();
            }
        }
        live.append_rows(0, &suffix, 17, &samp).unwrap();
        history.extend_from_slice(&suffix);
        let n = history.len() / 11;
        fresh.prefill_slot(1, &history, n, &samp).unwrap();
        for _ in 0..2 {
            assert_eq!(
                live.step_frames(&[0]).unwrap(),
                fresh.step_frames(&[1]).unwrap()
            );
        }
        prompt = text_rows(&[3, 17, 18, 19, 4, 6]);
    }
    assert!(live.append_rows(0, &[0; 11 * 64], 64, &samp).is_err());
    let mut empty = open();
    assert!(empty.append_rows(0, &suffix, 17, &samp).is_err());
}

#[test]
fn wrappers_forward_scale() {
    let slices = vec![
        slice("lm_head.weight", [8, 2], Stored::F32),
        slice("other.weight", [8, 2], Stored::F32),
    ];
    let scales = [("lm_head.weight", 0.25), ("other.weight", 0.5)];
    let scaled: Arc<dyn Offer> = Arc::new(ScaledOffer::named(slices, &scales));
    let arc = ArcOffer(Arc::clone(&scaled));
    assert_eq!(arc.input_scale("lm_head.weight"), Some(0.25));
    assert_eq!(arc.input_scale("other.weight"), Some(0.5));
    assert_eq!(arc.input_scale("missing"), None);
    let inner = Box::new(ArcOffer(Arc::clone(&scaled)));
    let head = SlicedHeadOffer::wrap(inner, "lm_head.weight", &[1, 4, 5], 4).unwrap();
    assert_eq!(head.input_scale("lm_head.weight"), None);
    assert_eq!(head.input_scale("other.weight"), Some(0.5));
}
