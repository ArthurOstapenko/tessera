//! Host embedding tables, text projector, and prompt builders for Qwen3-TTS.

pub(crate) use crate::family::host_rows::HostRows;
use std::error::Error;
use tessera_checkpoint::Offer;
use tessera_engine::qwen3_tts::TalkerConfig;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Two-layer SiLU text-to-talker projector (`talker.text_projection`).
pub(crate) struct TextProjector {
    text_emb: HostRows,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    in_dim: usize,
    mid_dim: usize,
    out_dim: usize,
    pub(crate) tts_bos: Vec<f32>,
    pub(crate) tts_eos: Vec<f32>,
    pub(crate) tts_pad: Vec<f32>,
}

impl TextProjector {
    pub(crate) fn load(offer: &dyn Offer, cfg: &TalkerConfig) -> Result<Self> {
        let text_emb = HostRows::load(offer, "talker.model.text_embedding.weight")?;
        let fc1_w = offer.floats("talker.text_projection.linear_fc1.weight")?;
        let fc1_b = offer.floats("talker.text_projection.linear_fc1.bias")?;
        let fc2_w = offer.floats("talker.text_projection.linear_fc2.weight")?;
        let fc2_b = offer.floats("talker.text_projection.linear_fc2.bias")?;
        let in_dim = cfg.text_hidden as usize;
        let mid_dim = fc1_b.len();
        let out_dim = fc2_b.len();
        if fc1_w.len() != mid_dim * in_dim || fc2_w.len() != out_dim * mid_dim {
            return Err("text_projection weight shape mismatch".into());
        }
        let mut p = Self {
            text_emb,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            in_dim,
            mid_dim,
            out_dim,
            tts_bos: Vec::new(),
            tts_eos: Vec::new(),
            tts_pad: Vec::new(),
        };
        p.tts_bos = p.project_one(cfg.special.tts_bos);
        p.tts_eos = p.project_one(cfg.special.tts_eos);
        p.tts_pad = p.project_one(cfg.special.tts_pad);
        Ok(p)
    }

    pub(crate) fn project_one(&self, tok: u32) -> Vec<f32> {
        let x = self.text_emb.unpack_row(tok as usize);
        let mut mid = vec![0.0f32; self.mid_dim];
        for (o, dst) in mid.iter_mut().enumerate() {
            let row = &self.fc1_w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.fc1_b[o];
            for (&w, &v) in row.iter().zip(&x) {
                acc += w * v;
            }
            *dst = acc / (1.0 + (-acc).exp());
        }
        let mut out = vec![0.0f32; self.out_dim];
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.fc2_w[o * self.mid_dim..(o + 1) * self.mid_dim];
            let mut acc = self.fc2_b[o];
            for (&w, &v) in row.iter().zip(&mid) {
                acc += w * v;
            }
            *dst = acc;
        }
        out
    }

    pub(crate) fn project_ids(&self, ids: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(ids.len() * self.out_dim);
        for &id in ids {
            out.extend_from_slice(&self.project_one(id));
        }
        out
    }
}

/// Optional reference voice prompt for zero-shot Base cloning.
#[derive(Clone, Debug, Default)]
pub struct VoicePrompt<'a> {
    /// 2048-dim speaker x-vector from `Qwen3TtsSpeaker`.
    pub speaker_embed: Option<&'a [f32]>,
    /// Reference transcript token IDs for ICL mode.
    pub ref_text_ids: Option<&'a [u32]>,
    /// Flattened `[T_ref, 16]` reference codec tokens for ICL mode.
    pub ref_codes: Option<&'a [u32]>,
    /// When true, prefills all text tokens before audio generation.
    pub non_streaming_mode: bool,
}

/// Prebuilt Talker prefill and trailing text embeddings for one request.
#[derive(Clone, Debug)]
pub struct PromptInputs {
    pub prefill_embeds: Vec<f32>,
    pub prefill_len: usize,
    pub trailing_text: Vec<f32>,
    pub trailing_len: usize,
}

fn add_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Builds Talker prefill and trailing embeddings for x-vector or ICL.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_prompt(
    cfg: &TalkerConfig,
    proj: &TextProjector,
    codec_emb: &HostRows,
    cp_embs: &[HostRows],
    role_prefix_ids: &[u32],
    text_ids: &[u32],
    language: Option<&str>,
    voice: &VoicePrompt<'_>,
) -> Result<PromptInputs> {
    let h = cfg.stack.hidden as usize;
    let groups = cfg.num_code_groups as usize;
    let sp = cfg.special;

    let lang_id = match language.map(str::trim) {
        None | Some("") => None,
        Some(l) if l.eq_ignore_ascii_case("auto") => None,
        Some(l) => {
            let key = l.to_ascii_lowercase();
            let Some(&id) = cfg.languages.get(&key) else {
                return Err(format!("unsupported language {l:?}").into());
            };
            Some(id)
        }
    };

    let mut codec_seq: Vec<Vec<f32>> = Vec::with_capacity(8);
    if let Some(lid) = lang_id {
        for id in [sp.codec_think, sp.codec_think_bos, lid, sp.codec_think_eos] {
            codec_seq.push(codec_emb.unpack_row(id as usize));
        }
    } else {
        for id in [sp.codec_nothink, sp.codec_think_bos, sp.codec_think_eos] {
            codec_seq.push(codec_emb.unpack_row(id as usize));
        }
    }
    if let Some(spk) = voice.speaker_embed {
        if spk.len() != h {
            return Err(format!("speaker_embed length {} != {h}", spk.len()).into());
        }
        codec_seq.push(spk.to_vec());
    }
    codec_seq.push(codec_emb.unpack_row(sp.codec_pad as usize));
    codec_seq.push(codec_emb.unpack_row(sp.codec_bos as usize));

    let mut prefill = proj.project_ids(role_prefix_ids);
    let pad_count = codec_seq.len() - 2;
    for row in &codec_seq[..pad_count] {
        prefill.extend_from_slice(&add_vec(&proj.tts_pad, row));
    }
    prefill.extend_from_slice(&add_vec(&proj.tts_bos, &codec_seq[pad_count]));

    let codec_pad_vec = codec_emb.unpack_row(sp.codec_pad as usize);
    let codec_bos_vec = codec_emb.unpack_row(sp.codec_bos as usize);

    let trailing = if let (Some(ref_ids), Some(ref_codes)) = (voice.ref_text_ids, voice.ref_codes) {
        if ref_codes.is_empty() || !ref_codes.len().is_multiple_of(groups) {
            return Err(format!(
                "ref_codes len {} not a multiple of {groups}",
                ref_codes.len()
            )
            .into());
        }
        let mut all_text = proj.project_ids(ref_ids);
        all_text.extend_from_slice(&proj.project_ids(text_ids));
        all_text.extend_from_slice(&proj.tts_eos);
        let text_lens = all_text.len() / h;

        let ref_frames = ref_codes.len() / groups;
        let codec_lens = 1 + ref_frames;
        let mut ref_codec = Vec::with_capacity(codec_lens * h);
        ref_codec.extend_from_slice(&codec_bos_vec);
        for f in 0..ref_frames {
            let base = f * groups;
            let mut sum = codec_emb.unpack_row(ref_codes[base] as usize);
            for (g, tbl) in cp_embs.iter().enumerate() {
                tbl.add_into(ref_codes[base + 1 + g] as usize, &mut sum);
            }
            ref_codec.extend_from_slice(&sum);
        }

        if voice.non_streaming_mode {
            for t in 0..text_lens {
                prefill.extend_from_slice(&add_vec(&all_text[t * h..(t + 1) * h], &codec_pad_vec));
            }
            for c in 0..codec_lens {
                prefill.extend_from_slice(&add_vec(&ref_codec[c * h..(c + 1) * h], &proj.tts_pad));
            }
            proj.tts_pad.clone()
        } else if text_lens > codec_lens {
            for i in 0..codec_lens {
                prefill.extend_from_slice(&add_vec(
                    &all_text[i * h..(i + 1) * h],
                    &ref_codec[i * h..(i + 1) * h],
                ));
            }
            all_text[codec_lens * h..].to_vec()
        } else {
            for i in 0..codec_lens {
                let tv = if i < text_lens {
                    &all_text[i * h..(i + 1) * h]
                } else {
                    &proj.tts_pad
                };
                prefill.extend_from_slice(&add_vec(tv, &ref_codec[i * h..(i + 1) * h]));
            }
            proj.tts_pad.clone()
        }
    } else if voice.non_streaming_mode {
        let text_embs = proj.project_ids(text_ids);
        let n_txt = text_ids.len();
        for t in 0..n_txt {
            prefill.extend_from_slice(&add_vec(&text_embs[t * h..(t + 1) * h], &codec_pad_vec));
        }
        prefill.extend_from_slice(&add_vec(&proj.tts_eos, &codec_pad_vec));
        prefill.extend_from_slice(&add_vec(&proj.tts_pad, &codec_bos_vec));
        proj.tts_pad.clone()
    } else {
        let first_txt = if let Some(&first) = text_ids.first() {
            proj.project_one(first)
        } else {
            proj.tts_eos.clone()
        };
        prefill.extend_from_slice(&add_vec(&first_txt, &codec_bos_vec));
        let mut trail = if text_ids.len() > 1 {
            proj.project_ids(&text_ids[1..])
        } else {
            Vec::new()
        };
        if !text_ids.is_empty() {
            trail.extend_from_slice(&proj.tts_eos);
        } else {
            trail.extend_from_slice(&proj.tts_pad);
        }
        trail
    };

    let prefill_len = prefill.len() / h;
    let trailing_len = trailing.len() / h;
    Ok(PromptInputs {
        prefill_embeds: prefill,
        prefill_len,
        trailing_text: trailing,
        trailing_len,
    })
}
