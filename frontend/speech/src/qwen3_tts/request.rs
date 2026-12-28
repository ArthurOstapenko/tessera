//! Qwen3-TTS speech request parsing.

use tessera_tasks::api::{SpeechParams, TextSpeechReq, Tokens};

/// Builds a Qwen3-TTS `TextSpeechReq` from JSON fields and resolved references.
pub(crate) fn parse_text_req(
    body: &serde_json::Map<String, serde_json::Value>,
    (input, tokens): (&str, &dyn Tokens),
    context: usize,
    params: SpeechParams,
    refs: &[crate::prompt::ReferenceItem],
    speaker_embed: Option<Vec<f32>>,
) -> Result<TextSpeechReq, (&'static str, String)> {
    use serde_json::Value;
    if context > 0 && params.max_frames >= context {
        return Err((
            "max_new_tokens",
            format!(
                "`max_new_tokens` ({}) must be below max_model_len ({context})",
                params.max_frames
            ),
        ));
    }
    // Each input token takes a prefill or trail row.
    let ids = tokens.encode(input).map_err(|e| ("input", e.to_string()))?;
    let rows = ids.len();
    if context > 0 && rows >= context {
        let why = format!("`input` ({rows} tokens) must be below max_model_len ({context})");
        return Err(("input", why));
    }
    let language = match body.get("language") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        _ => return Err(("language", "`language` must be a string".into())),
    };
    let flag = |key: &'static str| match body.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err((key, format!("`{key}` must be a boolean"))),
    };
    let non_streaming_mode = flag("non_streaming_mode")?;
    let xvec_only = flag("x_vector_only_mode")?;
    let (ref_text, ref_codes) = match refs.first() {
        Some(r) if !xvec_only && !r.text.trim().is_empty() && !r.codes.is_empty() => (
            Some(r.text.clone()),
            Some(r.codes.iter().map(|&c| c.max(0) as u32).collect()),
        ),
        _ => (None, None),
    };
    // The reference text takes rows before the input.
    if let Some(text) = &ref_text {
        let ids = tokens
            .encode(text)
            .map_err(|e| ("references", e.to_string()))?;
        let all = rows + ids.len();
        if context > 0 && all >= context {
            let why = format!(
                "the reference text and `input` ({all} tokens) must be below max_model_len ({context})"
            );
            return Err(("references", why));
        }
    }
    Ok(TextSpeechReq {
        text: input.to_string(),
        language,
        speaker_embed,
        ref_text,
        ref_codes,
        non_streaming_mode,
        params,
    })
}
