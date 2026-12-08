//! Re-export surface check for `tessera_bundle::qwen3_tts`.

use tessera_bundle_dense::family::qwen3_tts::{
    PromptInputs, Q3Sampling, Qwen3TtsMeta, Qwen3TtsRunner, VoicePrompt, parse_config,
};

#[test]
fn qwen3_tts_exports() {
    let _ = (Q3Sampling::default(), VoicePrompt::default(), parse_config);
    let _: (fn(&Qwen3TtsRunner) -> &Qwen3TtsMeta, Option<PromptInputs>) =
        (Qwen3TtsRunner::meta, None);
}
