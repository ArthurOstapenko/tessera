use tessera_bundle::names::rules;

/// Every family name, grouped by registering crate.
const DENSE: [&str; 10] = [
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "llama",
    "granite",
    "granitemoe",
    "gemma4",
    "qwen35",
    "qwen3_asr",
    "qwen4_exp",
];
const MOE: [&str; 7] = [
    "mla", "kimi_k31", "ernie55", "glm53f", "hy4", "inkling2", "ergo",
];
const FACADE: [&str; 5] = ["eg2", "flux2", "nemotron_parse", "qwen3_vl", "vae"];
const TOWERS: [&str; 5] = ["qwen35", "glm53", "hy4", "inkling2", "nemotron_parse"];

#[test]
fn families_register() {
    let known = tessera_bundle::architectures();
    for name in DENSE.iter().chain(&MOE).chain(&FACADE) {
        assert!(known.iter().any(|k| k.name == *name), "{name}");
    }
    for kind in TOWERS {
        let found = tessera_bundle_core::VISION_LOADERS
            .iter()
            .any(|l| l.kind == kind);
        assert!(found, "{kind}");
    }
    let audio = tessera_bundle_core::AUDIO_LOADERS.iter();
    assert_eq!(audio.map(|l| l.kind).collect::<Vec<_>>(), ["qwen3_asr"]);
    assert!(rules(include_str!("../names/qwen3_vl.json")).unwrap().len() >= 40);
}
