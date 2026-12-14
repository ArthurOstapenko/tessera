use super::mode::{LORA_SUBFOLDER, ready_adapter};
use crate::ideogram::magic_test::{PROCESSOR, TEMPLATE, adapter_dir};
use crate::ideogram::pipeline::IdeogramOptions;

/// Startup refuses an adapter that tessera would read wrongly.
#[test]
fn adapter_checked() {
    let dir = adapter_dir("adapter-checked", "{}");
    let (settings, progress) = (Default::default(), Default::default());
    let ready = || ready_adapter(&dir, &IdeogramOptions::default(), &settings, &progress);
    ready().unwrap();
    let lora = dir.join(LORA_SUBFOLDER);
    let bad = PROCESSOR.replace("65536", "4096");
    std::fs::write(lora.join("processor_config.json"), bad).unwrap();
    let err = ready().unwrap_err().to_string();
    assert!(err.contains("shortest_edge is 4096"), "{err}");
    std::fs::write(lora.join("processor_config.json"), PROCESSOR).unwrap();
    let bad = TEMPLATE.replace("assistant", "model");
    std::fs::write(lora.join("chat_template.jinja"), bad).unwrap();
    assert!(ready().unwrap_err().to_string().contains("renders"));
}
