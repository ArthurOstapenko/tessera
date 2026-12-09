//! Streaming and offline automatic speech recognition.

use super::{Entry, Flag, Load, Pick};
use tessera_engine::Settings;

const FLAGS: &[Flag] = &[
    Flag::text("--manifest", "<name>"),
    Flag::text("--vad", "<path-or-hf-id>"),
];

super::entry!(Entry {
    task: "transcribe",
    pick: Pick::Plain,
    flags: FLAGS,
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let tessera_realtime::Opened { tokens, asr } = tessera_realtime::open(
        &o.model,
        load.given("--manifest"),
        load.given("--vad"),
        &o.config,
        &settings,
        &o.progress,
        1024,
    )?;
    load.fill(tokens, |m| m.stream_asr = Some(asr));
    Ok(())
}
