//! Streaming and offline automatic speech recognition.

use super::{Entry, Flag, Load, Pick};
use tessera_engine::Settings;

const FLAGS: &[Flag] = &[Flag::text("--manifest", "<name>")];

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
        &o.config,
        &settings,
        1024,
    )?;
    load.fill(tokens, |m| m.stream_asr = Some(asr));
    Ok(())
}
