//! Standalone speaker diarization via `nvidia/Nemotron-3-Diarization`.

use super::{Entry, Flag, Load, Pick};
use tessera_engine::Settings;

const FLAGS: &[Flag] = &[Flag::text("--manifest", "<name>")];

super::entry!(Entry {
    task: "diarize",
    pick: Pick::Plain,
    flags: FLAGS,
    open,
});

fn open(load: &Load, settings: Settings) -> Result<(), String> {
    let o = load.options;
    let tessera_realtime::OpenedDiarize { tokens, diarize } = tessera_realtime::open_diarize(
        &o.model,
        load.given("--manifest"),
        &o.config,
        &settings,
        &o.progress,
    )?;
    load.fill(tokens, |m| m.diarize = Some(diarize));
    Ok(())
}
