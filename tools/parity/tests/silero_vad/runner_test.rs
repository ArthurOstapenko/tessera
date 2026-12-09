//! Cross-crate surface smoke test for `SileroVad`.

use tessera_bundle::family::silero_vad::{SileroVad, SileroVadState};
use tessera_engine::Settings;

#[test]
fn runner_api() {
    let missing = std::path::Path::new("/nonexistent/silero_vad");
    assert!(SileroVad::open(missing, &Settings::default()).is_err());
    let _: Option<SileroVadState> = None;
}
