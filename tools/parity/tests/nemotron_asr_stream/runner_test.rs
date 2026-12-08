//! Cross-crate surface smoke test for `NemotronAsrStreamRunner`.

use tessera_bundle::family::nemotron_asr_stream::{
    AsrDelta, AsrRunnerInfo, AsrSessionConfig, AsrStreamError, NemotronAsrSession,
    NemotronAsrStreamRunner, OfflineOutput,
};
use tessera_engine::Settings;

#[test]
fn runner_api() {
    let missing = std::path::Path::new("/nonexistent/nemotron_asr_stream");
    let err = NemotronAsrStreamRunner::open(missing, &Settings::default()).err();
    assert!(matches!(err, Some(AsrStreamError::Runtime(_))));
    let _: (AsrSessionConfig, AsrDelta) = Default::default();
    let _: Option<(AsrRunnerInfo, OfflineOutput, NemotronAsrSession)> = None;
}
