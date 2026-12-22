use crate::TranscribeEvent;
use crate::state::State;
use std::path::PathBuf;
use std::time::Duration;
use tessera_tasks::audio::AudioSegment;

#[test]
fn transcribe_lifecycle() {
    let mut state = State::default();
    let t0 = Duration::from_secs(0);
    let t1 = Duration::from_secs(2);
    state.transcribe(
        TranscribeEvent::Start {
            file: "call.wav".into(),
            model: "nemotron".into(),
            diarizing: true,
        },
        t0,
    );
    state.transcribe(TranscribeEvent::Decoded { duration: 12.0 }, t0);
    state.transcribe(
        TranscribeEvent::Step {
            label: "transcribe call.wav".into(),
            done: 1,
            total: Some(2),
        },
        t0,
    );
    assert_eq!(
        state.status(),
        Some(crate::status::Report::Working(Some(50)))
    );
    let live = state.view(t0).plain(80);
    assert!(live.contains("call.wav") && live.contains("1/2"), "{live}");
    state.transcribe(
        TranscribeEvent::Done {
            duration: 12.0,
            language: Some("English".into()),
            speakers: vec!["SPEAKER_00".into(), "SPEAKER_01".into()],
            rows: vec![AudioSegment {
                start: 0.0,
                end: 4.5,
                speaker: Some("SPEAKER_00".into()),
                text: Some("Hello world".into()),
                language: Some("English".into()),
                words: None,
            }],
            text: "Hello world".into(),
            words: 2,
            saved: Some(PathBuf::from("out.txt")),
            format: "text".into(),
        },
        t1,
    );
    let done = state.view(t1).plain(80);
    for want in [
        "call.wav",
        "SPEAKER_00",
        "Hello world",
        "00:00.00",
        "out.txt",
    ] {
        assert!(done.contains(want), "{done}");
    }
}
