use super::audio_test::{diarizer, make_wav, multipart, parsed, stub_model};
use super::diarize::parse_form;
use super::*;
use crate::api::{Diarization, Model, WordTimestamp};
use serde_json::json;

#[test]
fn diarize_forms() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[
        ("file", Some("dir/call 1.WAV"), &wav),
        ("language", None, b"en"),
        ("prompt", None, b"meeting"),
        ("min_speakers", None, b"1"),
        ("max_speakers", None, b"4"),
        ("response_format", None, b"diarized_json"),
        ("temperature", None, b"0.25"),
        ("chunking_strategy", None, b"auto"),
        ("timestamp_granularities[]", None, b"word"),
    ]);
    let form = parse_form(&ct, &body).unwrap();
    assert_eq!(
        (form.ext.as_deref(), form.response_format.as_deref()),
        (Some("wav"), Some("diarized_json"))
    );
    assert_eq!((form.min_speakers, form.max_speakers), (Some(1), Some(4)));
    assert_eq!((form.temperature, form.timestamps), (0.25, true));
    for (k, v, want) in [
        ("min_speakers", &b"0"[..], "min_speakers"),
        ("max_speakers", b"0", "max_speakers"),
        ("min_speakers", b"5", "min_speakers"),
        ("temperature", b"-1", "temperature"),
        ("timestamps", b"maybe", "timestamps"),
        ("diarize", b"maybe", "diarize"),
        ("known_speaker_names[]", b"Alice", "known_speaker_names"),
        (
            "known_speaker_references[]",
            b"data:audio/wav;base64,AA==",
            "known_speaker_references",
        ),
    ] {
        let mut fields: Vec<(&str, Option<&str>, &[u8])> =
            vec![("file", Some("a.wav"), &wav), (k, None, v)];
        if k == "min_speakers" && v == b"5" {
            fields.push(("max_speakers", None, b"2"));
        }
        let (ct, body) = multipart(&fields);
        let err = parse_form(&ct, &body).err().unwrap();
        assert_eq!((err.status, err.field), (400, Some(want)));
    }
    let out: Diarization = serde_json::from_value(json!({
        "text": "hello", "language": "en", "duration": 2.5,
        "speakers": ["SPEAKER_00", "SPEAKER_01"],
        "segments": [
            {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.25, "text": "hello",
             "words": [{"word": "hello", "start": 0.1, "end": 0.5, "speaker": "SPEAKER_00"}]},
            {"speaker": "Speaker 1", "start": 1.25, "end": 2.5},
        ],
    }))
    .unwrap();
    let parse = |fmt: &str| parsed(format_diarize(&out, fmt, "m", None));
    let text = |fmt: &str, name| {
        String::from_utf8(format_diarize(&out, fmt, "m", name).unwrap().bytes).unwrap()
    };
    let j = parse("json");
    assert!(j["segments"][1].get("text").is_none() && j["segments"][1].get("words").is_none());
    assert_eq!(j["segments"][0]["words"][0]["word"], "hello");
    let v = parse("verbose_json");
    assert!(v["task"] == "diarize" && v["model"] == "m");
    let oai = parse("diarized_json");
    assert!(oai["task"] == "transcribe" && oai["text"] == "hello" && oai["duration"] == 2.5);
    let (first, second) = (&oai["segments"][0], &oai["segments"][1]);
    assert!(first["type"] == "transcript.text.segment" && first["id"] == "seg_001");
    assert!(first["speaker"] == "SPEAKER_00" && first["text"] == "hello");
    assert!(first["words"][0]["word"] == "hello" && oai["words"][0]["speaker"] == "SPEAKER_00");
    assert!(second["id"] == "seg_002" && second["text"] == "");
    let plain_tr = Transcription {
        text: "hello world".into(),
        language: Some("en".into()),
        duration: 1.0,
        words: Some(vec![WordTimestamp {
            word: "hello".into(),
            start: 0.0,
            end: 0.4,
            speaker: None,
        }]),
        segments: Vec::new(),
    };
    let pv = parsed(format_plain(&plain_tr, "verbose_json"));
    assert!(pv["words"][0]["word"] == "hello" && pv["segments"][0]["end"] == 0.4);
    let want = "[0.00 - 1.25] SPEAKER_00: hello\n[1.25 - 2.50] Speaker 1";
    assert_eq!(text("text", None), want);
    let rttm = text("rttm", Some("dir/call 1.WAV"));
    let want = "SPEAKER call_1 1 0.000 1.250 <NA> <NA> SPEAKER_00 <NA> <NA>\n\
                SPEAKER call_1 1 1.250 1.250 <NA> <NA> Speaker_1 <NA> <NA>";
    assert_eq!(rttm, want);
    let srt = format_diarize(&out, "srt", "m", None).unwrap_err();
    assert_eq!(srt.field, Some("response_format"));
}

#[test]
fn diarize_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let (none, ok) = (stub_model(None), diarizer(None));
    let fail = |model: &Model, ct: Option<&str>, body: &[u8]| {
        let e = handle_diarize(model, ct, body, None).unwrap_err();
        (e.status, e.field)
    };
    assert_eq!(fail(&none, Some(&ct), &body).0, 404);
    assert_eq!(fail(&ok, None, &body).0, 400);
    assert_eq!(fail(&ok, Some("application/json"), b"{}").0, 400);
    let (nf_ct, nf_body) = multipart(&[("language", None, b"en")]);
    assert_eq!(fail(&ok, Some(&nf_ct), &nf_body).1, Some("file"));
    let (bad_ct, bad_body) = multipart(&[("file", Some("a.wav"), b"not-wav")]);
    assert_eq!(fail(&ok, Some(&bad_ct), &bad_body), (400, Some("file")));
    let got = handle_diarize(&ok, Some(&ct), &body, None);
    assert_eq!(got.as_ref().unwrap().content_type, "application/json");
    assert_eq!(parsed(got)["duration"].as_f64(), Some(1.0));
    let refused = fail(&diarizer(Some("refuse")), Some(&ct), &body);
    assert_eq!(refused, (400, Some("language")));
    assert_eq!(fail(&diarizer(Some("fail")), Some(&ct), &body).0, 500);
}
