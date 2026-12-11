use super::*;

#[test]
fn whisper_mel_tables() {
    let t = tables();
    let fsum: f64 = t.filters.iter().sum();
    assert!((fsum - 3.190_985_528_5).abs() < 1e-6, "filter sum {fsum}");
    assert!((t.window[0] - 0.0).abs() < 1e-12);
    assert!((t.window[200] - 1.0).abs() < 1e-12);
    assert!((t.window[399] - t.window[1]).abs() < 1e-12);

    let sr = SAMPLE_RATE as usize;
    let pcm: Vec<f32> = (0..sr)
        .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin() as f32)
        .collect();
    let (mel, frames) = log_mel(&pcm);
    assert_eq!(frames, 100);
    assert_eq!(mel.len(), N_MELS * frames);
    assert!(mel.iter().all(|v| v.is_finite()));
    let max = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = mel.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(max - min <= 2.0001, "dynamic range {}", max - min);
}

fn make_wav(sr: u32, n: usize) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44 + n * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + (n * 2) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&((n * 2) as u32).to_le_bytes());
    for i in 0..n {
        let s = (0.25 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() * 32767.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[test]
fn decode_resample_pack() {
    let wav = make_wav(8_000, 8_000);
    let clip = decode_audio(&wav, Some("wav"), None).unwrap();
    assert_eq!(clip.sample_rate, 8_000);
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE);
    assert_eq!(pcm.len(), 16_000);
    let (mel, frames) = log_mel(&pcm);
    let packed = pack_audio(&mel, frames, 50, 800, 1024, 512);
    assert_eq!(packed.real_frames, 13);
    assert_eq!(packed.frames, 13);
    assert_eq!(packed.into_tensors().len(), 8);
    assert_eq!(
        split_chunks(&vec![0.0f32; 16_000 * 65], 16_000 * 30).len(),
        3
    );
}

fn multipart(fields: &[(&str, Option<&str>, &[u8])]) -> (String, Vec<u8>) {
    let mut body = Vec::new();
    for &(name, fname, data) in fields {
        body.extend_from_slice(b"--B\r\nContent-Disposition: form-data; ");
        if let Some(f) = fname {
            body.extend_from_slice(format!("filename=\"{f}\"; name=\"{name}\"").as_bytes());
        } else {
            body.extend_from_slice(format!("name=\"{name}\"").as_bytes());
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--B--\r\n");
    ("multipart/form-data; boundary=B".into(), body)
}

#[test]
fn boundary_lines() {
    let prompt = b"Print --B on a poster\r\n--Blue\n--B--more";
    let image = b"\xff--B--\x00\r\n";
    let (ct, body) = multipart(&[("prompt", None, prompt), ("image", Some("x.png"), image)]);
    let fields = multipart_parts(&ct, &body).unwrap();
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].data, prompt);
    assert_eq!(fields[1].data, image);
    assert!(multipart_parts(&ct, &body[..body.len() - 7]).is_err());
    let lf = b"--B\nContent-Disposition: form-data; name=image\n\nA\r\n\r\nB\n--B--";
    assert_eq!(multipart_parts(&ct, lf).unwrap()[0].data, b"A\r\n\r\nB");
}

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

    let out = crate::api::Diarization {
        text: Some("hello".into()),
        language: Some("en".into()),
        duration: 2.5,
        speakers: vec!["SPEAKER_00".into(), "SPEAKER_01".into()],
        segments: vec![
            crate::api::SpeakerSegment {
                speaker: "SPEAKER_00".into(),
                start: 0.0,
                end: 1.25,
                text: Some("hello".into()),
                words: Some(vec![crate::api::WordTimestamp {
                    word: "hello".into(),
                    start: 0.1,
                    end: 0.5,
                    speaker: Some("SPEAKER_00".into()),
                }]),
            },
            crate::api::SpeakerSegment {
                speaker: "Speaker 1".into(),
                start: 1.25,
                end: 2.5,
                text: None,
                words: None,
            },
        ],
    };
    let parse = |fmt: &str| -> serde_json::Value {
        serde_json::from_slice(&format_diarize(&out, fmt, "m", None).unwrap().bytes).unwrap()
    };
    let j = parse("json");
    assert!(j["segments"][1].get("text").is_none() && j["segments"][1].get("words").is_none());
    assert_eq!(j["segments"][0]["words"][0]["word"], "hello");
    let v = parse("verbose_json");
    assert_eq!(
        (&v["task"], &v["model"]),
        (&serde_json::json!("diarize"), &serde_json::json!("m"))
    );
    let oai = parse("diarized_json");
    assert_eq!(
        (&oai["task"], &oai["text"], &oai["duration"]),
        (
            &serde_json::json!("transcribe"),
            &serde_json::json!("hello"),
            &serde_json::json!(2.5)
        )
    );
    assert_eq!(
        (
            &oai["segments"][0]["type"],
            &oai["segments"][0]["id"],
            &oai["segments"][0]["speaker"],
            &oai["segments"][0]["text"],
            &oai["segments"][0]["words"][0]["word"],
            &oai["words"][0]["speaker"],
            &oai["segments"][1]["id"],
            &oai["segments"][1]["text"],
        ),
        (
            &serde_json::json!("transcript.text.segment"),
            &serde_json::json!("seg_001"),
            &serde_json::json!("SPEAKER_00"),
            &serde_json::json!("hello"),
            &serde_json::json!("hello"),
            &serde_json::json!("SPEAKER_00"),
            &serde_json::json!("seg_002"),
            &serde_json::json!(""),
        )
    );
    let plain_tr = Transcription {
        text: "hello world".into(),
        language: Some("en".into()),
        duration: 1.0,
        words: Some(vec![crate::api::WordTimestamp {
            word: "hello".into(),
            start: 0.0,
            end: 0.4,
            speaker: None,
        }]),
    };
    let pv: serde_json::Value =
        serde_json::from_slice(&format_plain(&plain_tr, "verbose_json").unwrap().bytes).unwrap();
    assert_eq!(pv["words"][0]["word"], "hello");
    let txt = String::from_utf8(format_diarize(&out, "text", "m", None).unwrap().bytes).unwrap();
    assert_eq!(
        txt,
        "[0.00 - 1.25] SPEAKER_00: hello\n[1.25 - 2.50] Speaker 1"
    );
    let rttm = String::from_utf8(
        format_diarize(&out, "rttm", "m", Some("dir/call 1.WAV"))
            .unwrap()
            .bytes,
    )
    .unwrap();
    let lines: Vec<&str> = rttm.lines().collect();
    assert_eq!(
        lines[0],
        "SPEAKER call_1 1 0.000 1.250 <NA> <NA> SPEAKER_00 <NA> <NA>"
    );
    assert_eq!(
        lines[1],
        "SPEAKER call_1 1 1.250 1.250 <NA> <NA> Speaker_1 <NA> <NA>"
    );
    assert_eq!(
        format_diarize(&out, "srt", "m", None).unwrap_err().field,
        Some("response_format")
    );
}

struct StubTokens;
impl crate::api::Tokens for StubTokens {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

struct StubDiarizer(Option<&'static str>);
impl crate::api::Diarize for StubDiarizer {
    fn diarize(&self, req: &crate::api::DiarizeRequest) -> Result<crate::api::Diarization, Error> {
        match self.0 {
            Some("refuse") => Err(Box::new(crate::api::Refused("bad lang".into(), "language"))),
            Some("fail") => Err("boom".into()),
            _ => Ok(crate::api::Diarization {
                text: None,
                language: req.language.clone(),
                duration: req.duration,
                speakers: vec!["SPEAKER_00".into()],
                segments: vec![crate::api::SpeakerSegment {
                    speaker: "SPEAKER_00".into(),
                    start: 0.0,
                    end: req.duration,
                    text: Some("hi".into()),
                    words: None,
                }],
            }),
        }
    }

    fn diarizer_model(&self) -> Option<&'static str> {
        Some("stub")
    }
}

fn stub_model(diarize: Option<std::sync::Arc<dyn crate::api::Diarize>>) -> crate::api::Model {
    crate::api::Model {
        info: crate::api::Info {
            name: "m".into(),
            context: 16,
        },
        tokens: std::sync::Arc::new(StubTokens),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: Default::default(),
        generator: None,
        embed: None,
        image: None,
        score: None,
        diarize,
        speech: None,
        stream_asr: None,
        strict: false,
        asks: None,
        tune: None,
    }
}

#[test]
fn diarize_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let none = stub_model(None);
    assert_eq!(
        handle_diarize(&none, Some(&ct), &body).unwrap_err().status,
        404
    );
    let ok = stub_model(Some(std::sync::Arc::new(StubDiarizer(None))));
    assert_eq!(handle_diarize(&ok, None, &body).unwrap_err().status, 400);
    assert_eq!(
        handle_diarize(&ok, Some("application/json"), b"{}")
            .unwrap_err()
            .status,
        400
    );
    let (nf_ct, nf_body) = multipart(&[("language", None, b"en")]);
    assert_eq!(
        handle_diarize(&ok, Some(&nf_ct), &nf_body)
            .unwrap_err()
            .field,
        Some("file")
    );
    assert_eq!(
        handle_transcribe(&none, None, &body).unwrap_err().status,
        400
    );
    assert_eq!(
        handle_transcribe(&none, Some(&ct), &body)
            .unwrap_err()
            .status,
        400
    );
    let (dj_ct, dj_body) = multipart(&[
        ("file", Some("a.wav"), &wav),
        ("response_format", None, b"diarized_json"),
        ("chunking_strategy", None, br#"{"type":"server_vad"}"#),
    ]);
    assert_eq!(
        handle_transcribe(&none, Some(&dj_ct), &dj_body)
            .unwrap_err()
            .status,
        404
    );
    let oai: serde_json::Value = serde_json::from_slice(
        &handle_transcribe(&ok, Some(&dj_ct), &dj_body)
            .unwrap()
            .bytes,
    )
    .unwrap();
    assert_eq!(
        (&oai["task"], &oai["text"], &oai["segments"][0]["type"]),
        (
            &serde_json::json!("transcribe"),
            &serde_json::json!("hi"),
            &serde_json::json!("transcript.text.segment")
        )
    );
    let (d_ct, d_body) = multipart(&[("file", Some("a.wav"), &wav), ("diarize", None, b"true")]);
    let dt: serde_json::Value =
        serde_json::from_slice(&handle_transcribe(&ok, Some(&d_ct), &d_body).unwrap().bytes)
            .unwrap();
    assert_eq!(dt["segments"][0]["id"], "seg_001");
    let (bad_ct, bad_body) = multipart(&[("file", Some("a.wav"), b"not-wav")]);
    let bad = handle_diarize(&ok, Some(&bad_ct), &bad_body).unwrap_err();
    assert_eq!((bad.status, bad.field), (400, Some("file")));
    let got = handle_diarize(&ok, Some(&ct), &body).unwrap();
    let val: serde_json::Value = serde_json::from_slice(&got.bytes).unwrap();
    assert_eq!(
        (got.content_type, val["duration"].as_f64()),
        ("application/json", Some(1.0))
    );
    let refused = stub_model(Some(std::sync::Arc::new(StubDiarizer(Some("refuse")))));
    let r = handle_diarize(&refused, Some(&ct), &body).unwrap_err();
    assert_eq!((r.status, r.field), (400, Some("language")));
    let failed = stub_model(Some(std::sync::Arc::new(StubDiarizer(Some("fail")))));
    assert_eq!(
        handle_diarize(&failed, Some(&ct), &body)
            .unwrap_err()
            .status,
        500
    );
}
