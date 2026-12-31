use super::*;
use crate::api::{Diarization, Diarize, DiarizeRequest, Info, Model, Refused, Tokens};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) fn make_wav(sr: u32, n: usize) -> Vec<u8> {
    let bytes = (n * 2) as u32;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(sr.to_le_bytes());
    wav.extend((sr * 2).to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend(bytes.to_le_bytes());
    for i in 0..n {
        let s = (0.25 * (2.0 * PI * 300.0 * i as f64 / sr as f64).sin() * 32767.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

#[test]
fn decode_resample_split() {
    let wav = make_wav(8_000, 8_000);
    let clip = decode_audio(&wav, Some("wav"), None).unwrap();
    assert_eq!(clip.sample_rate, 8_000);
    assert!(decode_audio(&make_wav(0, 8), Some("wav"), None).is_err());
    let pcm = resample(&clip.samples, clip.sample_rate, SAMPLE_RATE, 16);
    assert_eq!(pcm.len(), 16_000);
    let silence = vec![0.0f32; 16_000 * 65];
    assert_eq!(split_spans(&silence, 16_000 * 30, 16_000 * 5).len(), 3);
}

pub(crate) fn multipart(fields: &[(&str, Option<&str>, &[u8])]) -> (String, Vec<u8>) {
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

/// The JSON of a response body.
pub(super) fn parsed(body: Result<AudioBody, TranscribeError>) -> Value {
    serde_json::from_slice(&body.unwrap().bytes).unwrap()
}

struct StubTokens;
impl Tokens for StubTokens {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Ok(Vec::new())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

struct StubDiarizer(Option<&'static str>);
impl Diarize for StubDiarizer {
    fn diarize(&self, req: &DiarizeRequest) -> Result<Diarization, Error> {
        match self.0 {
            Some("refuse") => Err(Box::new(Refused("bad lang".into(), "language"))),
            Some("fail") => Err("boom".into()),
            _ => Ok(serde_json::from_value(json!({
                "language": req.language, "duration": req.duration, "speakers": ["SPEAKER_00"],
                "segments": [{"speaker": "SPEAKER_00", "start": 0.0, "end": req.duration, "text": "hi"}],
            }))?),
        }
    }
}

/// A model whose diarizer answers as `kind` says.
pub(super) fn diarizer(kind: Option<&'static str>) -> Model {
    stub_model(Some(Arc::new(StubDiarizer(kind))))
}

pub(crate) fn stub_model(diarize: Option<Arc<dyn Diarize>>) -> Model {
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    Model {
        diarize,
        ..Model::new(info, Arc::new(StubTokens))
    }
}

#[test]
fn transcribe_dispatch() {
    let wav = make_wav(8_000, 8_000);
    let (ct, body) = multipart(&[("file", Some("a.wav"), &wav), ("language", None, b"en")]);
    let (none, ok) = (stub_model(None), diarizer(None));
    let status = |ct, body| handle_transcribe(&none, ct, body, None).unwrap_err().status;
    assert_eq!((status(None, &body), status(Some(&ct), &body)), (400, 400));
    let (dj_ct, dj_body) = multipart(&[
        ("file", Some("a.wav"), &wav),
        ("response_format", None, b"diarized_json"),
        ("chunking_strategy", None, br#"{"type":"server_vad"}"#),
    ]);
    assert_eq!(status(Some(&dj_ct), &dj_body), 404);
    let oai = parsed(handle_transcribe(&ok, Some(&dj_ct), &dj_body, None));
    assert!(oai["task"] == "transcribe" && oai["text"] == "hi");
    assert_eq!(oai["segments"][0]["type"], "transcript.text.segment");
    let (d_ct, d_body) = multipart(&[("file", Some("a.wav"), &wav), ("diarize", None, b"true")]);
    let dt = parsed(handle_transcribe(&ok, Some(&d_ct), &d_body, None));
    assert_eq!(dt["segments"][0]["id"], "seg_001");
}

/// MSB-first CRC of `data`, as FLAC and Ogg use.
fn crc(data: &[u8], poly: u32, bits: u32) -> u32 {
    let (top, mask) = (1u32 << (bits - 1), u32::MAX >> (32 - bits));
    let mut c = 0u32;
    for &b in data {
        c ^= u32::from(b) << (bits - 8);
        for _ in 0..8 {
            c = ((c << 1) ^ if c & top != 0 { poly } else { 0 }) & mask;
        }
    }
    c
}

/// A mono FLAC of constant blocks with zero total samples.
fn make_flac(sr: u32, frames: u8) -> Vec<u8> {
    let block = u16::MAX;
    let mut out = b"fLaC\x80\0\0\x22".to_vec();
    out.extend(block.to_be_bytes());
    out.extend(block.to_be_bytes());
    out.extend([0; 6]);
    out.extend(((u64::from(sr) << 44) | (15 << 36)).to_be_bytes());
    out.extend([0; 16]);
    for n in 0..frames {
        let mut frame = vec![0xFF, 0xF8, 0x70, 0x08, n];
        frame.extend((block - 1).to_be_bytes());
        frame.push(crc(&frame, 0x07, 8) as u8);
        frame.extend([0x00, 0x01, 0x00]);
        frame.extend((crc(&frame, 0x8005, 16) as u16).to_be_bytes());
        out.extend(frame);
    }
    out
}

/// Decoding stops at the limit when the length is hidden.
#[test]
fn unsized_flac_stops() {
    let short = decode_audio(&make_flac(8_000, 2), Some("flac"), Some(60.0)).unwrap();
    assert_eq!(short.samples.len(), 2 * 65_535);
    let long = decode_audio(&make_flac(8_000, 100), Some("flac"), Some(60.0));
    let err = long.map(|c| c.samples.len()).unwrap_err().to_string();
    assert!(err.contains("exceeds maximum"), "{err}");
}

/// Every link of a chained Ogg FLAC file is decoded.
#[test]
fn chained_ogg_links() {
    let link = |serial: u8, sr| {
        let flac = [&b"\x7fFLAC\x01\0\0\0"[..], &make_flac(sr, 2)].concat();
        let mut out = Vec::new();
        for (flag, body) in [(2, &flac[..51]), (0, &flac[51..64]), (0, &flac[64..])] {
            let head = [&b"OggS\0"[..], &[flag], &[0; 8], &[serial], &[0; 11]];
            let mut page = [&head.concat()[..], &[1, body.len() as u8], body].concat();
            page.splice(22..26, crc(&page, 0x04C1_1DB7, 32).to_le_bytes());
            out.extend(page);
        }
        out
    };
    let ogg = |sr| decode_audio(&[link(1, 8_000), link(2, sr)].concat(), Some("ogg"), None);
    assert_eq!(ogg(8_000).unwrap().samples.len(), 4 * 65_535);
    assert!(ogg(16_000).is_err_and(|e| e.to_string().contains("sample rate")));
}

fn mp4(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes()[..], kind, body].concat()
}

/// The decoder config's 22050 Hz wins over the entry's 44100.
#[test]
fn m4a_decoded_rate() {
    let be = |v: &[u32]| v.iter().flat_map(|c| c.to_be_bytes()).collect::<Vec<_>>();
    let esds = b"\0\0\0\0\x03\x19\0\x01\0\x04\x11\x40\x15\0\0\0\0\0\0\0\0\0\0\0\x05\x02\x13\x88\x06\x01\x02";
    let head = be(&[0, 1, 0, 0, (1 << 16) | 16, 0, 44_100 << 16]);
    let mp4a = mp4(b"mp4a", &[head, mp4(b"esds", esds)].concat());
    let ftyp = mp4(b"ftyp", b"M4A \0\0\0\0");
    let stsd = mp4(b"stsd", &[be(&[0, 1]), mp4a].concat());
    let stts = mp4(b"stts", &be(&[0, 1, 8, 1024]));
    let stsc = mp4(b"stsc", &be(&[0, 1, 1, 8, 1]));
    let stsz = mp4(b"stsz", &be(&[0, 4, 8]));
    let stco = mp4(b"stco", &be(&[0, 1, ftyp.len() as u32 + 8]));
    let stbl = mp4(b"stbl", &[stsd, stts, stsc, stsz, stco].concat());
    let mdhd = mp4(b"mdhd", &be(&[0, 0, 0, 44_100, 0, 0]));
    let hdlr = mp4(b"hdlr", &[&be(&[0, 0])[..], b"soun", &[0; 13]].concat());
    let mdia = mp4(b"mdia", &[mdhd, hdlr, mp4(b"minf", &stbl)].concat());
    let tkhd = mp4(b"tkhd", &[be(&[0, 0, 0, 1]), vec![0; 68]].concat());
    let mvhd = mp4(b"mvhd", &[be(&[0, 0, 0, 44_100]), vec![0; 84]].concat());
    let trak = mp4(b"trak", &[tkhd, mdia].concat());
    let moov = mp4(b"moov", &[mvhd, trak].concat());
    // Eight silent AAC-LC frames.
    let mdat = mp4(b"mdat", &[1, 0x18, 0x20, 7].repeat(8));
    let clip = decode_audio(&[ftyp, mdat, moov].concat(), Some("m4a"), None).unwrap();
    assert_eq!((clip.sample_rate, clip.samples.len()), (22_050, 8 * 1024));
}
