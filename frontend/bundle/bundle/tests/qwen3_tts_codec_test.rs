//! Integration checks for `Qwen3TtsCodec` and `Qwen3TtsSpeaker`.

use tessera_bundle::family::qwen3_tts_codec::{
    Qwen3TtsCodec, Qwen3TtsSpeaker, load_speaker_weights, load_weights,
};
use tessera_checkpoint::File;
use tessera_engine::qwen3_tts_codec::{SpeakerConfig, speaker_program};
use tessera_engine::{PathSeg, Settings};

#[test]
fn speaker_loads() {
    let cfg = SpeakerConfig::small();
    let graph = speaker_program(&cfg, 16);
    let (mut header, mut body) = (serde_json::Map::new(), Vec::new());
    for w in &graph.weights {
        let shape: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&graph.dims, &|_| None).unwrap() as usize)
                .collect();
        let start = body.len();
        for _ in 0..shape.iter().product::<usize>() {
            body.extend_from_slice(&0.01f32.to_le_bytes());
        }
        let meta = serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, body.len()]});
        header.insert(PathSeg::dotted(&w.path), meta);
    }
    let h = serde_json::to_vec(&header).unwrap();
    let dir = tessera_testkit::Scratch::new("qwen3_tts_spk");
    let path = dir.join("model.safetensors");
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    bytes.extend_from_slice(&body);
    std::fs::write(&path, bytes).unwrap();
    let file = File::open(&path).unwrap();
    assert!(!load_speaker_weights(&file, &graph).unwrap().is_empty());
    let mut spk = Qwen3TtsSpeaker::open_offer(&file, cfg.clone(), &Settings::default()).unwrap();
    assert_eq!(spk.enc_dim(), cfg.enc_dim as usize);
    assert!(!spk.device().is_empty());
    let emb = spk
        .extract_mel(&vec![0.1; 4 * cfg.mel_dim as usize], 4)
        .unwrap();
    assert_eq!(emb.len(), cfg.enc_dim as usize);
    let _ = (
        Qwen3TtsCodec::open_dir,
        Qwen3TtsCodec::open_config,
        Qwen3TtsCodec::sample_rate,
        Qwen3TtsCodec::frame_samples,
        Qwen3TtsCodec::num_codebooks,
        Qwen3TtsCodec::max_slots,
        Qwen3TtsCodec::max_stride,
        Qwen3TtsCodec::device,
        Qwen3TtsCodec::reset_slot,
        Qwen3TtsCodec::decode_frames_f32,
        Qwen3TtsCodec::decode_frames,
        Qwen3TtsCodec::decode_streamed,
        Qwen3TtsCodec::encode_audio,
        Qwen3TtsSpeaker::open,
        Qwen3TtsSpeaker::extract_audio,
        load_weights,
    );
}
