//! Standalone Nemotron-3-Diarization graph and config tests.

use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Settings, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::nemotron_diar::{
    DiarStreamMode, StandaloneConfig, StreamingModes, program,
};
use tessera_models_encoders::nemotron_transcribe::{FRAMES, subpixel_inputs};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Linear;

#[test]
fn config_reads_json() {
    let raw = r#"{
        "architectures": ["Nemotron3DiarizationForAudioFrameClassification"],
        "audio_config": {
            "hidden_act": "gelu",
            "hidden_size": 512,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_hidden_layers": 31,
            "num_mel_bins": 128,
            "rope_parameters": {"partial_rotary_factor": 1.0, "rope_theta": 10000.0},
            "subsampling_factor": 8
        },
        "chunk_length": 340,
        "chunk_right_context": 40,
        "fifo_length": 40,
        "head_config": {"audio_hidden_size": 512, "hidden_size": 192, "num_speakers": 8, "subsampling_factor": 8},
        "speaker_cache_update_period": 300,
        "streaming_config": {
            "fifo_length": 264,
            "latest_frames_score_boost": 0.05,
            "min_positive_scores_rate": 0.5,
            "prediction_score_threshold": 0.25,
            "speaker_cache_length": 264,
            "speaker_cache_silence_frames_per_speaker": 1,
            "speaker_cache_update_period": 222,
            "strong_boost_rate": 0.75,
            "weak_boost_rate": 1.5
        }
    }"#;
    let off = [Offered::parse("config.json", raw).unwrap()];
    let mut keys = Keys::new(&off);
    let cfg = StandaloneConfig::read(&mut keys, 684);
    keys.finish().unwrap();
    assert_eq!(cfg, StandaloneConfig::release(684));
    assert_eq!(cfg.required_frames(13), 684);
    assert_eq!(cfg.diar.cache.chunk_left, 0);
    assert_eq!(cfg.diar.cache.fifo_length, 40);
    assert_eq!(cfg.stream_cache.fifo_length, 264);
    assert_eq!(cfg.stream_cache.update_period, 222);

    let modes = StreamingModes::from_json(Some(
        r#"{"streaming_mode":"very_low_latency","streaming_modes":{"low_latency":[9,4],"very_low_latency":[6,2],"ultra_low_latency":[3,1]}}"#,
    ))
    .unwrap();
    assert_eq!(modes.default_mode, "very_low_latency");
    assert_eq!(modes.sizes(DiarStreamMode::LowLatency), (9, 4));
    assert_eq!(modes.sizes(DiarStreamMode::VeryLowLatency), (6, 2));
    assert_eq!(modes.sizes(DiarStreamMode::UltraLowLatency), (3, 1));
    assert_eq!(modes.max_chunk_frames(), 13);

    let zero = raw.replace("\"chunk_length\": 340", "\"chunk_length\": 0");
    let off = [Offered::parse("config.json", &zero).unwrap()];
    let mut keys = Keys::new(&off);
    StandaloneConfig::read(&mut keys, 684);
    assert_eq!(keys.finish().unwrap_err().misfit[0].0, "chunk_length");
    let modes = r#"{"streaming_modes":{"ultra_low_latency":[0,1]}}"#;
    assert!(StreamingModes::from_json(Some(modes)).is_err());
}

#[test]
fn graph_matches_qkv() {
    let cfg = StandaloneConfig::small();
    let g = program::<Linear>(&cfg);
    let mut rng = Noise(42);
    let ws = weights(&g, &mut rng);

    let frames = 5usize;
    let h = cfg.diar.encoder.hidden as usize;
    let sub = cfg.diar.encoder.subsampling as usize;
    let ns = cfg.diar.num_speakers as usize;
    let embeds: Vec<f32> = (0..frames * h).map(|_| rng.draw()).collect();
    let pos: Vec<u32> = (0..frames as u32).collect();
    let bounds: Vec<u32> = (0..frames).flat_map(|_| [0, 4]).collect();
    let (cids, cmask) = subpixel_inputs(frames);
    let inputs = [
        Tensor::f32(vec![frames, h], embeds),
        Tensor::u32(vec![frames], pos),
        Tensor::u32(vec![frames, 2], bounds),
        Tensor::u32(vec![frames, 3], cids),
        Tensor::f32(vec![frames, 3, 1], cmask),
    ];
    let out = run(&g, &ws, 0, &inputs).unwrap();
    assert_eq!(out[0].shape, vec![frames * sub, ns]);
    let vals = out[0].floats().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));

    // Verify graph matches fused-QKV `diar_program` with identical weights.
    let dg = tessera_models_encoders::nemotron_transcribe::diar_program::<Linear>(&cfg.diar);
    let mut by_name = std::collections::HashMap::new();
    for (w, t) in g.weights.iter().zip(&ws) {
        by_name.insert(tessera_trace::PathSeg::dotted(&w.path), t.clone());
    }
    let fused_ws: Vec<Tensor> = dg
        .weights
        .iter()
        .map(|w| {
            let name = tessera_trace::PathSeg::dotted(&w.path);
            if let Some(prefix) = name.strip_suffix(".qkv") {
                let mut cat = Vec::with_capacity(3 * h * h);
                for k in ["q_proj", "k_proj", "v_proj"] {
                    cat.extend_from_slice(by_name[&format!("{prefix}.{k}")].floats().unwrap());
                }
                Tensor::f32(vec![3 * h, h], cat)
            } else if let Some(prefix) = name.strip_suffix(".out_proj") {
                by_name[&format!("{prefix}.o_proj")].clone()
            } else if let Some(prefix) = name.strip_suffix(".out_bias") {
                by_name[&format!("{prefix}.o_bias")].clone()
            } else {
                by_name[&name].clone()
            }
        })
        .collect();
    let fused_out = run(&dg, &fused_ws, 0, &inputs).unwrap();
    let diff = max_abs_diff(vals, fused_out[0].floats().unwrap());
    assert!(diff < 1e-5, "standalone vs fused diff {diff}");

    let dev = Device::guess(&Settings::default());
    let plan = lower(&g, 0, &[(FRAMES, frames as u64)], &dev).unwrap();
    assert!(!plan.steps.is_empty());
}
