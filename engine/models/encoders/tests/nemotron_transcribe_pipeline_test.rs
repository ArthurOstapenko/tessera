//! Nemotron-3.5-Transcribe DSP, Sortformer speaker cache, and CTC alignment tests.

use tessera_models_encoders::nemotron_transcribe::CacheConfig;
use tessera_models_encoders::nemotron_transcribe::align::{
    AlignedWord, ctc_forced_align, diarization_segments, extract_speaker_turns,
    linear_sum_assignment, log_softmax_rows, match_speakers, refine_word_timestamps,
    resample_probs,
};
use tessera_models_encoders::nemotron_transcribe::cache::SpeakerCache;
use tessera_models_encoders::nemotron_transcribe::dsp::{
    N_MELS, chunk_windows, default_hann_bf16, default_mel_fb_bf16, nemo_log_mel,
    normalize_per_feature, pack_pre_encode, project_packed, project_pre_encode,
};

#[test]
fn dsp_checks() {
    let win = default_hann_bf16();
    let fb = default_mel_fb_bf16();
    let pcm: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.4).collect();
    let (mel, valid, padded) = nemo_log_mel(&pcm, &win, &fb, N_MELS, 8);
    assert_eq!((valid, padded), (10, 16));
    assert!(mel.iter().all(|v| v.is_finite()));
    assert!(mel[valid * N_MELS..].iter().all(|&v| v == 0.0));

    let norm = normalize_per_feature(&mel, valid, padded, N_MELS);
    let mean0: f32 = (0..valid).map(|t| norm[t * N_MELS]).sum::<f32>() / valid as f32;
    assert!(mean0.abs() < 1e-4);
    assert!(norm[valid * N_MELS..].iter().all(|&v| v == 0.0));

    let proj = project_pre_encode(&[1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 0.0, 1.0], 2, 2, 2);
    assert_eq!(proj, vec![1.0, 2.0, 3.0, 4.0]);

    // Packed GEMM parity on tail and multi-threaded shapes.
    for (frames, od, id) in [(19usize, 13usize, 32usize), (75, 64, 128)] {
        let x: Vec<f32> = (0..frames * id)
            .map(|i| ((i * 31) % 97) as f32 * 0.01 - 0.5)
            .collect();
        let w: Vec<f32> = (0..od * id)
            .map(|i| ((i * 17) % 89) as f32 * 0.01 - 0.4)
            .collect();
        let got = project_packed(&x, &pack_pre_encode(&w, od, id), frames, od, id);
        assert_eq!(got, project_pre_encode(&x, &w, frames, od, id));
        for f in 0..frames {
            for r in 0..od {
                let mut ref_v = 0.0f32;
                for c in 0..id {
                    ref_v += w[r * id + c] * x[f * id + c];
                }
                assert!((got[f * od + r] - ref_v).abs() < 1e-4);
            }
        }
    }

    // Odd and parallel frame counts stay finite and zero-padded.
    let pcm_odd: Vec<f32> = (0..301 * 160)
        .map(|i| (i as f32 * 0.03).sin() * 0.3)
        .collect();
    let (mel_o, vo, po) = nemo_log_mel(&pcm_odd, &win, &fb, N_MELS, 8);
    assert_eq!((vo, po), (301, 304));
    assert!(mel_o[..vo * N_MELS].iter().all(|v| v.is_finite()));
    assert!(mel_o[vo * N_MELS..].iter().all(|&v| v == 0.0));

    let chunks = chunk_windows(1200, 500, 50, 50);
    assert_eq!(chunks.len(), 3);
    assert_eq!((chunks[0].ctx_start, chunks[0].ctx_end), (0, 550));
    assert_eq!((chunks[1].ctx_start, chunks[1].ctx_end), (450, 1050));
    assert_eq!((chunks[2].ctx_start, chunks[2].ctx_end), (950, 1200));
}

#[test]
fn speaker_cache_compresses() {
    let cfg = CacheConfig {
        chunk_length: 4,
        chunk_left: 1,
        chunk_right: 1,
        fifo_length: 4,
        update_period: 3,
        cache_length: 8,
        silence_frames: 1,
        score_threshold: 0.25,
        latest_boost: 0.05,
        min_pos_rate: 0.5,
        strong_rate: 0.25,
        weak_rate: 0.25,
    };
    let (h, ns, sub) = (4usize, 2usize, 2usize);
    let mut cache = SpeakerCache::new(&cfg, h, ns, sub);
    let sil = vec![-1.0f32; h];
    for step in 0..6usize {
        let cached = cache.get_embeds();
        let clen = cache.cached_len();
        let n_chunk = 3usize;
        let total = clen + n_chunk;
        let mut inp = cached;
        for f in 0..n_chunk {
            for d in 0..h {
                inp.push((step * 10 + f) as f32 + d as f32 * 0.1);
            }
        }
        let mut logits = vec![-4.0f32; total * sub * ns];
        for f in 0..total {
            let spk = (step + f) % ns;
            for k in 0..sub {
                logits[(f * sub + k) * ns + spk] = 4.0;
            }
        }
        let mask = vec![true; total];
        cache.update(&inp, &logits, &sil, n_chunk, &mask, 0);
        assert!(cache.cached_len() <= cfg.cache_length as usize + cfg.fifo_length as usize);
    }
    let final_e = cache.get_embeds();
    assert!(final_e.chunks(h).any(|r| r == sil.as_slice()));
}

#[test]
fn align_and_match() {
    let turns = extract_speaker_turns("<spk:0> Hello world <spk:1> Good morning");
    assert_eq!(
        turns,
        vec![
            (Some(0), "Hello world".into()),
            (Some(1), "Good morning".into()),
        ]
    );

    // Hungarian assignment recovers optimal bijection.
    let assign = linear_sum_assignment(&[10.0, 1.0, 5.0, 2.0, 9.0, 4.0], 2, 3);
    assert_eq!(assign, vec![(0, 1), (1, 0)]);

    // Diarization activity spans.
    let logits = vec![5.0, -5.0, 5.0, -5.0, -5.0, 5.0, -5.0, 5.0, -5.0, -5.0];
    let spans = diarization_segments(&logits, 5, 2, 0.5, 0.1, 0.5);
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].speaker, spans[1].speaker), (0, 1));

    // Match tags to swapped speakers and test repeated-token CTC alignment.
    let (frames, vocab, blank) = (8usize, 4usize, 3u32);
    let mut raw = vec![-5.0f32; frames * vocab];
    let seq = [3u32, 0, 3, 0, 3, 1, 2, 3];
    for (f, &tok) in seq.iter().enumerate() {
        raw[f * vocab + tok as usize] = 5.0;
    }
    let lp = log_softmax_rows(&raw, frames, vocab);
    for f in 0..frames {
        let row = &raw[f * vocab..(f + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx
            + row
                .iter()
                .map(|&v| ((v - mx) as f64).exp())
                .sum::<f64>()
                .ln() as f32;
        for c in 0..vocab {
            assert!((lp[f * vocab + c] - (row[c] - lse)).abs() < 1e-5);
        }
    }
    let mut spk_p = vec![0.0f32; frames * 2];
    for f in 0..4 {
        spk_p[f * 2 + 1] = 0.9; // tag 0 speaks on diar speaker 1
    }
    for f in 4..8 {
        spk_p[f * 2] = 0.9; // tag 1 speaks on diar speaker 0
    }
    let streams = vec![vec![0u32, 0], vec![1, 2]];
    let matched = match_speakers(&lp, [frames, vocab, 2], &streams, &spk_p, 0.5, blank);
    assert_eq!(matched, vec![Some(1), Some(0)]);
    let shifted: Vec<f32> = raw
        .iter()
        .enumerate()
        .map(|(i, &v)| v + (i / vocab) as f32 * 7.5 - 3.0)
        .collect();
    assert_eq!(
        match_speakers(&shifted, [frames, vocab, 2], &streams, &spk_p, 0.5, blank),
        matched
    );

    let p0: Vec<f32> = (0..frames).map(|f| spk_p[f * 2 + 1]).collect();
    let aligned = ctc_forced_align(&lp, frames, vocab, &[0, 0], &p0, blank).unwrap();
    assert_eq!(aligned, vec![(1, 2), (3, 4)]);
    assert_eq!(
        ctc_forced_align(&shifted, frames, vocab, &[0, 0], &p0, blank),
        Some(aligned)
    );
    // Insufficient active frames for repeated token must fail cleanly.
    assert!(ctc_forced_align(&lp, frames, vocab, &[0, 0, 0], &p0, blank).is_none());

    let rs = resample_probs(&[1.0, 0.0, 0.0, 1.0], 2, 3, 2);
    assert!((rs[2] - 0.5).abs() < 1e-5 && (rs[3] - 0.5).abs() < 1e-5);

    let mut words = vec![AlignedWord {
        text: "hi".into(),
        start: 0.12,
        end: 0.25,
        tag: Some(0),
    }];
    refine_word_timestamps(&mut words, &[(0.10, 0.40)], 0.04, 12);
    assert!((words[0].start - 0.10).abs() < 1e-9 && (words[0].end - 0.40).abs() < 1e-9);
}
