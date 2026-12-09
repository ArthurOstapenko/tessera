//! Synthetic graph, streaming invariance, and mel tests for Qwen3-TTS codec.

use std::cell::Cell;
use tessera_graph::{DimName, Graph, PathSeg, verify};
use tessera_interp::{Store, Tensor, bind, run, run_kept};
use tessera_models_encoders::qwen3_tts_codec::{
    BATCH, CodebookTable, CodecConfig, FRAMES, MEL_BINS, STRIDE, SpeakerConfig, SplitRvq,
    causal_ids, decode_program, down_ids, encode_program, f32_to_s16, mel_24k, offset_codes,
    reflect_ids, rvq_encode, slot_axes, speaker_program, tail_conv_ids,
};

fn synth_weights(g: &Graph, seed: u64) -> Vec<Tensor> {
    let state = Cell::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let next = || {
        let mut s = state.get();
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        state.set(s);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1
    };
    bind(g, |path| {
        let name = PathSeg::dotted(path);
        let w = g.weights.iter().find(|w| w.path == path)?;
        let len: usize =
            w.ty.shape
                .0
                .iter()
                .map(|d| d.value(&g.dims, &|_| None).expect("const weight dim") as usize)
                .product();
        let data: Vec<f32> = if name.ends_with(".exp_alpha") || name.ends_with(".inv_exp_beta") {
            (0..len).map(|_| 0.8 + next().abs()).collect()
        } else if name.contains("norm.weight") {
            vec![1.0; len]
        } else {
            (0..len).map(|_| next()).collect()
        };
        Some(Tensor::f32(vec![len], data))
    })
    .expect("bind synthetic weights")
}

#[test]
fn decode_streams_invariantly() {
    let cfg = CodecConfig::small();
    let g = decode_program(&cfg, 2, 4);
    verify(&g).expect("decode graph typechecks");
    assert!(g.dims.iter().any(|d| d.name == BATCH));
    assert!(g.dims.iter().any(|d| d.name == STRIDE));

    let weights = synth_weights(&g, 17);
    let hop = cfg.frame_samples();
    let nq = cfg.codebooks as usize;
    let codes_all: Vec<i32> = (0..4 * nq)
        .map(|i| (i % cfg.codebook_size as usize) as i32)
        .collect();

    let run_dec = |store: &mut Store, state: Vec<f32>, pos: u32, codes: &[i32], stride: usize| {
        let (s1, p1) = slot_axes(&[0], &[pos], stride, 1);
        let (s2, p2) = slot_axes(&[0], &[pos], stride, 2);
        let (s4, p4) = slot_axes(&[0], &[pos], stride, 4);
        let id_len = stride * hop;
        let up_len = stride * (hop / cfg.dec_rates[3] as usize);
        let tail_len = cfg.tail_ids_per_batch();
        let inputs = [
            Tensor::u32(vec![1, stride, nq], offset_codes(&cfg, codes)),
            Tensor::u32(vec![s1.len()], s1),
            Tensor::u32(vec![p1.len()], p1),
            Tensor::u32(vec![s2.len()], s2),
            Tensor::u32(vec![p2.len()], p2),
            Tensor::u32(vec![s4.len()], s4),
            Tensor::u32(vec![p4.len()], p4),
            Tensor::f32(vec![1, cfg.state_floats()], state),
            Tensor::u32(vec![stride, 3], causal_ids(stride, 3, 1)),
            Tensor::u32(
                vec![id_len, 7],
                causal_ids(id_len, 7, cfg.dilations[0] as usize),
            ),
            Tensor::u32(
                vec![id_len, 7],
                causal_ids(id_len, 7, cfg.dilations[1] as usize),
            ),
            Tensor::u32(
                vec![id_len, 7],
                causal_ids(id_len, 7, cfg.dilations[2] as usize),
            ),
            Tensor::u32(vec![up_len, 2], causal_ids(up_len, 2, 1)),
            Tensor::u32(vec![tail_len], tail_conv_ids(&cfg, 1, stride)),
        ];
        let outs = run_kept(&g, &weights, store, 0, &inputs).expect("run decode");
        (
            outs[0].floats().expect("pcm").to_vec(),
            outs[1].floats().expect("state").to_vec(),
        )
    };

    let mut full_store = Store::default();
    let (full_pcm, _) = run_dec(
        &mut full_store,
        vec![0.0; cfg.state_floats()],
        0,
        &codes_all,
        4,
    );

    let mut stream_store = Store::default();
    let mut st = vec![0.0; cfg.state_floats()];
    let mut stream_pcm = Vec::new();
    let mut at = 0usize;
    for stride in [1usize, 1, 2] {
        let (chunk, next) = run_dec(
            &mut stream_store,
            st,
            at as u32,
            &codes_all[at * nq..(at + stride) * nq],
            stride,
        );
        stream_pcm.extend_from_slice(&chunk);
        st = next;
        at += stride;
    }

    assert_eq!(full_pcm.len(), 4 * hop);
    let max_diff = full_pcm
        .iter()
        .zip(&stream_pcm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "streaming drift {max_diff}");
    assert_eq!(f32_to_s16(&full_pcm).len(), 4 * hop);
}

#[test]
fn encode_and_rvq() {
    let cfg = CodecConfig::small();
    let g = encode_program(&cfg, 4);
    verify(&g).expect("encode graph typechecks");
    assert!(g.dims.iter().any(|d| d.name == FRAMES));

    let weights = synth_weights(&g, 29);
    let hop = cfg.frame_samples();
    let frames = 2usize;
    let pcm: Vec<f32> = (0..frames * hop).map(|i| (i as f32 * 0.05).sin()).collect();
    let outs = run(
        &g,
        &weights,
        0,
        &[
            Tensor::f32(vec![frames, hop], pcm),
            Tensor::f32(vec![1], vec![0.0]),
            Tensor::u32(vec![2 * frames], (0..(2 * frames) as u32).collect()),
            Tensor::u32(vec![frames * hop, 3], causal_ids(frames * hop, 3, 1)),
            Tensor::u32(vec![frames, 4], down_ids(frames)),
        ],
    )
    .expect("run encode");
    let latent = outs[0].floats().expect("latent");
    assert_eq!(latent.len(), frames * cfg.enc_hidden as usize);

    let (h, d, v) = (
        cfg.enc_hidden as usize,
        cfg.vq_dim as usize,
        cfg.codebook_size as usize,
    );
    let cb = CodebookTable::from_ema(
        &(0..v * d)
            .map(|i| (i as f32 * 0.01).sin())
            .collect::<Vec<_>>(),
        &vec![1.0; v],
        v,
        d,
    );
    let rvq = SplitRvq {
        hidden: h,
        vq_dim: d,
        sem_proj: vec![0.1; d * h],
        sem_cb: cb.clone(),
        aco_proj: vec![0.1; d * h],
        aco_cbs: vec![cb; (cfg.codebooks - 1) as usize],
    };
    let codes = rvq_encode(&rvq, latent, frames);
    assert_eq!(codes.len(), frames * cfg.codebooks as usize);
    assert!(codes.iter().all(|&c| (0..v as i32).contains(&c)));
}

#[test]
fn speaker_and_mel() {
    let cfg = SpeakerConfig::small();
    let g = speaker_program(&cfg, 16);
    verify(&g).expect("speaker graph typechecks");
    assert!(!g.dims.iter().any(|d| d.name == DimName::Seqs));

    let weights = synth_weights(&g, 41);
    let frames = 6usize;
    let mels: Vec<f32> = (0..frames * cfg.mel_dim as usize)
        .map(|i| (i as f32 * 0.03).cos())
        .collect();
    let outs = run(
        &g,
        &weights,
        0,
        &[
            Tensor::f32(vec![frames, cfg.mel_dim as usize], mels),
            Tensor::u32(vec![frames, 5], reflect_ids(frames, 5, 1)),
            Tensor::u32(vec![frames, 3], reflect_ids(frames, 3, 2)),
            Tensor::u32(vec![frames, 3], reflect_ids(frames, 3, 3)),
            Tensor::u32(vec![frames, 3], reflect_ids(frames, 3, 4)),
        ],
    )
    .expect("run speaker");
    let emb = outs[0].floats().expect("emb");
    assert_eq!(emb.len(), cfg.enc_dim as usize);
    assert!(emb.iter().all(|v| v.is_finite()));

    let wav: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.02).sin() * 0.5).collect();
    let (mel, n_frames) = mel_24k(&wav);
    assert_eq!(n_frames, 9);
    assert_eq!(mel.len(), n_frames * MEL_BINS);
    assert!(mel.iter().all(|v| v.is_finite()));
}
