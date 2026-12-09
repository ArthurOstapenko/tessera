//! Synthetic lowering, streaming, multi-slot, and encode parity tests for `modded_dac`.

use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Cache, Device, Pick, Pins, Recipe, Settings};
use tessera_models_encoders::modded_dac::{
    BATCH, Config, FRAMES, RvqStage, RvqWeights, STRIDE, causal_conv_ids, decode_program,
    encode_program, f32_to_s16, offset_codes, rvq_encode, slot_axes, tail_conv_ids,
};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_testkit::{Noise, max_abs_diff, weights};

fn host_settings() -> Settings {
    Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    }
}

fn f32_device(settings: &Settings) -> Device {
    let recipe = Recipe {
        pins: Pins::default().activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    Device::guess(settings).with(&recipe)
}

fn dil_tensors(cfg: &Config, len: usize) -> [Tensor; 3] {
    std::array::from_fn(|r| {
        Tensor::u32(
            vec![len, 7],
            causal_conv_ids(len, 7, cfg.dilations[r] as usize),
        )
    })
}

fn axis_tensors(slots: &[usize], pos: &[u32], stride: usize, scale: usize) -> (Tensor, Tensor) {
    let (s, p) = slot_axes(slots, pos, stride, scale);
    let rows = s.len();
    (Tensor::u32(vec![rows], s), Tensor::u32(vec![rows], p))
}

fn make_codes(cfg: &Config, frames: usize, seed: u32) -> Vec<i32> {
    let nq = cfg.codebooks as usize;
    let mut out = Vec::with_capacity(frames * nq);
    for f in 0..frames {
        for q in 0..nq {
            let vocab = if q == 0 {
                cfg.semantic_vocab
            } else {
                cfg.acoustic_vocab
            };
            let v = ((f as u32 * 31 + q as u32 * 17 + seed * 13) % vocab as u32) as i32;
            out.push(v);
        }
    }
    out
}

struct TestDecoder {
    cfg: Config,
    graph: tessera_graph::Graph,
    runner: Box<dyn Run>,
    device: Device,
    plans: Cache,
    slot_pos: Vec<u32>,
    slot_state: Vec<Vec<f32>>,
}

impl TestDecoder {
    fn open(cfg: Config, max_slots: usize, max_stride: usize, stored: &[Tensor]) -> Self {
        let graph = decode_program(&cfg, max_slots, max_stride);
        let settings = host_settings();
        let device = f32_device(&settings);
        let mut plans = Cache::default();
        let init = [
            (tessera_graph::DimName::Context, cfg.context_bound),
            (BATCH, 1),
            (STRIDE, 1),
        ];
        let plan = plans.lower(&graph, 0, &init, &device).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in stored.iter().enumerate() {
            runner.load(i as u32, w.view()).unwrap();
        }
        Self {
            slot_pos: vec![0; max_slots],
            slot_state: vec![vec![0.0; cfg.state_floats()]; max_slots],
            cfg,
            graph,
            runner,
            device,
            plans,
        }
    }

    fn reset(&mut self, slot: usize) {
        self.slot_pos[slot] = 0;
        self.slot_state[slot].fill(0.0);
    }

    fn decode(&mut self, slots: &[usize], codes: &[i32], stride: usize) -> Vec<f32> {
        let m = slots.len();
        let nq = self.cfg.codebooks as usize;
        let state_len = self.cfg.state_floats();
        let sizes = [
            (tessera_graph::DimName::Context, self.cfg.context_bound),
            (BATCH, m as u64),
            (STRIDE, stride as u64),
        ];
        let (plan, _) = self
            .plans
            .upto_shared(&self.graph, 0, &sizes, &[], &self.device)
            .unwrap();
        self.runner.replan_shared(plan).unwrap();

        let codes_t = Tensor::u32(vec![m, stride, nq], offset_codes(&self.cfg, codes));
        let (s1, p1) = axis_tensors(slots, &self.slot_pos, stride, 1);
        let (s2, p2) = axis_tensors(slots, &self.slot_pos, stride, 2);
        let (s4, p4) = axis_tensors(slots, &self.slot_pos, stride, 4);
        let mut st_buf = Vec::with_capacity(m * state_len);
        for &s in slots {
            st_buf.extend_from_slice(&self.slot_state[s]);
        }
        let st_t = Tensor::f32(vec![m, state_len], st_buf);
        let [ids0, ids1, ids2] = dil_tensors(&self.cfg, stride * self.cfg.frame_samples());
        let up_len = stride * (self.cfg.frame_samples() / self.cfg.dec_strides[3] as usize);
        let ids_k2 = Tensor::u32(vec![up_len, 2], causal_conv_ids(up_len, 2, 1));
        let tail_len = m * self.cfg.tail_ids_per_batch();
        let tail_ids = Tensor::u32(vec![tail_len], tail_conv_ids(&self.cfg, m, stride));
        let inputs = [
            codes_t, s1, p1, s2, p2, s4, p4, st_t, ids0, ids1, ids2, ids_k2, tail_ids,
        ];
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let outs = self.runner.run(&views).unwrap();
        let next = outs[1].floats().unwrap();
        for (i, &s) in slots.iter().enumerate() {
            self.slot_state[s].copy_from_slice(&next[i * state_len..(i + 1) * state_len]);
            self.slot_pos[s] += stride as u32;
        }
        outs[0].floats().unwrap().to_vec()
    }
}

/// Lowered decoder matches interpreter and streaming matches whole sequence.
#[test]
fn decode_streaming_parity() {
    let cfg = Config::small();
    let nq = cfg.codebooks as usize;
    let hop = cfg.frame_samples();
    let graph = decode_program(&cfg, 3, 8);
    let mut noise = Noise(42);
    let stored = weights(&graph, &mut noise);

    let codes_a = make_codes(&cfg, 8, 1);
    let codes_b = make_codes(&cfg, 8, 7);

    // Whole-sequence decode on interpreter vs lowered CPU runner.
    let mut store = Store::default();
    let state0 = Tensor::f32(vec![1, cfg.state_floats()], vec![0.0; cfg.state_floats()]);
    let (s1, p1) = axis_tensors(&[0], &[0], 8, 1);
    let (s2, p2) = axis_tensors(&[0], &[0], 8, 2);
    let (s4, p4) = axis_tensors(&[0], &[0], 8, 4);
    let [ids0, ids1, ids2] = dil_tensors(&cfg, 8 * hop);
    let up_len = 8 * (hop / cfg.dec_strides[3] as usize);
    let ids_k2 = Tensor::u32(vec![up_len, 2], causal_conv_ids(up_len, 2, 1));
    let tail_len = cfg.tail_ids_per_batch();
    let tail_ids = Tensor::u32(vec![tail_len], tail_conv_ids(&cfg, 1, 8));
    let interp_in = [
        Tensor::u32(vec![1, 8, nq], offset_codes(&cfg, &codes_a)),
        s1,
        p1,
        s2,
        p2,
        s4,
        p4,
        state0,
        ids0,
        ids1,
        ids2,
        ids_k2,
        tail_ids,
    ];
    let want_whole = run_kept(&graph, &stored, &mut store, 0, &interp_in).unwrap();

    let mut dec = TestDecoder::open(cfg.clone(), 3, 8, &stored);
    let got_whole = dec.decode(&[0], &codes_a, 8);
    let err_interp = max_abs_diff(&got_whole, want_whole[0].floats().unwrap());
    assert!(err_interp < 1e-4, "runner vs interp off by {err_interp:e}");

    // Streaming strides on reset slot 0 vs whole-sequence.
    dec.reset(0);
    let mut streamed = Vec::with_capacity(8 * hop);
    let mut at = 0usize;
    for st in [1usize, 1, 2, 4] {
        let chunk = dec.decode(&[0], &codes_a[at * nq..(at + st) * nq], st);
        streamed.extend_from_slice(&chunk);
        at += st;
    }
    let err_stream = max_abs_diff(&streamed, &got_whole);
    assert!(err_stream < 1e-4, "streamed vs whole off by {err_stream:e}");
    let s16_whole = f32_to_s16(&got_whole);
    let s16_stream = f32_to_s16(&streamed);
    let max_lsb = s16_whole
        .iter()
        .zip(&s16_stream)
        .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
        .max()
        .unwrap();
    assert!(max_lsb <= 1, "streamed vs whole LSB diff = {max_lsb}");

    // Reference decode for utterance B on slot 1.
    dec.reset(1);
    let ref_b = dec.decode(&[1], &codes_b, 8);

    // Batched decode on slots 0 and 2.
    dec.reset(0);
    dec.reset(2);
    let mut got_a = Vec::with_capacity(8 * hop);
    let mut got_b = Vec::with_capacity(8 * hop);
    let mut at = 0usize;
    for st in [1usize, 1, 2, 4] {
        let mut batch_codes = Vec::with_capacity(2 * st * nq);
        batch_codes.extend_from_slice(&codes_a[at * nq..(at + st) * nq]);
        batch_codes.extend_from_slice(&codes_b[at * nq..(at + st) * nq]);
        let pcm = dec.decode(&[0, 2], &batch_codes, st);
        got_a.extend_from_slice(&pcm[..st * hop]);
        got_b.extend_from_slice(&pcm[st * hop..]);
        at += st;
    }
    assert!(max_abs_diff(&got_a, &got_whole) < 1e-4);
    assert!(max_abs_diff(&got_b, &ref_b) < 1e-4);
}

/// Lowered encoder matches interpreter and RVQ produces valid codes.
#[test]
fn encode_and_rvq_parity() {
    let cfg = Config::small();
    let hop = cfg.frame_samples();
    let frames = 4usize;
    let graph = encode_program(&cfg, 8);
    let mut noise = Noise(99);
    let stored = weights(&graph, &mut noise);

    let pcm_vals: Vec<f32> = (0..frames * hop)
        .map(|i| ((i as f32) * 0.11).sin() * 0.5)
        .collect();
    let enc_pos = Tensor::u32(vec![4 * frames], (0..(4 * frames) as u32).collect());
    let [ids0, ids1, ids2] = dil_tensors(&cfg, frames * hop);
    let ids_k3 = Tensor::u32(vec![4 * frames, 3], causal_conv_ids(4 * frames, 3, 1));
    let inputs = [
        Tensor::f32(vec![frames, hop], pcm_vals),
        Tensor::f32(vec![1], vec![0.0]),
        enc_pos,
        ids0,
        ids1,
        ids2,
        ids_k3,
    ];
    let want = run(&graph, &stored, 0, &inputs).unwrap();

    let settings = host_settings();
    let device = f32_device(&settings);
    let plan = tessera_lower::lower(&graph, 0, &[(FRAMES, frames as u64)], &device).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    for (i, w) in stored.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
    assert!(diff < 1e-4, "encoder runner vs interp off by {diff:e}");

    // Exercise RVQ encoding over the emitted latents.
    let d = cfg.latent as usize;
    let dim = cfg.codebook_dim as usize;
    let mut stages = Vec::new();
    for q in 0..cfg.codebooks as usize {
        let vocab = if q == 0 {
            cfg.semantic_vocab as usize
        } else {
            cfg.acoustic_vocab as usize
        };
        let offset = if q == 0 {
            0
        } else {
            cfg.semantic_vocab as usize + (q - 1) * cfg.acoustic_vocab as usize
        };
        let w = (0..dim * d)
            .map(|i| ((i + q) as f32 * 0.07).sin() * 0.2)
            .collect();
        let b = vec![0.0; dim];
        let cb: Vec<f32> = (0..vocab * dim)
            .map(|i| ((i + q * 5) as f32 * 0.13).cos())
            .collect();
        stages.push(RvqStage::from_raw(w, b, &cb, vocab, dim, offset));
    }
    let proj = vec![0.01f32; cfg.total_codes() as usize * d];
    let rvq = RvqWeights {
        stages,
        projected_codes: proj,
        latent: d,
        codebook_dim: dim,
    };
    let codes = rvq_encode(&rvq, got[0].floats().unwrap(), frames);
    assert_eq!(codes.len(), frames * cfg.codebooks as usize);
    for (i, &c) in codes.iter().enumerate() {
        let hi = if i % cfg.codebooks as usize == 0 {
            cfg.semantic_vocab as i32
        } else {
            cfg.acoustic_vocab as i32
        };
        assert!((0..hi).contains(&c), "code {c} out of 0..{hi}");
    }
}
