//! Hy4 forward vs stepper parity with multi-table Engram PLE.

use tessera_engine::hy4::{Config, Engram, PlainLatent, program, stepper};
use tessera_engine::testing::{engram_tables, host_settings, open_target, row};
use tessera_engine::{PleStore, Row, Tensor};
use tessera_testkit::{Noise, weights};

#[test]
fn step_matches_forward_engram() {
    let dir = tessera_testkit::scratch(&format!("{}-hy4-parity", std::process::id()));
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
        tables: Default::default(),
    });
    let ple_cfg = engram_tables(&dir, 2);
    let fwd = program::<PlainLatent>(&cfg);
    let step = stepper::<PlainLatent>(&cfg);
    let w = weights(&fwd, &mut Noise(17));

    let seq = [1u32, 4, 2, 7, 5, 3];
    let ctx = seq.len();
    let mut ref_ple = PleStore::open(ple_cfg.clone()).unwrap();
    let all_rows: Vec<Row> = seq
        .iter()
        .enumerate()
        .map(|(p, &t)| row(0, t, p as u32))
        .collect();
    let ple_flat = ref_ple.fill(&all_rows, ctx).unwrap();
    let ple_fwd = Tensor::f32(vec![1, ctx, 32], ple_flat.floats().unwrap().to_vec());

    let fwd_out = tessera_interp::run(
        &fwd,
        &w,
        0,
        &[
            Tensor::u32(vec![1, ctx], seq.to_vec()),
            Tensor::u32(vec![1, ctx], (0..ctx as u32).collect()),
            ple_fwd,
        ],
    )
    .unwrap();
    let fwd_logits = fwd_out[0].floats().unwrap();
    let vocab = cfg.stack.vocab as usize;
    let argmax = |t: usize| -> u32 {
        let slice = &fwd_logits[t * vocab..(t + 1) * vocab];
        slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };

    let mut eng = open_target(&step, &w, 16, &host_settings());
    eng.set_ple(PleStore::open(ple_cfg).unwrap());
    let pre = eng.step(&all_rows[..4]).unwrap();
    for (t, &got) in pre.iter().enumerate() {
        assert_eq!(got, argmax(t), "prefill pos {t}");
    }
    for t in 4..ctx {
        let got = eng.step(&all_rows[t..t + 1]).unwrap();
        assert_eq!(got[0], argmax(t), "decode pos {t}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn fwd_argmax(cfg: &Config, w: &[Tensor], seq: &[u32]) -> Vec<u32> {
    let fwd = program::<PlainLatent>(cfg);
    let ctx = seq.len();
    let out = tessera_interp::run(
        &fwd,
        w,
        0,
        &[
            Tensor::u32(vec![1, ctx], seq.to_vec()),
            Tensor::u32(vec![1, ctx], (0..ctx as u32).collect()),
        ],
    )
    .unwrap();
    let logits = out[0].floats().unwrap();
    let v = cfg.stack.vocab as usize;
    (0..ctx)
        .map(|t| {
            logits[t * v..(t + 1) * v]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        })
        .collect()
}

/// Dense and paged group sparse steppers match forward past candidate_topk.
#[test]
fn sparse_step_matches_forward() {
    for (paged, ctx, seed, chunks) in [
        (false, 16usize, 41u64, &[10usize][..]),
        (true, 40usize, 43u64, &[16usize, 16][..]),
    ] {
        let mut cfg = Config::hy4_small_sparse();
        cfg.stack.max_context = if paged { 128 } else { 16 };
        let step = stepper::<PlainLatent>(&cfg);
        let w = weights(&program::<PlainLatent>(&cfg), &mut Noise(seed));
        let seq: Vec<u32> = (0..ctx).map(|i| ((i * 5 + 1) % 31) as u32).collect();
        let want = fwd_argmax(&cfg, &w, &seq);
        let rows: Vec<Row> = seq
            .iter()
            .enumerate()
            .map(|(p, &t)| row(0, t, p as u32))
            .collect();
        let mut eng = if paged {
            let mut r = tessera_engine::Recipe::default();
            r.share_kept(128);
            tessera_engine::testing::open_engine(&step, &w, 128, &r, &host_settings())
        } else {
            open_target(&step, &w, 16, &host_settings())
        };
        let mut at = 0;
        for &n in chunks {
            assert_eq!(eng.step(&rows[at..at + n]).unwrap(), want[at..at + n]);
            at += n;
        }
        for t in at..ctx {
            assert_eq!(eng.step(&rows[t..t + 1]).unwrap()[0], want[t]);
        }
    }
}

/// Fused MLA KV scatter wraps sliding rings cleanly.
#[test]
fn swa_ring_matches_forward() {
    let mut cfg = Config::hy4_small_sparse();
    cfg.stack.max_context = 4096;
    cfg.swa_window = 512;
    cfg.index = None;
    let step = stepper::<PlainLatent>(&cfg);
    assert_eq!(tessera_lower::sliding_ring(&step, 1), Some(2560));
    let w = weights(&program::<PlainLatent>(&cfg), &mut Noise(71));
    let prompt: Vec<u32> = (0..2650).map(|i| (i * 11 + 3) % 31).collect();
    let want = *fwd_argmax(&cfg, &w, &prompt).last().unwrap();
    let mut r = tessera_engine::Recipe::default();
    r.share_kept(4096);
    let mut eng = tessera_engine::testing::open_engine(&step, &w, 4096, &r, &host_settings());
    assert_eq!(
        tessera_engine::testing::gen_ids(&mut eng, tessera_engine::testing::req(&prompt, 1))[0],
        want
    );
}
