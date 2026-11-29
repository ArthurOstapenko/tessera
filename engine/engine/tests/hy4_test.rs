//! Hy4 forward vs stepper parity with multi-table Engram PLE.

mod common;

use common::{host_settings, open_target, row};
use std::path::PathBuf;
use tessera_engine::hy4::{Config, Engram, PlainLatent, program, stepper};
use tessera_engine::{Bf16, E4M3, PleConfig, PleRowFormat, PleStore, PleTable, Row, Tensor};
use tessera_testkit::{Noise, weights};

fn make_engram_tables(dir: &std::path::Path, n_tables: usize) -> PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let row_dim = 4usize;
    let stride = 128usize;
    let heads = 4usize;
    let vocab_sizes = vec![7i64, 11, 13, 17];
    let mut offsets = Vec::with_capacity(heads);
    let mut total_rows = 0i64;
    for &v in &vocab_sizes {
        offsets.push(total_rows);
        total_rows += v;
    }
    let mut tables = Vec::with_capacity(n_tables);
    for t in 0..n_tables {
        let path: PathBuf = dir.join(format!("engram_{t}.bin"));
        let mut raw = vec![0u8; total_rows as usize * stride];
        for r in 0..total_rows as usize {
            let off = r * stride;
            let scale = Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01);
            for d in 0..row_dim {
                let v = (((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25;
                raw[off + d] = E4M3::from(v).0;
            }
            raw[off + row_dim..off + row_dim + 2].copy_from_slice(&scale.0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let token_map: Vec<i32> = (0..32).map(|i| (i * 3 + t as i32) % 23).collect();
        tables.push(PleTable {
            path,
            data_offset: 0,
            format: PleRowFormat::Fp8RowScale { stride },
            multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
            offsets: offsets.clone(),
            vocab_sizes: vocab_sizes.clone(),
            token_map: Some(token_map),
        });
    }
    PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

#[test]
fn engram_row_scale() {
    let dir = tessera_testkit::scratch(&format!("{}-hy4-ple", std::process::id()));
    let cfg = make_engram_tables(&dir, 2);
    let mut store = PleStore::open(cfg.clone()).unwrap();

    // Out-of-range token 99 falls back to `pad_token`.
    let seq = [3u32, 31, 7, 99];
    let rows: Vec<Row> = seq
        .iter()
        .enumerate()
        .map(|(p, &tok)| row(0, tok, p as u32))
        .collect();
    let got = store.fill(&rows, rows.len()).unwrap();
    let vals = got.floats().unwrap();
    assert_eq!(got.shape, [4, 2 * 4 * 4]);

    // With `stop_at_eos=false`, `pad_token` does not truncate history.
    let mut ids = [0u64; 8];
    store.hash_token(&[3, 31, 7], &mut ids);
    for (ti, tbl) in cfg.tables.iter().enumerate() {
        let lut = tbl.token_map.as_ref().unwrap();
        let m0 = i64::from(lut[7]) * tbl.multipliers[0];
        let m1 = i64::from(lut[31]) * tbl.multipliers[1];
        let m2 = i64::from(lut[3]) * tbl.multipliers[2];
        let x2 = m0 ^ m1;
        let x3 = x2 ^ m2;
        for h in 0..2 {
            assert_eq!(
                ids[ti * 4 + h],
                (x2.rem_euclid(tbl.vocab_sizes[h]) + tbl.offsets[h]) as u64
            );
        }
        for h in 2..4 {
            assert_eq!(
                ids[ti * 4 + h],
                (x3.rem_euclid(tbl.vocab_sizes[h]) + tbl.offsets[h]) as u64
            );
        }
        let bytes = std::fs::read(&tbl.path).unwrap();
        for h in 0..4 {
            let rid = ids[ti * 4 + h] as usize;
            let raw = &bytes[rid * 128..rid * 128 + 6];
            let scale = f32::from(Bf16(u16::from_le_bytes([raw[4], raw[5]])));
            for d in 0..4 {
                let want = f32::from(E4M3(raw[d])) * scale;
                let got_v = vals[2 * 32 + ti * 16 + h * 4 + d];
                assert_eq!(got_v, want);
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn step_matches_forward_engram() {
    let dir = tessera_testkit::scratch(&format!("{}-hy4-parity", std::process::id()));
    let mut cfg = Config::hy4_small();
    cfg.engram = Some(Engram {
        layers: vec![0, 1],
        heads: 4,
        head_dim: 4,
    });
    let ple_cfg = make_engram_tables(&dir, 2);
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
            common::open_engine(&step, &w, 128, &r, &host_settings())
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
    let mut eng = common::open_engine(&step, &w, 4096, &r, &host_settings());
    assert_eq!(common::gen_ids(&mut eng, common::req(&prompt, 1))[0], want);
}
