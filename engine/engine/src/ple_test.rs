use crate::testing::{engram_tables, ple_table, row};
use crate::{PleConfig, PleRowFormat, PleShard, PleStore, PleTable, Row};
use tessera_graph::{Bf16, E4M3};

#[test]
fn ple_slot_reuse() {
    let (_, cfg) = ple_table();
    let fresh = [row(0, 5, 0), row(0, 7, 1)];
    let want = PleStore::open(cfg.clone())
        .unwrap()
        .fill(&fresh, 2)
        .unwrap();
    let mut reused = PleStore::open(cfg).unwrap();
    reused.fill(&[row(0, 3, 0)], 1).unwrap();
    let got = reused.fill(&fresh, 2).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    // FP8 E4M3 PLE table read at a non-zero file offset.
    let dir = tessera_testkit::scratch(&format!("{}-ple-fp8", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fp8_path = dir.join("ple_fp8.bin");
    let mut raw = vec![0xAAu8; 32];
    for r in 0..128usize {
        raw.push(E4M3::from((r % 16) as f32 * 0.25).0);
    }
    std::fs::write(&fp8_path, &raw).unwrap();
    let fp8_cfg = PleConfig::single(
        PleTable {
            shards: vec![PleShard::new(fp8_path.clone(), 32, 128)],
            format: PleRowFormat::Fp8(0.5),
            multipliers: vec![100003, 200003, 300007],
            offsets: (0..16).map(|h| h * 8).collect(),
            vocab_sizes: vec![8; 16],
            token_map: None,
        },
        15,
        1,
        32,
    );
    let mut store = PleStore::open(fp8_cfg).unwrap();
    let mut ids = [0u64; 16];
    store.hash_token(&[5], &mut ids);
    let out = store.fill(&[row(0, 5, 0)], 1).unwrap();
    let expected: Vec<f32> = ids
        .iter()
        .map(|&id| f32::from(E4M3(raw[32 + id as usize])) * 0.5)
        .collect();
    assert_eq!(out.floats().unwrap(), expected);
    let _ = std::fs::remove_file(fp8_path);
}

#[test]
fn ple_hash_orders() {
    let (_, base) = ple_table();
    let mut cfg = base.clone();
    cfg.tables[0].multipliers = vec![3, 5, 7, 11];
    cfg.tables[0].offsets = vec![0, 10, 20, 30, 40, 50];
    cfg.tables[0].vocab_sizes = vec![7, 9, 7, 9, 7, 9];
    let store = PleStore::open(cfg).unwrap();
    // The 4-gram reaches back to the EOS.
    let mut ids = [0u64; 6];
    store.hash_token(&[15, 4, 6, 8], &mut ids);
    let two = (8 * 3) ^ (6 * 5);
    let three = two ^ (4 * 7);
    let four = three ^ (15 * 11);
    let want = [two, two, three, three, four, four].map(|m: i64| m as u64);
    let got: Vec<u64> = (0..6)
        .map(|h| ids[h] - [0, 10, 20, 30, 40, 50][h])
        .collect();
    let sizes = [7, 9, 7, 9, 7, 9];
    assert_eq!(got, (0..6).map(|h| want[h] % sizes[h]).collect::<Vec<_>>());
    let mut uneven = base;
    uneven.tables[0].offsets = vec![0; 5];
    uneven.tables[0].vocab_sizes = vec![1; 5];
    assert!(PleStore::open(uneven).is_err());
}

#[test]
fn engram_row_scale() {
    let dir = tessera_testkit::scratch(&format!("{}-hy4-ple", std::process::id()));
    let cfg = engram_tables(&dir, 2);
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
        let bytes = std::fs::read(&tbl.shards[0].path).unwrap();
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
fn direct_token_table() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-direct", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("embed_f32.bin");
    let mut raw = Vec::new();
    for tok in 0..4u32 {
        for d in 0..3u32 {
            raw.extend_from_slice(&((tok * 10 + d) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let cfg = crate::PleConfig::direct(f32_path, 0, crate::PleRowFormat::F32, 4, 3, 8);
    let mut store = crate::PleStore::open(cfg).unwrap();
    let rows = [row(0, 2, 0), row(0, 0, 1), row(0, 3, 2)];
    let got = store.fill(&rows, 4).unwrap();
    let vals = got.floats().unwrap();
    assert_eq!(&vals[0..3], &[20.0, 21.0, 22.0]);
    assert_eq!(&vals[3..6], &[0.0, 1.0, 2.0]);
    assert_eq!(&vals[6..9], &[30.0, 31.0, 32.0]);
    assert_eq!(&vals[9..12], &[30.0, 31.0, 32.0]);
    let by_tok = store.fill_tokens(&[1, 3], 3).unwrap();
    let tv = by_tok.floats().unwrap();
    assert_eq!(&tv[0..3], &[10.0, 11.0, 12.0]);
    assert_eq!(&tv[3..6], &[30.0, 31.0, 32.0]);
    assert_eq!(&tv[6..9], &[30.0, 31.0, 32.0]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_parallel_spans() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-spans", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("embed_20k.bin");
    // 20,480 rows at stride 300 exceed `COALESCE_BYTES`.
    let vocab = 20480u32;
    let mut raw = Vec::with_capacity((vocab as usize) * 16);
    for tok in 0..vocab {
        for d in 0..4u32 {
            raw.extend_from_slice(&((tok * 7 + d) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let cfg = PleConfig::direct(f32_path, 0, PleRowFormat::F32, vocab as usize, 4, 16);
    let c0: Vec<Row> = (0..64u32).map(|p| row(0, p * 300 + 1, p)).collect();
    let c1: Vec<Row> = (0..64u32).map(|p| row(0, p * 300 + 101, 64 + p)).collect();
    let check = |vals: &[f32], add: u32| {
        for p in 0..64usize {
            let tok = (p as u32) * 300 + add;
            for d in 0..4usize {
                assert_eq!(vals[p * 4 + d], (tok * 7 + d as u32) as f32);
            }
        }
    };
    let mut store = PleStore::open(cfg.clone()).unwrap();
    check(store.fill(&c0, 64).unwrap().floats().unwrap(), 1);
    let mut want_id = [0u64; 1];
    PleStore::open(cfg)
        .unwrap()
        .hash_token(&[1234], &mut want_id);
    store.set_hint(c1.clone());
    store.start_hint(|n| n);
    let mut got_id = [0u64; 1];
    store.hash_token(&[1234], &mut got_id);
    assert_eq!(got_id, want_id);
    check(store.fill(&c1, 64).unwrap().floats().unwrap(), 101);
    store.hash_token(&[1234], &mut got_id);
    assert_eq!(got_id, want_id);
    assert!(store.fill(&[row(0, vocab - 1, 128)], 1).is_ok());
    let short_path = dir.join("short.bin");
    std::fs::write(&short_path, vec![0u8; 32]).unwrap();
    let short_cfg = PleConfig::direct(short_path, 0, PleRowFormat::F32, vocab as usize, 4, 16);
    assert!(PleStore::open(short_cfg).unwrap().fill(&c0, 64).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_prefetch_rollback() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-rollback", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f32_path = dir.join("ngram_rows.bin");
    let total_rows = 256u32;
    let mut raw = Vec::with_capacity((total_rows as usize) * 16);
    for r in 0..total_rows {
        for d in 0..4u32 {
            raw.extend_from_slice(&((r * 13 + d + 1) as f32).to_le_bytes());
        }
    }
    std::fs::write(&f32_path, &raw).unwrap();
    let mut cfg = PleConfig::single(
        PleTable {
            shards: vec![PleShard::new(f32_path, 0, u64::from(total_rows))],
            format: PleRowFormat::F32,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 64, 128, 192],
            vocab_sizes: vec![61, 59, 53, 47],
            token_map: None,
        },
        0,
        4,
        16,
    );
    cfg.stop_at_eos = false;

    let c0 = [row(0, 10, 0), row(0, 20, 1), row(0, 30, 2), row(0, 40, 3)];
    let spec = [row(0, 99, 4), row(0, 88, 5)];
    // Skip pos 4 so stale history changes the hash.
    let actual = [row(0, 77, 5)];

    let mut clean = PleStore::open(cfg.clone()).unwrap();
    clean.fill(&c0, 4).unwrap();
    let want = clean.fill(&actual, 1).unwrap();

    // Confirm a leaked token at pos 4 changes output.
    let mut polluted = PleStore::open(cfg.clone()).unwrap();
    polluted.fill(&c0, 4).unwrap();
    polluted.fill(&spec[..1], 1).unwrap();
    let leaked = polluted.fill(&actual, 1).unwrap();
    assert_ne!(want.floats().unwrap(), leaked.floats().unwrap());

    let mut pref = PleStore::open(cfg.clone()).unwrap();
    pref.fill(&c0, 4).unwrap();
    pref.set_hint(spec.to_vec());
    pref.start_hint(|n| n);
    let mut ids_during = [0u64; 4];
    let mut ids_ref = [0u64; 4];
    pref.hash_token(&[10, 20, 30], &mut ids_during);
    clean.hash_token(&[10, 20, 30], &mut ids_ref);
    assert_eq!(ids_during, ids_ref);
    let got = pref.fill(&actual, 1).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

fn direct_cfg(
    shards: Vec<PleShard>,
    format: PleRowFormat,
    offsets: Vec<i64>,
    vocab: i64,
) -> PleConfig {
    PleConfig {
        tables: vec![PleTable {
            shards,
            format,
            multipliers: Vec::new(),
            offsets,
            vocab_sizes: vec![vocab],
            token_map: None,
        }],
        pad_token: 0,
        stop_at_eos: false,
        row_dim: 2,
        cache_rows: 32,
    }
}

fn write_bf16_shards(dir: &std::path::Path) -> (Vec<PleShard>, Vec<[f32; 2]>) {
    let counts = [7usize, 13, 12, 9, 15, 8];
    let total: usize = counts.iter().sum();
    let rows: Vec<[f32; 2]> = (0..total)
        .map(|r| {
            [
                f32::from(Bf16::from((r as f32) * 0.125 - 3.0)),
                f32::from(Bf16::from((r as f32) * -0.0625 + 1.5)),
            ]
        })
        .collect();
    let (fa, fb) = (dir.join("a.bin"), dir.join("b.bin"));
    let (mut ba, mut bb) = (vec![0xAAu8; 24], vec![0xAAu8; 16]);
    let (mut shards, mut cur) = (Vec::new(), 0usize);
    for (si, &cnt) in counts.iter().enumerate() {
        let (path, buf) = if si % 2 == 0 {
            (&fa, &mut ba)
        } else {
            (&fb, &mut bb)
        };
        let off = buf.len() as u64;
        for rv in &rows[cur..cur + cnt] {
            for &v in rv {
                buf.extend_from_slice(&Bf16::from(v).0.to_le_bytes());
            }
        }
        buf.extend_from_slice(&[0xAAu8; 20]);
        shards.push(PleShard::new(path.clone(), off, cnt as u64));
        cur += cnt;
    }
    std::fs::write(&fa, &ba).unwrap();
    std::fs::write(&fb, &bb).unwrap();
    (shards, rows)
}

fn write_fp8_pair(
    dir: &std::path::Path,
) -> (std::path::PathBuf, std::path::PathBuf, Vec<u8>, Vec<u8>) {
    let (pa, pb) = (dir.join("fp8_a.bin"), dir.join("fp8_b.bin"));
    let ra: Vec<u8> = (0..16u8)
        .map(|i| E4M3::from((i % 8) as f32 * 0.25 + 0.25).0)
        .collect();
    let rb: Vec<u8> = (0..16u8)
        .map(|i| E4M3::from((i % 8) as f32 * 0.5 + 0.5).0)
        .collect();
    let mut fa = vec![0xEEu8; 8];
    fa.extend_from_slice(&ra);
    let mut fb = vec![0xEEu8; 12];
    fb.extend_from_slice(&rb);
    std::fs::write(&pa, &fa).unwrap();
    std::fs::write(&pb, &fb).unwrap();
    (pa, pb, ra, rb)
}

fn check_sharded_fp8(dir: &std::path::Path) -> std::path::PathBuf {
    let (pa, pb, ra, rb) = write_fp8_pair(dir);
    let cases = [
        (
            PleShard::new(pa.clone(), 8, 8),
            PleShard::new(pb.clone(), 12, 8),
            0.5f32,
            0.5f32,
        ),
        (
            PleShard::new(pa.clone(), 8, 8).with_fp8_scale(0.25),
            PleShard::new(pb, 12, 8).with_fp8_scale(0.75),
            0.25,
            0.75,
        ),
    ];
    let picks = [0u32, 7, 8, 15];
    for (s0, s1, sc0, sc1) in cases {
        let cfg = direct_cfg(vec![s0, s1], PleRowFormat::Fp8(0.5), vec![0], 16);
        let mut fs = PleStore::open(cfg).unwrap();
        let mut want = Vec::new();
        for r in picks {
            let (src, idx, sc) = if r < 8 {
                (&ra, r as usize * 2, sc0)
            } else {
                (&rb, (r as usize - 8) * 2, sc1)
            };
            want.extend([
                f32::from(E4M3(src[idx])) * sc,
                f32::from(E4M3(src[idx + 1])) * sc,
            ]);
        }
        assert_eq!(fs.fill_tokens(&picks, 4).unwrap().floats().unwrap(), want);
        assert_eq!(fs.fill_tokens(&picks, 4).unwrap().floats().unwrap(), want);
        assert_eq!(fs.table_stats(0).1, 0);
    }
    pa
}

fn bad_shard_cfgs(fa: &std::path::Path, pa: &std::path::Path) -> Vec<PleConfig> {
    let s = |p: &std::path::Path, o, r| PleShard::new(p.to_path_buf(), o, r);
    vec![
        direct_cfg(vec![], PleRowFormat::Bf16, vec![0], 8),
        direct_cfg(vec![s(fa, 0, 0)], PleRowFormat::Bf16, vec![0], 8),
        direct_cfg(vec![s(fa, 0, 7)], PleRowFormat::Bf16, vec![0], 8),
        direct_cfg(vec![s(fa, 0, 8)], PleRowFormat::Bf16, vec![-1], 8),
        direct_cfg(
            vec![s(fa, 0, 8).with_fp8_scale(0.5)],
            PleRowFormat::Bf16,
            vec![0],
            8,
        ),
        direct_cfg(
            vec![s(pa, 0, 8).with_fp8_scale(f32::NAN)],
            PleRowFormat::Fp8(0.5),
            vec![0],
            8,
        ),
        direct_cfg(
            vec![s(pa, 0, 8)],
            PleRowFormat::Fp8(f32::INFINITY),
            vec![0],
            8,
        ),
        direct_cfg(
            vec![s(fa, 0, u64::MAX / 4), s(fa, 0, u64::MAX)],
            PleRowFormat::Bf16,
            vec![0],
            8,
        ),
        direct_cfg(vec![s(fa, u64::MAX, 8)], PleRowFormat::Bf16, vec![0], 8),
    ]
}

#[test]
fn ple_sharded_tables() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-sharded", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (shards, rows) = write_bf16_shards(&dir);

    // 6 BF16 shards across 2 files deduplicate to 2 FDs.
    let cfg = PleConfig::single(
        PleTable {
            shards: shards.clone(),
            format: PleRowFormat::Bf16,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 16, 32, 48],
            vocab_sizes: vec![16; 4],
            token_map: None,
        },
        0,
        2,
        128,
    );
    let mut store = PleStore::open(cfg).unwrap();
    assert_eq!(store.table_stats(0).0, 2);
    let seq = [row(0, 5, 0), row(0, 11, 1), row(0, 23, 2), row(0, 41, 3)];
    let mut want = Vec::new();
    for pos in 0..4 {
        let mut ids = [0u64; 4];
        store.hash_token(&[5, 11, 23, 41][..=pos], &mut ids);
        for id in ids {
            want.extend_from_slice(&rows[id as usize]);
        }
    }
    assert_eq!(store.fill(&seq, 4).unwrap().floats().unwrap(), want);
    assert_eq!(store.fill(&seq, 4).unwrap().floats().unwrap(), want);
    assert_eq!(store.table_stats(0).1, 0);

    // Same-file shards coalesce internally but split across gaps.
    let dcfg = direct_cfg(
        vec![shards[0].clone(), shards[2].clone()],
        PleRowFormat::Bf16,
        vec![0],
        19,
    );
    let mut ds = PleStore::open(dcfg.clone()).unwrap();
    assert_eq!(ds.table_stats(0).0, 1);
    assert_eq!(
        ds.fill_tokens(&[1, 4], 2).unwrap().floats().unwrap(),
        [rows[1], rows[4]].concat()
    );
    assert_eq!(ds.table_stats(0).1, 1);
    assert_eq!(
        ds.fill_tokens(&[6, 7], 2).unwrap().floats().unwrap(),
        [rows[6], rows[20]].concat()
    );
    assert_eq!(ds.table_stats(0).1, 2);
    let mut pw = PleStore::open(dcfg).unwrap();
    pw.prewarm_direct().unwrap();
    assert_eq!(
        pw.fill_tokens(&[0, 6, 7, 18], 4).unwrap().floats().unwrap(),
        [rows[0], rows[6], rows[20], rows[31]].concat()
    );
    assert_eq!(pw.table_stats(0).1, 0);

    let pa = check_sharded_fp8(&dir);
    for c in bad_shard_cfgs(&shards[0].path, &pa) {
        assert!(PleStore::open(c).is_err());
    }
    assert!(PleShard::from_file(shards[0].path.clone(), 0, 0).is_err());
    assert!(PleShard::from_file(shards[0].path.clone(), u64::MAX, 4).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
