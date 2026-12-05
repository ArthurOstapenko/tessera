//! Helpers for tests that open engines on small graphs.

use crate::comm::{Sockets, Transport};
use crate::{
    Batch, Engine, Event, Fair, Place, PleConfig, PleRowFormat, PleShard, PleTable, Recipe,
    Request, Row,
};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;
use tessera_graph::{Bf16, E4M3, Graph, Parts};
use tessera_interp::Tensor;
use tessera_lower::{Cluster, Pick, Settings, Weight};
use tessera_testkit::{Noise, tcp_pair, tcp_timeouts, weights};

pub fn row(slot: u32, token: u32, position: u32) -> Row {
    Row {
        slot,
        token,
        position,
    }
}

pub fn step_feeds(rows: &[Row]) -> Vec<Tensor> {
    let col = |of: fn(&Row) -> u32| Tensor::u32(vec![rows.len()], rows.iter().map(of).collect());
    vec![col(|r| r.token), col(|r| r.position), col(|r| r.slot)]
}

pub fn host_settings() -> Settings {
    Settings {
        backend: Pick::Host,
        ..Settings::default()
    }
}

pub fn req(tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        tokens: tokens.to_vec(),
        max_tokens,
        ..Request::default()
    }
}

pub fn collect_ids(events: &[Event]) -> Vec<u32> {
    let mut out = Vec::new();
    for e in events {
        if let Event::Token(id) = e {
            out.push(*id);
        }
    }
    out
}

pub fn gen_events(engine: &mut Engine, request: Request) -> Vec<Event> {
    let mut out = Vec::new();
    engine.generate(request, &mut |e| out.push(e)).unwrap();
    out
}

pub fn gen_ids(engine: &mut Engine, request: Request) -> Vec<u32> {
    collect_ids(&gen_events(engine, request))
}

pub fn float_weights(g: &Graph, seed: u64) -> Vec<Weight> {
    weights(g, &mut Noise(seed))
        .into_iter()
        .map(Weight::Floats)
        .collect()
}

pub fn zero_last(w: &mut [Tensor]) {
    let last = w.last_mut().unwrap();
    *last = Tensor::f32(last.shape.clone(), vec![0.0; last.len()]);
}

pub fn open_engine(g: &Graph, w: &[Tensor], ctx: usize, recipe: &Recipe, s: &Settings) -> Engine {
    let mut engine = Engine::open(g.clone(), ctx, recipe, s).unwrap();
    let stored: Vec<Weight> = w.iter().cloned().map(Weight::Floats).collect();
    engine.load(&stored).unwrap();
    engine
}

pub fn open_target(g: &Graph, w: &[Tensor], ctx: usize, s: &Settings) -> Engine {
    open_engine(g, w, ctx, &Recipe::default(), s)
}

pub fn two_place(moe_tp: bool) -> Place {
    Place::new(Cluster::two("a", "b"), Parts::even(2)).with_moe_tp(moe_tp)
}

pub fn loopback_links() -> [[Sockets; 2]; 2] {
    let wait = Duration::from_secs(20);
    std::array::from_fn(|_| {
        let (a, b) = tcp_pair().unwrap();
        tcp_timeouts(&a, wait).unwrap();
        tcp_timeouts(&b, wait).unwrap();
        [
            Sockets::over(0, vec![None, Some(a)]).unwrap(),
            Sockets::over(1, vec![Some(b), None]).unwrap(),
        ]
    })
}

pub fn open_ranked_target<C: Transport + 'static>(
    g: Graph,
    ctx: usize,
    settings: &Settings,
    place: Place,
    (sums, control): (Box<dyn Transport>, C),
    w: &[Weight],
) -> Engine {
    let mut engine = Engine::open_ranked(
        g,
        ctx,
        (&Recipe::default(), settings),
        place,
        sums,
        Box::new(control),
    )
    .unwrap();
    engine.load(w).unwrap();
    engine
}

/// Builds a toy decoder stepper graph and deterministic float weights.
pub fn toy_decoder(seqs: u64, ctx: u64, seed: u64) -> (Graph, Vec<Tensor>) {
    let graph = tessera_models::decoder::stepper::<
        tessera_trace::Norm,
        tessera_models::shared::Swiglu,
    >(&tessera_models::decoder::Config::toy(seqs, ctx));
    let w = weights(&graph, &mut Noise(seed));
    (graph, w)
}

/// Runs one request with prefix reuse.
pub fn run_reuse(
    engine: &mut Engine,
    prompt: &[u32],
    max_tokens: usize,
) -> (Vec<u32>, Option<usize>) {
    let (tx, rx) = std::sync::mpsc::channel();
    let mut batch = Batch::new(engine, Box::new(Fair));
    batch.reuse();
    batch.submit(
        req(prompt, max_tokens),
        Box::new(move |ev| {
            let _ = tx.send(ev);
            true
        }),
    );
    while batch.step().unwrap() {}
    drop(batch);
    let (mut toks, mut kept) = (Vec::new(), None);
    for ev in rx {
        match ev {
            Event::Token(id) => toks.push(id),
            Event::Kept(n) if kept.is_none() => kept = Some(n),
            _ => {}
        }
    }
    (toks, kept)
}

/// Submits `tokens` to `batch` and collects all events.
pub fn batch_events(batch: &mut Batch, tokens: &[u32], max_tokens: usize) -> Vec<Event> {
    let (tx, rx) = std::sync::mpsc::channel();
    batch.submit(
        req(tokens, max_tokens),
        Box::new(move |e| tx.send(e).is_ok()),
    );
    while batch.step().unwrap() {}
    rx.try_iter().collect()
}

/// First kept prefix count reported in `events`.
pub fn kept_k(events: &[Event]) -> Option<usize> {
    events.iter().find_map(|e| match *e {
        Event::Kept(k) => Some(k),
        _ => None,
    })
}

/// Greedy argmax id per row of `[rows, vocab]` logits.
pub fn argmax_rows(logits: &[f32], vocab: usize) -> Vec<u32> {
    logits
        .chunks_exact(vocab)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        })
        .collect()
}

/// A small single-table PLE file and its config.
pub fn ple_table() -> (std::path::PathBuf, PleConfig) {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = tessera_testkit::scratch(&format!("{}-ple-test", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("ple-{id}.bin"));
    let rows = 128usize;
    let row_dim = 1usize;
    let mut bytes = Vec::with_capacity(rows * row_dim * 2);
    for r in 0..rows {
        let v = ((r as f32) * 0.037).sin() * 0.2;
        bytes.extend_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(&bytes).unwrap();
    let table = PleTable {
        shards: vec![PleShard::new(path.clone(), 0, rows as u64)],
        format: PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
    };
    let cfg = PleConfig::single(table, 15, row_dim, 64);
    (path, cfg)
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> PleConfig {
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
            shards: vec![PleShard::new(path, 0, total_rows as u64)],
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
