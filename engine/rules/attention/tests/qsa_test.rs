//! QSA block indexer parity across interpreter, CPU and GPU backends.

use tessera_attention as _;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, DimName, Graph, Qsa, Role};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, kept, lower};
use tessera_rule_cases::testing::reverse_pages;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, graphs, max_abs_diff};
use tessera_trace::QsaMrope;

const INTER: Option<QsaMrope> = Some(QsaMrope {
    sections: [2, 1, 1],
    interleaved: true,
});
const CONTIG: Option<QsaMrope> = Some(QsaMrope {
    sections: [2, 1, 1],
    interleaved: false,
});

fn qsa_cfg(compress: u32, budget: u32, mrope: Option<QsaMrope>) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope,
        block_cache: None,
    }
}

fn whole_graph(seqs: u64, context: u64, cfg: Qsa) -> Graph {
    attend_graph(seqs, context, None, cfg, false)
}

fn ragged_graph(seqs: u64, context: u64, cfg: Qsa, block_cache: bool) -> Graph {
    attend_graph(seqs, context, Some(context), cfg, block_cache)
}

fn attend_graph(
    seqs: u64,
    context: u64,
    max_rows: Option<u64>,
    cfg: Qsa,
    block_cache: bool,
) -> Graph {
    graphs::qsa_attend(&graphs::QsaAttend {
        seqs,
        context,
        max_rows,
        compress: cfg.compress,
        budget: cfg.budget,
        mrope: cfg.mrope,
        block_cache,
    })
}

/// Picked keys alone, without a turned query.
fn index_graph(seqs: u64, context: u64, cfg: Qsa) -> Graph {
    graphs::qsa_index(&graphs::QsaIndex {
        seqs,
        context,
        max_rows: None,
        row_scale: 1,
        heads: 2,
        dim: 16,
        compress: cfg.compress,
        budget: cfg.budget,
        rotary: cfg.rotary,
        theta: cfg.theta,
        eps: cfg.eps,
        mrope: cfg.mrope,
        block_cache: false,
    })
}

fn mrope_coords(seqs: usize, ctx: usize, diagonal: bool) -> Tensor {
    let mut data = Vec::with_capacity(seqs * ctx * 3);
    for s in 0..seqs {
        for t in 0..ctx {
            let (ct, ch, cw) = if diagonal {
                (t as u32, t as u32, t as u32)
            } else if (2..8).contains(&t) {
                let p = t - 2;
                ((2 + s) as u32, (p / 3 + s) as u32, (p % 3 + 2 * s) as u32)
            } else {
                let p = (t + s * 3) as u32;
                (p, p + 1, p + 2)
            };
            data.extend_from_slice(&[ct, ch, cw]);
        }
    }
    Tensor::u32(vec![seqs, ctx, 3], data)
}

fn weights(g: &Graph, sizes: &[(DimName, u64)], noise: &mut Noise) -> Vec<Tensor> {
    g.weights
        .iter()
        .map(|w| fill(g, &w.ty, sizes, noise).unwrap())
        .collect()
}

fn sample_inputs(g: &Graph, sizes: &[(DimName, u64)], seed: u64) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut noise = Noise(seed);
    let w = weights(g, sizes, &mut noise);
    let ins = g.entries[0]
        .inputs
        .iter()
        .map(|p| match p.role {
            Role::Mrope => mrope_coords(sizes[0].1 as usize, sizes[1].1 as usize, false),
            _ => fill(g, &p.ty, sizes, &mut noise).unwrap(),
        })
        .collect();
    (w, ins)
}

fn slice_rows(t: &Tensor, ctx: usize, pairs: &[(usize, usize)]) -> Tensor {
    let width: usize = t.shape[2..].iter().product();
    let mut shape = vec![pairs.len()];
    shape.extend_from_slice(&t.shape[2..]);
    let at = pairs
        .iter()
        .flat_map(|&(s, p)| (s * ctx + p) * width..(s * ctx + p + 1) * width);
    if t.dtype() == DType::U32 {
        let src = t.indices().unwrap();
        return Tensor::u32(shape, at.map(|i| src[i] as u32).collect());
    }
    let src = t.floats().unwrap();
    Tensor::f32(shape, at.map(|i| src[i]).collect())
}

fn step_feeds(ins: &[Tensor], ctx: usize, chunk: &[(usize, usize)]) -> Vec<Tensor> {
    let mut feeds: Vec<Tensor> = ins[..5].iter().map(|t| slice_rows(t, ctx, chunk)).collect();
    let (slots, positions): (Vec<u32>, Vec<u32>) =
        chunk.iter().map(|&(s, p)| (s as u32, p as u32)).unzip();
    feeds.push(Tensor::u32(vec![chunk.len()], slots));
    feeds.push(Tensor::u32(vec![chunk.len()], positions));
    if let Some(mr) = ins.get(5) {
        feeds.push(slice_rows(mr, ctx, chunk));
    }
    feeds
}

fn check_chunk(
    got: &[Tensor],
    want: &[Tensor],
    ctx: usize,
    picks: usize,
    chunk: &[(usize, usize)],
    tol: f32,
    tag: &str,
) {
    let (got_out, want_out) = (got[0].floats().unwrap(), want[0].floats().unwrap());
    let (got_ids, want_ids) = (got[1].indices().unwrap(), want[1].indices().unwrap());
    for (i, &(s, p)) in chunk.iter().enumerate() {
        assert_eq!(
            &got_ids[i * picks..][..picks],
            &want_ids[(s * ctx + p) * picks..][..picks],
            "{tag} ids ({s}, {p})"
        );
        let off = max_abs_diff(
            &got_out[i * 32..][..32],
            &want_out[(s * ctx + p) * 32..][..32],
        );
        assert!(off < tol, "{tag} ({s}, {p}): off={off}");
    }
}

#[test]
fn qsa_whole_matches_interp() {
    let cases = [
        (10u64, 4u32, None, false),
        (6, 8, None, false),
        (10, 4, None, true),
        (10, 4, INTER, false),
        (10, 4, CONTIG, false),
        (6, 8, INTER, false),
        (10, 4, INTER, true),
    ];
    for (idx, (ctx, budget, mrope, bf16)) in cases.into_iter().enumerate() {
        let g = whole_graph(2, ctx, qsa_cfg(2, budget, mrope));
        let sizes = [(Seqs, 2), (Context, ctx)];
        let (w, ins) = sample_inputs(&g, &sizes, 13 + ctx + idx as u64);
        let want = run(&g, &w, 0, &ins).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        for settings in runs() {
            let mut dev = Device::guess(&settings);
            if bf16 {
                dev = dev.pinned(Pins::all(BF16_FORM));
            }
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let mut runner = open(plan, &settings).unwrap();
            for (i, t) in w.iter().enumerate() {
                runner.load(i as u32, t.view()).unwrap();
            }
            let got = runner.run(&views).unwrap();
            if !bf16 {
                assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
            }
            let tol = if bf16 { 5e-2 } else { 1e-4 };
            let off = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(
                off < tol,
                "ctx={ctx} budget={budget} mrope={mrope:?} bf16={bf16}: off={off}"
            );
        }
    }
    // Diagonal interleaved M-RoPE matches 1D QSA. Distinct coords differ.
    let sizes = [(Seqs, 2), (Context, 10)];
    let g_1d = index_graph(2, 10, qsa_cfg(2, 4, None));
    let g_3d = index_graph(2, 10, qsa_cfg(2, 4, INTER));
    let (w, base_ins) = sample_inputs(&g_1d, &sizes, 97);
    let out_1d = run(&g_1d, &w, 0, &base_ins).unwrap();
    let mut diag_ins = base_ins.clone();
    diag_ins.push(mrope_coords(2, 10, true));
    let mut dist_ins = base_ins;
    dist_ins.push(mrope_coords(2, 10, false));
    let out_diag = run(&g_3d, &w, 0, &diag_ins).unwrap();
    let out_dist = run(&g_3d, &w, 0, &dist_ins).unwrap();
    assert_eq!(out_diag[0].indices().unwrap(), out_1d[0].indices().unwrap());
    assert_ne!(
        out_diag[0].indices().unwrap(),
        out_dist[0].indices().unwrap()
    );
}

#[test]
fn qsa_ragged_matches_whole() {
    let (seqs, ctx) = (2usize, 11usize);
    let span = |a: std::ops::Range<usize>, b: std::ops::Range<usize>| -> Vec<_> {
        a.map(|p| (0, p)).chain(b.map(|p| (1, p))).collect()
    };
    let chunks = [span(0..5, 0..3), span(5..8, 3..8), span(8..11, 8..11)];

    let cases: &[(Option<QsaMrope>, &[&'static dyn kept::Layout])] = &[
        (None, &[kept::DENSE]),
        (INTER, &[kept::DENSE, &kept::PAGED16]),
        (CONTIG, &[kept::DENSE]),
    ];
    for (idx, &(mrope, layouts)) in cases.iter().enumerate() {
        let cfg = qsa_cfg(2, 4, mrope);
        let fwd = whole_graph(seqs as u64, ctx as u64, cfg);
        let step = ragged_graph(seqs as u64, 16, cfg, false);
        let sizes = [(Seqs, seqs as u64), (Context, ctx as u64)];
        let (w, ins) = sample_inputs(&fwd, &sizes, 29 + idx as u64);
        let want = run(&fwd, &w, 0, &ins).unwrap();
        let picks = cfg.picks() as usize;

        let mut store = Store::default();
        for chunk in &chunks {
            let feeds = step_feeds(&ins, ctx, chunk);
            let got = run_kept(&step, &w, &mut store, 0, &feeds).unwrap();
            check_chunk(&got, &want, ctx, picks, chunk, 1e-5, "interp");
        }
        for settings in runs() {
            for &layout in layouts {
                let mut dev = Device::guess(&settings);
                dev.kept = layout;
                let sz = [(Seqs, seqs as u64), (Rows, 8), (Context, 16)];
                let plan = lower(&step, 0, &sz, &dev).unwrap();
                let mut runner = open(plan, &settings).unwrap();
                reverse_pages(runner.as_mut()).unwrap();
                for (i, t) in w.iter().enumerate() {
                    runner.load(i as u32, t.view()).unwrap();
                }
                let tag = format!("{} {}", runner.device(), layout.name());
                for chunk in &chunks[..2] {
                    let feeds = step_feeds(&ins, ctx, chunk);
                    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap();
                    check_chunk(&got, &want, ctx, picks, chunk, 1e-4, &tag);
                }
            }
        }
    }
}

#[test]
fn qsa_cached_matches_interp() {
    for mrope in [None, INTER] {
        let g = ragged_graph(2, 10, qsa_cfg(2, 4, mrope), true);
        let sizes = [(Seqs, 2), (Context, 10), (Rows, 2)];
        let mut rng = Noise(77 + u64::from(mrope.is_some()));
        let w = weights(&g, &sizes, &mut rng);
        let mut store = Store::default();
        let chunks: Vec<_> = (0..5u32)
            .map(|step| {
                let (p0, p1) = (step * 2, step * 2 + 1);
                let mut f: Vec<_> = g.entries[0].inputs[..5]
                    .iter()
                    .map(|p| fill(&g, &p.ty, &sizes, &mut rng).unwrap())
                    .collect();
                f.extend([
                    Tensor::u32(vec![2], vec![0, 0]),
                    Tensor::u32(vec![2], vec![p0, p1]),
                ]);
                if mrope.is_some() {
                    f.push(Tensor::u32(
                        vec![2, 3],
                        vec![p0, p0 + 1, p0 + 2, p1, p1 + 2, p1 + 4],
                    ));
                }
                let want = run_kept(&g, &w, &mut store, 0, &f).unwrap();
                (f, want)
            })
            .collect();
        for settings in runs() {
            for paged in [false, true] {
                let mut dev = Device::guess(&settings);
                dev.kept = if paged { &kept::PAGED16 } else { kept::DENSE };
                let mut rt = open(lower(&g, 0, &sizes, &dev).unwrap(), &settings).unwrap();
                rt.load(0, w[0].view()).unwrap();
                for (ci, (feeds, want)) in chunks.iter().enumerate() {
                    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = rt.run(&vs).unwrap();
                    assert_eq!(
                        got[1].indices().unwrap(),
                        want[1].indices().unwrap(),
                        "mrope={} paged={paged} chunk={ci}",
                        mrope.is_some()
                    );
                }
            }
        }
    }
}
