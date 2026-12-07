//! CUDA QSA parity on inputs that `cases/qsa.json` cannot state.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{Graph, QsaMrope};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Device, Pins, Plan, Settings, kept, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{QsaIndex, qsa_index};
use tessera_testkit::{Noise, fill};

const QWEN4: QsaMrope = QsaMrope {
    sections: [11, 11, 10],
    interleaved: true,
};

/// A QSA graph with `[compress, budget, rotary]` and theta `1e4`.
fn qsa(seqs: u64, ctx: u64, rows: Option<u64>, [c, b, r]: [u32; 3]) -> QsaIndex {
    QsaIndex {
        seqs,
        context: ctx,
        max_rows: rows,
        row_scale: 1,
        heads: 4,
        dim: 128,
        compress: c,
        budget: b,
        rotary: r,
        theta: 1e4,
        eps: 1e-6,
        mrope: None,
        block_cache: false,
    }
}

fn cuda_runs() -> Vec<Settings> {
    let mut out = runs();
    out.retain(|s| s.gpu() == Some(Backend::Cuda));
    out
}

fn ids(got: &[Tensor]) -> Vec<usize> {
    got[0].indices().unwrap()
}

/// Opens `plan` with reversed page tables and `w` loaded.
fn opened(plan: Plan, settings: &Settings, w: &[Tensor]) -> Box<dyn Run> {
    let mut runner = open(plan.clone(), settings).unwrap();
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..slot.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
    for (i, t) in w.iter().enumerate() {
        runner.load(i as u32, t.view()).unwrap();
    }
    runner
}

fn weights(g: &Graph, sizes: &[(DimName, u64)], noise: &mut Noise) -> Vec<Tensor> {
    let fill_w = |w: &tessera_graph::Weight| fill(g, &w.ty, sizes, noise).unwrap();
    g.weights.iter().map(fill_w).collect()
}

/// Two slots per position from `from`, in `flip` order.
fn chunk(g: &Graph, from: usize, flip: bool, zero_q: bool, noise: &mut Noise) -> Vec<Tensor> {
    let mut pairs = Vec::new();
    for p in from..from + 18 {
        pairs.push((usize::from(flip), p));
        pairs.push((usize::from(!flip), p));
    }
    let rows = pairs.len();
    let sz = [(Rows, rows as u64)];
    let ports = &g.entries[0].inputs;
    let mut q = fill(g, &ports[0].ty, &sz, noise).unwrap();
    if zero_q {
        // All-zero queries tie every score.
        q = Tensor::f32(q.shape.to_vec(), vec![0.0; q.floats().unwrap().len()]);
    }
    let k = fill(g, &ports[1].ty, &sz, noise).unwrap();
    vec![
        q,
        k,
        Tensor::u32(vec![rows], pairs.iter().map(|p| p.0 as u32).collect()),
        Tensor::u32(vec![rows], pairs.iter().map(|p| p.1 as u32).collect()),
    ]
}

/// Chunks with an all-zero middle query, dense and paged16.
fn check_chunks(spec: &QsaIndex, seed: u64) {
    let g = qsa_index(spec);
    let sizes = [(Seqs, 2), (Context, 64), (Rows, 36)];
    let mut noise = Noise(seed);
    let w = weights(&g, &sizes, &mut noise);
    let feeds = [
        chunk(&g, 0, false, false, &mut noise),
        chunk(&g, 18, true, true, &mut noise),
        chunk(&g, 36, false, false, &mut noise),
    ];
    let mut store = Store::default();
    let wants: Vec<Vec<usize>> = feeds
        .iter()
        .map(|f| ids(&run_kept(&g, &w, &mut store, 0, f).unwrap()))
        .collect();
    for settings in cuda_runs() {
        for layout in [kept::DENSE, &kept::PAGED16] {
            let mut dev = Device::guess(&settings);
            dev.kept = layout;
            let mut runner = opened(lower(&g, 0, &sizes, &dev).unwrap(), &settings, &w);
            for (i, (f, want)) in feeds.iter().zip(&wants).enumerate() {
                let views: Vec<_> = f.iter().map(Tensor::view).collect();
                let got = ids(&runner.run(&views).unwrap());
                assert_eq!(&got, want, "{} chunk {i}", layout.name());
            }
        }
    }
}

#[test]
fn fast_qsa_tie_chunks() {
    // Three picks stress bitonic padding and tie clamping.
    check_chunks(&qsa(2, 64, Some(36), [4, 12, 64]), 97);
}

/// Picks of `got` and `want` per row, as sorted sets.
fn set_misses(got: &[usize], want: &[usize], picks: usize) -> usize {
    let sorted = |s: &[usize]| {
        let mut v = s.to_vec();
        v.sort_unstable();
        v
    };
    let rows = got.chunks(picks).zip(want.chunks(picks));
    rows.filter(|(a, b)| sorted(a) != sorted(b)).count()
}

#[test]
fn fast_qsa_qwen38_parity() {
    // Qwen 3.8 Flash: 640 complete blocks against a 2048 budget.
    let (ctx, rows) = (2600u64, 64usize);
    let spec = qsa(1, ctx, Some(rows as u64), [4, 2048, 64]);
    let g = qsa_index(&spec);
    let sizes = [(Seqs, 1), (Context, ctx), (Rows, rows as u64)];
    let mut noise = Noise(313);
    let w = weights(&g, &sizes, &mut noise);
    let row_sz = [(Rows, rows as u64)];
    let mut chunks = Vec::new();
    for base in (0..2560usize).step_by(rows) {
        let ports = &g.entries[0].inputs;
        chunks.push(vec![
            fill(&g, &ports[0].ty, &row_sz, &mut noise).unwrap(),
            fill(&g, &ports[1].ty, &row_sz, &mut noise).unwrap(),
            Tensor::u32(vec![rows], vec![0; rows]),
            Tensor::u32(vec![rows], (base..base + rows).map(|p| p as u32).collect()),
        ]);
    }
    let picks = (spec.budget + spec.compress - 1) as usize;
    let pin_sets = [
        Pins::default().kept(F32_FORM),
        Pins::default().kept(BF16_FORM),
        Pins::default().kept(FP8_FORM),
        Pins::all(BF16_FORM).kept(FP8_FORM),
    ];
    for settings in cuda_runs() {
        for layout in [kept::DENSE, &kept::PAGED16] {
            for pins in &pin_sets {
                let mut dev = Device::guess(&settings).pinned(pins.clone());
                dev.kept = layout;
                let reference = dev.clone().without("fast_qsa_batch");
                let mut fast = opened(lower(&g, 0, &sizes, &dev).unwrap(), &settings, &w);
                let mut slow = opened(lower(&g, 0, &sizes, &reference).unwrap(), &settings, &w);
                for (ci, feeds) in chunks.iter().enumerate() {
                    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = ids(&fast.run(&views).unwrap());
                    let want = ids(&slow.run(&views).unwrap());
                    if ci + 2 < chunks.len() {
                        continue;
                    }
                    let label = format!("{} {} chunk {ci}", layout.name(), pins.kept.name());
                    assert_eq!(set_misses(&got, &want, picks), 0, "{label}");
                    // Allow rare 1-ULP near-tie adjacent rank swaps.
                    let diffs = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    assert!(diffs <= 32, "{label}: {diffs} rank diffs");
                }
            }
        }
    }
}

/// A whole-sequence QSA graph, its feeds and wanted ids.
struct Whole {
    label: &'static str,
    spec: QsaIndex,
    k_norm: Tensor,
    feeds: Vec<Tensor>,
    fast: bool,
    want: Option<Vec<usize>>,
}

/// One-hot rows of `width`: `(row, lane, value)` per entry.
fn rows_with(n: usize, width: usize, set: &[(usize, usize, f32)]) -> Vec<f32> {
    let mut out = vec![0.0f32; n * width];
    for &(r, lane, v) in set {
        out[r * width + lane] = v;
    }
    out
}

fn whole(n: usize, dim: usize, q: Vec<f32>, k: Vec<f32>) -> Vec<Tensor> {
    vec![
        Tensor::f32(vec![1, n, 1, dim], q),
        Tensor::f32(vec![1, n, dim], k),
    ]
}

fn parent_cases() -> Vec<Whole> {
    let one = |n: u64, dim: u64, rotary| QsaIndex {
        heads: 1,
        dim,
        ..qsa(1, n, None, [1, 1, rotary])
    };
    let every = |n: usize, lanes: &[(usize, f32)]| -> Vec<(usize, usize, f32)> {
        (0..n)
            .flat_map(|r| lanes.iter().map(move |&(l, v)| (r, l, v)))
            .collect()
    };
    // Serial FMA RMS matches parent CUDA on the cutoff boundary.
    let x = f32::from_bits(0x3c24_31ec);
    let mut k_rms = vec![0.0f32; 4 * 128];
    k_rms[0] = 1.0;
    k_rms[1..127].fill(x);
    k_rms[128..254].fill(x);
    k_rms[254] = 1.0;
    let rms = whole(4, 128, rows_with(4, 128, &every(4, &[(1, 1.0)])), k_rms);
    // Full-range RoPE keeps the sign at angle 2^55.
    let rope = whole(
        4,
        128,
        rows_with(4, 128, &every(4, &[(1, 1.0)])),
        rows_with(4, 128, &[(1, 1, 1.0)]),
    );
    // Angle 5 ties with parent CUDA cosf(5).
    let anchor = f32::from_bits(0x3e91_3c2b);
    let trig = whole(
        6,
        4,
        rows_with(6, 4, &every(6, &[(0, 1.0), (2, anchor)])),
        rows_with(6, 4, &[(0, 2, 1.0), (5, 0, 1.0)]),
    );
    // Angle 2 two-lane rotation matches the parent FMA order.
    let rot_anchor = f32::from_bits(0x3f40_d47e);
    let rot = whole(
        3,
        128,
        rows_with(3, 128, &every(3, &[(1, 1.0), (2, rot_anchor)])),
        rows_with(
            3,
            128,
            &[(0, 2, 1.0), (0, 3, 0.375), (2, 0, 1.0), (2, 1, 0.375)],
        ),
    );
    let zeros = |n| Tensor::f32(vec![n], vec![0.0; n]);
    vec![
        Whole {
            label: "rms fma cutoff",
            spec: one(4, 128, 0),
            k_norm: zeros(128),
            feeds: rms,
            fast: true,
            want: Some(vec![0, 1, 1, 1]),
        },
        Whole {
            label: "large-angle rope",
            spec: QsaIndex {
                theta: 2.0f32.powi(-110),
                eps: 1.0 - 1.0 / 128.0,
                ..one(4, 128, 4)
            },
            k_norm: zeros(128),
            feeds: rope,
            fast: false,
            want: Some(vec![0, 0, 0, 0]),
        },
        Whole {
            label: "angle 5 trig tie",
            spec: one(6, 4, 2),
            k_norm: zeros(4),
            feeds: trig,
            fast: true,
            want: Some(vec![0; 6]),
        },
        Whole {
            label: "angle 2 rotation fma",
            spec: QsaIndex {
                eps: 1.0 - (1.0 + 0.375 * 0.375) / 128.0,
                ..one(3, 128, 2)
            },
            k_norm: zeros(128),
            feeds: rot,
            fast: true,
            want: Some(vec![0, 0, 2]),
        },
    ]
}

/// M-RoPE coordinates near 1e6 need Payne-Hanek reduction.
fn high_coords() -> Whole {
    let (seqs, ctx) = (2usize, 48usize);
    let spec = QsaIndex {
        theta: 1e7,
        mrope: Some(QWEN4),
        ..qsa(2, 48, None, [4, 16, 64])
    };
    let g = qsa_index(&spec);
    let sizes = [(Seqs, 2), (Context, 48)];
    let mut noise = Noise(701);
    let k_norm = fill(&g, &g.weights[0].ty, &sizes, &mut noise).unwrap();
    let ports = &g.entries[0].inputs;
    let mut feeds = vec![
        fill(&g, &ports[0].ty, &sizes, &mut noise).unwrap(),
        fill(&g, &ports[1].ty, &sizes, &mut noise).unwrap(),
    ];
    let mut grid = Vec::new();
    for s in 0..seqs {
        for t in 0..ctx {
            let axes = [
                200_000 + s * 128 + t,
                500_000 + t / 4 + s * 19,
                1_000_000 + t % 4 + s * 29,
            ];
            grid.extend(axes.map(|a| a as u32));
        }
    }
    feeds.push(Tensor::u32(vec![seqs, ctx, 3], grid));
    Whole {
        label: "payne-hanek",
        spec,
        k_norm,
        feeds,
        fast: true,
        want: None,
    }
}

#[test]
fn fast_qsa_whole_edges() {
    let mut cases = parent_cases();
    cases.push(high_coords());
    for settings in cuda_runs() {
        for c in &cases {
            let g = qsa_index(&c.spec);
            let sizes = [(Seqs, c.spec.seqs), (Context, c.spec.context)];
            let fast = Device::guess(&settings).pinned(Pins::all(F32_FORM));
            let parent = fast
                .clone()
                .without("fast_qsa_keys")
                .without("fast_qsa_batch");
            let plan = lower(&g, 0, &sizes, &fast).unwrap();
            let picked = plan
                .steps
                .iter()
                .any(|s| s.kernel.name() == "fast_qsa_keys");
            assert_eq!(picked, c.fast, "{}: fast_qsa pick", c.label);
            let w = std::slice::from_ref(&c.k_norm);
            let views: Vec<_> = c.feeds.iter().map(Tensor::view).collect();
            let got = ids(&opened(plan, &settings, w).run(&views).unwrap());
            let plan_p = lower(&g, 0, &sizes, &parent).unwrap();
            let got_p = ids(&opened(plan_p, &settings, w).run(&views).unwrap());
            assert_eq!(got, got_p, "{}: parent CUDA", c.label);
            match &c.want {
                Some(want) => assert_eq!(&got, want, "{}: ids", c.label),
                None => {
                    let interp = ids(&run(&g, w, 0, &c.feeds).unwrap());
                    // CUDA and libm powf 1-ULP diffs grow at 1e6 coords.
                    let diff = got.iter().zip(&interp).filter(|(a, b)| a != b).count();
                    assert!(diff * 100 <= got.len(), "{}: {diff} diffs", c.label);
                }
            }
        }
    }
}

/// Qwen4 M-RoPE over 2,600 keys, against the portable CUDA plan.
#[test]
fn qwen4_mrope_whole() {
    // CUDA and the interpreter order some near-equal scores apart.
    let spec = QsaIndex {
        theta: 1e7,
        mrope: Some(QWEN4),
        ..qsa(1, 2600, None, [4, 2048, 64])
    };
    let g = qsa_index(&spec);
    let sizes = [(Seqs, 1), (Context, 2600)];
    let mut noise = Noise(7);
    let w = weights(&g, &sizes, &mut noise);
    let fill_in = |p: &tessera_graph::Port| fill(&g, &p.ty, &sizes, &mut noise).unwrap();
    let feeds: Vec<Tensor> = g.entries[0].inputs.iter().map(fill_in).collect();
    let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
    for settings in cuda_runs() {
        let fast = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let parent = fast
            .clone()
            .without("fast_qsa_keys")
            .without("fast_qsa_batch");
        let plan = lower(&g, 0, &sizes, &fast).unwrap();
        let keys = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_qsa_keys");
        let source = keys.expect("fast_qsa_keys").kernel.source();
        assert_eq!(source.entry(), "tessera_qsa_keys");
        let got = ids(&opened(plan, &settings, &w).run(&views).unwrap());
        let plan_p = lower(&g, 0, &sizes, &parent).unwrap();
        let want = ids(&opened(plan_p, &settings, &w).run(&views).unwrap());
        assert_eq!(got, want, "fast_qsa against the portable CUDA plan");
    }
}

fn check_cached_qsa(
    spec: QsaIndex,
    nr: u64,
    batches: Vec<Vec<u32>>,
    form: &'static dyn tessera_lower::form::Load,
    want_batch: bool,
    seed: u64,
) {
    let g = qsa_index(&spec);
    let sizes = [(Seqs, 1), (Context, spec.context), (Rows, nr)];
    let mut noise = Noise(seed);
    let w = weights(&g, &sizes, &mut noise);
    let mut store = Store::default();
    let mut steps = Vec::new();
    for pos_list in batches {
        let feeds = vec![
            fill(&g, &g.entries[0].inputs[0].ty, &sizes, &mut noise).unwrap(),
            fill(&g, &g.entries[0].inputs[1].ty, &sizes, &mut noise).unwrap(),
            Tensor::u32(vec![nr as usize], vec![0u32; nr as usize]),
            Tensor::u32(vec![nr as usize], pos_list),
        ];
        let want = ids(&run_kept(&g, &w, &mut store, 0, &feeds).unwrap());
        steps.push((feeds, want));
    }
    for settings in runs() {
        if !matches!(settings.gpu(), Some(Backend::Cuda | Backend::Rocm)) {
            continue;
        }
        let dev = Device::guess(&settings).pinned(Pins::all(form));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"fast_qsa_keys_inc"), "names={names:?}");
        assert_eq!(
            names.contains(&"fast_qsa_batch"),
            want_batch,
            "names={names:?}"
        );
        let mut rt = opened(plan, &settings, &w);
        for (ci, (feeds, want)) in steps.iter().enumerate() {
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let got = ids(&rt.run(&views).unwrap());
            assert_eq!(got, *want, "nr={nr} step {ci}");
        }
    }
}

/// Cached QSA with `max_blocks <= block_topk` folds expand into `fast_qsa_keys_inc`.
#[test]
fn qsa_inc_all_blocks() {
    for (nr, batches) in [
        (4u64, vec![vec![0u32, 1, 2, 3], vec![4, 5, 6, 7]]),
        (1u64, (0..6u32).map(|p| vec![p]).collect()),
    ] {
        let spec = QsaIndex {
            block_cache: true,
            ..qsa(1, 16, Some(nr), [4, 16, 64])
        };
        check_cached_qsa(spec, nr, batches, F32_FORM, false, 41 + nr);
    }
}

/// Single-row `fast_qsa_batch` parity across vectorized F32 and tail BF16 shapes.
#[test]
fn qsa_batch_m1() {
    for (heads, dim, compress, budget, steps_n, form) in [
        (4u64, 128u64, 4u32, 16u32, 36u32, F32_FORM),
        (6, 66, 2, 8, 20, BF16_FORM),
    ] {
        let spec = QsaIndex {
            heads,
            dim,
            block_cache: true,
            ..qsa(1, 64, Some(1), [compress, budget, 64])
        };
        let batches = (0..steps_n).map(|p| vec![p]).collect();
        check_cached_qsa(spec, 1, batches, form, true, 83 + heads);
    }
}
