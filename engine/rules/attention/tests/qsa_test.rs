//! QSA block indexer parity across interpreter, CPU and GPU backends.

use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimName, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");

fn qsa_cfg(compress: u32, budget: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
    }
}

fn whole_graph(seqs: u64, ctx: u64, cfg: Qsa) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
    ];
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let [qi, kr, q, k, v] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, INDEX_HEADS, INDEX_DIM], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, INDEX_DIM], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
        ],
    );
    let picked = m.qsa(cfg, [&qi, &kr, &kn]);
    let out = m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&picked));
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

fn ragged_graph(seqs: u64, ctx: u64, cfg: Qsa) -> Graph {
    let dims = vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, ctx),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 8),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
    ];
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let [qi, kr, q, k, v, slots, pos] = m.entry(
        EntryKind::Step,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, INDEX_HEADS, INDEX_DIM], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, INDEX_DIM], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let k_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let v_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let k_all = k.append(&k_kept, by);
    let v_all = v.append(&v_kept, by);
    let picked = m.qsa_rows(cfg, [&qi, &kr_all, &kn], by);
    let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k_all, &v_all], by, Some(&picked));
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

#[test]
fn qsa_whole_matches_interp() {
    for (ctx, budget, bf16) in [(10u64, 4u32, false), (6, 8, false), (10, 4, true)] {
        let g = whole_graph(2, ctx, qsa_cfg(2, budget));
        let sizes = [(Seqs, 2), (Context, ctx)];
        let mut noise = Noise(13 + ctx);
        let w: Vec<Tensor> = g
            .weights
            .iter()
            .map(|w| fill(&g, &w.ty, &sizes, &mut noise).unwrap())
            .collect();
        let ins: Vec<Tensor> = g.entries[0]
            .inputs
            .iter()
            .map(|p| fill(&g, &p.ty, &sizes, &mut noise).unwrap())
            .collect();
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
                "ctx={ctx} budget={budget} bf16={bf16}: off={off}"
            );
        }
    }
}

#[test]
fn qsa_ragged_matches_whole() {
    let (seqs, ctx) = (2usize, 11usize);
    let cfg = qsa_cfg(2, 4);
    let fwd = whole_graph(seqs as u64, ctx as u64, cfg);
    let step = ragged_graph(seqs as u64, 16, cfg);
    let sizes = [(Seqs, seqs as u64), (Context, ctx as u64)];
    let mut noise = Noise(29);
    let w: Vec<Tensor> = fwd
        .weights
        .iter()
        .map(|w| fill(&fwd, &w.ty, &sizes, &mut noise).unwrap())
        .collect();
    let ins: Vec<Tensor> = fwd.entries[0]
        .inputs
        .iter()
        .map(|p| fill(&fwd, &p.ty, &sizes, &mut noise).unwrap())
        .collect();
    let want = run(&fwd, &w, 0, &ins).unwrap();
    let want_out = want[0].floats().unwrap();
    let want_ids = want[1].indices().unwrap();
    let picks = cfg.picks() as usize;

    let slice_rows = |t: &Tensor, pairs: &[(usize, usize)]| -> Tensor {
        let width: usize = t.shape[2..].iter().product();
        let src = t.floats().unwrap();
        let mut data = Vec::with_capacity(pairs.len() * width);
        for &(s, p) in pairs {
            data.extend_from_slice(&src[(s * ctx + p) * width..][..width]);
        }
        let mut shape = vec![pairs.len()];
        shape.extend_from_slice(&t.shape[2..]);
        Tensor::f32(shape, data)
    };

    let chunks: Vec<Vec<(usize, usize)>> = vec![
        vec![
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (1, 0),
            (1, 1),
            (1, 2),
        ],
        vec![
            (0, 5),
            (0, 6),
            (0, 7),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
        ],
        vec![(0, 8), (0, 9), (0, 10), (1, 8), (1, 9), (1, 10)],
    ];

    // Check ragged interpreter matches whole forward.
    let mut store = Store::default();
    for chunk in &chunks {
        let mut feeds: Vec<Tensor> = ins.iter().map(|t| slice_rows(t, chunk)).collect();
        feeds.push(Tensor::u32(
            vec![chunk.len()],
            chunk.iter().map(|p| p.0 as u32).collect(),
        ));
        feeds.push(Tensor::u32(
            vec![chunk.len()],
            chunk.iter().map(|p| p.1 as u32).collect(),
        ));
        let got = run_kept(&step, &w, &mut store, 0, &feeds).unwrap();
        let got_out = got[0].floats().unwrap();
        let got_ids = got[1].indices().unwrap();
        for (i, &(s, p)) in chunk.iter().enumerate() {
            assert_eq!(
                &got_ids[i * picks..][..picks],
                &want_ids[(s * ctx + p) * picks..][..picks],
                "interp ids ({s}, {p})"
            );
            let off = max_abs_diff(
                &got_out[i * 32..][..32],
                &want_out[(s * ctx + p) * 32..][..32],
            );
            assert!(off < 1e-5, "interp out ({s}, {p}): off={off}");
        }
    }

    // Check ragged lowering on every backend matches whole forward.
    for settings in runs() {
        let dev = Device::guess(&settings);
        let plan = lower(
            &step,
            0,
            &[(Seqs, seqs as u64), (Rows, 8), (Context, 16)],
            &dev,
        )
        .unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, t) in w.iter().enumerate() {
            runner.load(i as u32, t.view()).unwrap();
        }
        for chunk in &chunks[..2] {
            let mut feeds: Vec<Tensor> = ins.iter().map(|t| slice_rows(t, chunk)).collect();
            feeds.push(Tensor::u32(
                vec![chunk.len()],
                chunk.iter().map(|p| p.0 as u32).collect(),
            ));
            feeds.push(Tensor::u32(
                vec![chunk.len()],
                chunk.iter().map(|p| p.1 as u32).collect(),
            ));
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap();
            let got_out = got[0].floats().unwrap();
            let got_ids = got[1].indices().unwrap();
            for (i, &(s, p)) in chunk.iter().enumerate() {
                assert_eq!(
                    &got_ids[i * picks..][..picks],
                    &want_ids[(s * ctx + p) * picks..][..picks],
                    "backend {} ids ({s}, {p})",
                    runner.device()
                );
                let off = max_abs_diff(
                    &got_out[i * 32..][..32],
                    &want_out[(s * ctx + p) * 32..][..32],
                );
                assert!(
                    off < 1e-4,
                    "backend {} ({s}, {p}): off={off}",
                    runner.device()
                );
            }
        }
    }
}
