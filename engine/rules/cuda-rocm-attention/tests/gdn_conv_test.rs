//! The multi-row GDN conv walk against the unfused rules.

use tessera_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{COMMIT, Device, PEEK, Pins, Weight, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Model, PathSeg};

/// Channels of q, k and v.
const WIDTHS: [u64; 3] = [2048, 2048, 4096];
/// Channels in one RMS head.
const HEAD: u64 = 128;

/// The GDN q, k, v convs and their norms.
fn gdn_graph() -> Graph {
    let m = Model::new(vec![Dim::bounded(Seqs, 6), Dim::bounded(Rows, 16)]);
    let rows: DimExpr = Rows.into();
    let mut ports = Vec::new();
    for w in WIDTHS {
        ports.push(Port {
            role: Role::Tokens,
            ty: TensorType::new(vec![rows.clone(), w.into()], DType::F32),
        });
    }
    for role in [Role::Slots, Role::Positions] {
        let ty = TensorType::new(vec![rows.clone()], DType::U32);
        ports.push(Port { role, ty });
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let mut outs = Vec::new();
    for (i, w) in WIDTHS.into_iter().enumerate() {
        let path = [PathSeg::Field(format!("conv{i}"))];
        let taps = m.weight(
            &path,
            TensorType::new(vec![w.into(), 4u64.into()], DType::F32),
        );
        let state = m.kept(TensorType::new(
            vec![Seqs.into(), 3u64.into(), w.into()],
            DType::F32,
        ));
        let act = ins[i]
            .conv_rows_dynamic(&taps, 1, &state, [&ins[3], &ins[4]])
            .act(Act::Silu)
            .reshape(vec![rows.clone(), (w / HEAD).into(), HEAD.into()]);
        let out = match i {
            0 => act.rms(1e-6 / HEAD as f32),
            1 => act
                .rms(1e-6 / HEAD as f32)
                .scale((HEAD as f32).sqrt().recip()),
            _ => act,
        };
        outs.push(out.add(&out));
    }
    m.finish([
        (Role::Logits, &outs[0]),
        (Role::Logits, &outs[1]),
        (Role::Logits, &outs[2]),
    ])
}

fn inputs(at: &[(u32, u32)], rng: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let mut out: Vec<Tensor> = WIDTHS
        .iter()
        .map(|&w| {
            Tensor::f32(
                vec![n, w as usize],
                (0..n * w as usize).map(|_| rng.draw()).collect(),
            )
        })
        .collect();
    out.push(Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect()));
    out.push(Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect()));
    out
}

/// Every output of `batches`, then a three-row verify keeping two.
fn outputs(walk_rows: Option<usize>, batches: &[&[(u32, u32)]]) -> Vec<Vec<f32>> {
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))
        .unwrap();
    let g = gdn_graph();
    let mut dev = Device::guess(&settings).pinned(Pins::all(BF16_FORM));
    if let Some(n) = walk_rows {
        dev.knobs
            .parse(&format!("conv_silu_rms_cuda:walk_rows={n}"))
            .unwrap();
    }
    let plan = |rows: usize, peek: bool| {
        let mut sizes = vec![(Seqs, 6), (Rows, rows as u64)];
        if peek {
            sizes.push((PEEK, 1));
        }
        lower(&g, 0, &sizes, &dev).unwrap()
    };
    let mut runner: Box<dyn Run> = open(plan(16, false), &settings).unwrap();
    let mut rng = Noise(0x6D4C_0001);
    for (idx, w) in WIDTHS.into_iter().enumerate() {
        let vals: Vec<f32> = (0..w as usize * 4).map(|_| rng.draw() * 0.5).collect();
        let packed = Weight::Packed(BF16_FORM, BF16_FORM.pack(&vals));
        runner.load_weight(idx as u32, &packed).unwrap();
    }
    let mut outs = Vec::new();
    for &batch in batches {
        runner.replan(&plan(batch.len(), false)).unwrap();
        let inp = inputs(batch, &mut rng);
        let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
        for t in runner.run(&vs).unwrap() {
            outs.push(t.floats().unwrap().to_vec());
        }
    }
    runner.replan(&plan(3, true)).unwrap();
    let inp = inputs(&[(0, 9), (0, 10), (0, 11)], &mut rng);
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    runner.feed(&vs).unwrap();
    let fwd = runner.plan().forward();
    runner.submit(fwd).unwrap();
    let cmt = runner.plan().commit();
    runner.bind(COMMIT, 2);
    runner.submit(cmt).unwrap();
    runner.replan(&plan(1, false)).unwrap();
    let inp = inputs(&[(0, 11)], &mut rng);
    let vs: Vec<_> = inp.iter().map(Tensor::view).collect();
    for t in runner.run(&vs).unwrap() {
        outs.push(t.floats().unwrap().to_vec());
    }
    outs
}

#[test]
fn walk_matches_unfused() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    // Decode batches, a short prefill in one slot, then decode.
    let batches: &[&[(u32, u32)]] = &[
        &[(0, 0), (1, 0)],
        &[(0, 1), (1, 1), (2, 0)],
        &[(0, 2), (0, 3), (0, 4), (1, 2)],
        &[
            (3, 0),
            (3, 1),
            (3, 2),
            (3, 3),
            (3, 4),
            (3, 5),
            (3, 6),
            (3, 7),
            (3, 8),
        ],
        &[(0, 5)],
        &[(3, 9)],
        &[(1, 3), (0, 6), (0, 7), (0, 8)],
    ];
    let fused = outputs(None, batches);
    let unfused = outputs(Some(2), batches);
    for (i, (f, u)) in fused.iter().zip(&unfused).enumerate() {
        let diff = max_abs_diff(f, u);
        let top = u.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!("output {i}: max_abs={diff:e} max={top:e}");
        assert!(
            diff <= 4.0 * f32::EPSILON * top,
            "output {i}: diff={diff:e}"
        );
    }
}
