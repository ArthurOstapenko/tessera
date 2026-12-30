//! Graph builders, lowering checks, and Metal parity for `metal_ds41_pool`.

use super::metal::{advance, metal, rows as row_runs};
use super::{m4_pro, m5_max, rule_step, to_f32};
use tessera_graph::DimName::{Context, HeadDim, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, PoolKv, Port, Role,
    TensorType, Weight,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::{Device, Pins, Platform, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, max_abs_diff};

const RULE: &str = "metal_ds41_pool";

fn push_in(g: &mut Graph, ins: &mut Vec<Port>, ty: TensorType, role: Role) -> NodeId {
    let port = ins.len() as u32;
    ins.push(Port {
        role,
        ty: ty.clone(),
    });
    push_node(g, Op::Input { entry: 0, port }, Vec::new(), ty)
}

/// Builds a non-ragged `Op::PoolKv` graph.
fn fwd_graph(seqs: u64, cap: u64, dim: u64, ratio: u32) -> Graph {
    let mut g = Graph::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Context, cap),
        Dim::fixed(HeadDim, dim),
    ]);
    let mut ins = Vec::new();
    let ty = TensorType::new([Seqs, Context, HeadDim], DType::F32);
    let kv = push_in(&mut g, &mut ins, ty.clone(), Role::Tokens);
    let gate = push_in(&mut g, &mut ins, ty.clone(), Role::Tokens);
    let norm_ty = TensorType::new([HeadDim], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("pool_norm".into())],
        ty: norm_ty.clone(),
    });
    let norm = push_node(&mut g, Op::Weight(0), Vec::new(), norm_ty);
    let op = Op::PoolKv(PoolKv {
        ratio,
        eps: 1e-6,
        state: None,
    });
    let out = push_node(&mut g, op, vec![kv, gate, norm], ty);
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

/// Builds a ragged stateful `Op::PoolKv` graph.
fn ragged_graph(seqs: u64, max_rows: u64, dim: u64, ratio: u32) -> Graph {
    let c = DimExpr::Const;
    let mut g = Graph::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, max_rows),
        Dim::fixed(HeadDim, dim),
    ]);
    let mut ins = Vec::new();
    let ty = TensorType::new([Rows, HeadDim], DType::F32);
    let kv = push_in(&mut g, &mut ins, ty.clone(), Role::Tokens);
    let gate = push_in(&mut g, &mut ins, ty.clone(), Role::Tokens);
    let slots = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::Slots,
    );
    let pos = push_in(
        &mut g,
        &mut ins,
        TensorType::new([Rows], DType::U32),
        Role::FramePositions,
    );
    let norm_ty = TensorType::new([HeadDim], DType::F32);
    g.weights.push(Weight {
        path: vec![PathSeg::Field("pool_norm".into())],
        ty: norm_ty.clone(),
    });
    let norm = push_node(&mut g, Op::Weight(0), Vec::new(), norm_ty);
    g.kept = vec![TensorType::new(
        vec![Seqs.into(), c(u64::from(ratio)), c(2 * dim)],
        DType::F32,
    )];
    let op = Op::PoolKv(PoolKv {
        ratio,
        eps: 1e-6,
        state: Some(0),
    });
    let out = push_node(&mut g, op, vec![kv, gate, norm, slots, pos], ty);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn mock_dev(
    plat: Platform,
    act: &'static dyn Load,
    w: &'static dyn Load,
    out: &'static dyn Load,
) -> Device {
    let mut pins = Pins::default().activations(act).outputs(out);
    pins.weights = w;
    Device::guess(&host()).on(plat).pinned(pins)
}

/// CPU-only lowering checks for `metal_ds41_pool`.
pub fn check_lowering() {
    let plats = [m5_max(), m4_pro(true), m4_pro(false)];
    let forms = [F32_FORM, BF16_FORM];
    let g_fwd = fwd_graph(2, 64, 512, 2);
    let g_rag = ragged_graph(2, 2048, 512, 2);
    for plat in &plats {
        for &act in &forms {
            for &w in &forms {
                for &out in &forms {
                    let dev = mock_dev(plat.clone(), act, w, out);
                    let pf = lower(&g_fwd, 0, &[(Context, 16)], &dev).unwrap();
                    let sf = rule_step(&pf, RULE, Some(RULE));
                    assert_eq!(sf.kernel.source().entry(), "metal_ds41_pool_fwd");
                    for (rows, want_entry) in [
                        (1u64, "metal_ds41_pool_serial"),
                        (7, "metal_ds41_pool_par"),
                        (2048, "metal_ds41_pool_par"),
                    ] {
                        let pr = lower(&g_rag, 0, &[(Rows, rows)], &dev).unwrap();
                        let sr = rule_step(&pr, RULE, Some(RULE));
                        assert_eq!(sr.kernel.source().entry(), want_entry, "rows={rows}");
                    }
                }
            }
        }
    }
}

fn fill_t(shape: Vec<usize>, rng: &mut Noise, scale: f32, bf16: bool) -> Tensor {
    let n: usize = shape.iter().product();
    let mut data: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    if bf16 {
        data = BF16_FORM.roundtrip(&data);
    }
    Tensor::f32(shape, data)
}

fn check_close(got: &Tensor, want: &Tensor, bf16: bool, tag: &str) {
    let gf = to_f32(got);
    let wf = want.floats().unwrap();
    assert!(gf.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let diff = max_abs_diff(&gf, wf);
    let tol = if bf16 { 2e-2 } else { 1e-4 };
    assert!(diff < tol, "{tag}: max_abs_diff={diff:e} tol={tol:e}");
}

fn parity_fwd(settings: &Settings, base: &Device, rng: &mut Noise, bf16: bool) {
    let g = fwd_graph(2, 32, 512, 2);
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::default().activations(form).outputs(form);
    pins.weights = form;
    let dev = base.clone().pinned(pins);
    let plan = lower(&g, 0, &[(Context, 16)], &dev).unwrap();
    let step = rule_step(&plan, RULE, Some(RULE));
    assert_eq!(step.kernel.source().entry(), "metal_ds41_pool_fwd");
    let norm = fill_t(vec![512], rng, 0.5, bf16);
    let kv = fill_t(vec![2, 16, 512], rng, 1.0, bf16);
    let gate = fill_t(vec![2, 16, 512], rng, 2.0, bf16);
    let want = run(
        &g,
        std::slice::from_ref(&norm),
        0,
        &[kv.clone(), gate.clone()],
    )
    .unwrap();
    let mut r = open(plan, settings).unwrap();
    r.load(0, norm.view()).unwrap();
    let got = r.run(&[kv.view(), gate.view()]).unwrap();
    check_close(&got[0], &want[0], bf16, &format!("fwd bf16={bf16}"));
}

struct RagCase<'a> {
    seqs: u64,
    ratio: u32,
    bf16: bool,
    steps: &'a [(Vec<u32>, Vec<u32>)],
    tag: &'a str,
}

fn parity_ragged_seq(settings: &Settings, base: &Device, rng: &mut Noise, case: RagCase<'_>) {
    let max_rows = case
        .steps
        .iter()
        .map(|(s, _)| s.len() as u64)
        .max()
        .unwrap_or(1);
    let g = ragged_graph(case.seqs, max_rows.max(64), 512, case.ratio);
    let form = if case.bf16 { BF16_FORM } else { F32_FORM };
    let mut pins = Pins::default().activations(form).outputs(form);
    pins.weights = form;
    let dev = base.clone().pinned(pins);
    let norm = fill_t(vec![512], rng, 0.5, case.bf16);
    let mut store = Store::default();
    let mut runner: Option<Box<dyn tessera_run::Run>> = None;
    for (idx, (slots, positions)) in case.steps.iter().enumerate() {
        let rows = slots.len();
        let kv = fill_t(vec![rows, 512], rng, 1.0, case.bf16);
        let gate = fill_t(vec![rows, 512], rng, 2.0, case.bf16);
        let inputs = [
            kv,
            gate,
            Tensor::u32(vec![rows], slots.clone()),
            Tensor::u32(vec![rows], positions.clone()),
        ];
        let want = run_kept(&g, std::slice::from_ref(&norm), &mut store, 0, &inputs).unwrap();
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let want_entry = if rows > 1 {
            "metal_ds41_pool_par"
        } else {
            "metal_ds41_pool_serial"
        };
        let step = rule_step(&plan, RULE, Some(RULE));
        assert_eq!(
            step.kernel.source().entry(),
            want_entry,
            "{} step={idx}",
            case.tag
        );
        let got = advance(&mut runner, plan, settings, Some(&norm), &inputs).remove(0);
        check_close(
            &got,
            &want[0],
            case.bf16,
            &format!("{} step={idx} bf16={}", case.tag, case.bf16),
        );
    }
}

/// Metal GPU parity for `metal_ds41_pool` against `tessera_interp`.
pub fn check_parity() {
    let Some(settings) = metal() else {
        return;
    };
    let base = Device::guess(&settings);
    let mut rng = Noise(0xD541_9001);
    for bf16 in [false, true] {
        parity_fwd(&settings, &base, &mut rng, bf16);
        // Ragged contiguous prefill (rows = 64).
        let (sl64, pos64) = row_runs(&[(0, 0, 64)]);
        parity_ragged_seq(
            &settings,
            &base,
            &mut rng,
            RagCase {
                seqs: 1,
                ratio: 2,
                bf16,
                steps: &[(sl64, pos64)],
                tag: "contig64",
            },
        );
        // Ragged multi-seq interleaved (seqs = 3, rows = 11).
        let sl_int = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1];
        let pos_int = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3];
        parity_ragged_seq(
            &settings,
            &base,
            &mut rng,
            RagCase {
                seqs: 3,
                ratio: 2,
                bf16,
                steps: &[(sl_int, pos_int)],
                tag: "interleaved11",
            },
        );
        // Multi-step stateful decode crossing chunk boundaries.
        for ratio in [2u32, 4] {
            let mut steps = Vec::new();
            for p in 0..(ratio * 2 + 1) {
                steps.push((vec![0], vec![p]));
            }
            // Multi-row step continuing from prior state.
            steps.push((
                vec![0, 0, 0],
                vec![ratio * 2 + 1, ratio * 2 + 2, ratio * 2 + 3],
            ));
            let tag = format!("stateful_r{ratio}");
            parity_ragged_seq(
                &settings,
                &base,
                &mut rng,
                RagCase {
                    seqs: 2,
                    ratio,
                    bf16,
                    steps: &steps,
                    tag: &tag,
                },
            );
        }
    }
}
