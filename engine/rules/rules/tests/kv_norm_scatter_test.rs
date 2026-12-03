//! Verifies fused per-head norm, RoPE, and kept-cache scatter.

use tessera_rules as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Pairs, Role, Size, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Norm, Port};

#[derive(Clone, Copy)]
enum Mode {
    L2Clip,
    BareRms,
    WeightedRms(Option<Pairs>),
    QkvWeighted(Option<Pairs>),
}

fn scatter_graph(q_heads: u64, heads: u64, dim: u64, window: Option<u64>, mode: Mode) -> Graph {
    let dims = vec![
        Dim {
            name: Seqs,
            size: Size::Fixed(2),
        },
        Dim {
            name: Context,
            size: Size::Bounded(32),
        },
        Dim {
            name: Heads,
            size: Size::Fixed(q_heads),
        },
        Dim {
            name: KvHeads,
            size: Size::Fixed(heads),
        },
        Dim {
            name: HeadDim,
            size: Size::Fixed(dim),
        },
        Dim {
            name: Rows,
            size: Size::Bounded(32),
        },
    ];
    let m = Model::new(dims);
    let q_tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
    };
    let tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals) = (m.kept(kept.clone()), m.kept(kept));
    let (q, k_ready, v_ready, slots, pos) = match mode {
        Mode::WeightedRms(pairs) => {
            let w_port = Port {
                role: Role::Tokens,
                ty: TensorType::new([HeadDim], DType::F32),
            };
            let [q, k, v, w_in, slots, pos] = m.entry(
                EntryKind::Step,
                [
                    q_tok,
                    tok.clone(),
                    tok,
                    w_port,
                    id(Role::Slots),
                    id(Role::Positions),
                ],
            );
            let normed = k.rms_norm(&Norm::of(w_in), 1e-6);
            let k_ready = match pairs {
                Some(p) => normed.rope(&pos, 1_000_000.0, p),
                None => normed,
            };
            (q, k_ready, v, slots, pos)
        }
        Mode::QkvWeighted(pairs) => {
            let w_port = Port {
                role: Role::Tokens,
                ty: TensorType::new([HeadDim], DType::F32),
            };
            let [q, k, v, qw, kw, slots, pos] = m.entry(
                EntryKind::Step,
                [
                    q_tok,
                    tok.clone(),
                    tok,
                    w_port.clone(),
                    w_port,
                    id(Role::Slots),
                    id(Role::Positions),
                ],
            );
            let qn = q.rms_norm(&Norm::of(qw), 1e-6);
            let kn = k.rms_norm(&Norm::of(kw), 1e-6);
            let (q_ready, k_ready) = match pairs {
                Some(p) => (qn.rope(&pos, 1_000_000.0, p), kn.rope(&pos, 1_000_000.0, p)),
                None => (qn, kn),
            };
            (q_ready, k_ready, v, slots, pos)
        }
        Mode::L2Clip | Mode::BareRms => {
            let [q, k, v, slots, pos] = m.entry(
                EntryKind::Step,
                [
                    q_tok,
                    tok.clone(),
                    tok,
                    id(Role::Slots),
                    id(Role::Positions),
                ],
            );
            let k_ready = match mode {
                Mode::L2Clip => k.l2_clip(4.0, 1e-6),
                Mode::BareRms => k.rms(1e-6),
                Mode::WeightedRms(_) | Mode::QkvWeighted(_) => unreachable!(),
            };
            (q, k_ready, v.rms(1e-6), slots, pos)
        }
    };
    let by = [&slots, &pos];
    let (k_app, v_app) = (k_ready.append(&keys, by), v_ready.append(&vals, by));
    let mask = window.map_or(Mask::Causal, Mask::Back);
    let out = m.attend_rows(mask, 0.125, [&q, &k_app, &v_app], by, None);
    m.finish([(Role::Logits, &out)])
}

struct Case<'a> {
    q_heads: usize,
    heads: usize,
    dim: usize,
    window: Option<u64>,
    mode: Mode,
    expect: &'a str,
    vec_one: bool,
    batches: &'a [(Vec<u32>, Vec<u32>)],
    forms: &'a [(&'static dyn Stored, &'static dyn Stored, f32)],
}

fn verify_case(case: &Case<'_>, draws: &mut Noise) {
    let g = scatter_graph(
        case.q_heads as u64,
        case.heads as u64,
        case.dim as u64,
        case.window,
        case.mode,
    );
    let w_count = match case.mode {
        Mode::QkvWeighted(_) => 2,
        Mode::WeightedRms(_) => 1,
        Mode::L2Clip | Mode::BareRms => 0,
    };
    let weights: Vec<Tensor> = (0..w_count)
        .map(|_| {
            Tensor::f32(
                vec![case.dim],
                (0..case.dim).map(|_| 0.5 + draws.draw() * 0.2).collect(),
            )
        })
        .collect();
    let q_elems = case.q_heads * case.dim;
    let elems = case.heads * case.dim;
    for settings in runs() {
        for &(x_f, kv_f, tol) in case.forms {
            let mut store = Store::default();
            let mut runner: Option<Box<dyn Run>> = None;
            for (slots, pos) in case.batches {
                let n = slots.len();
                let mut inputs = vec![
                    Tensor::f32(
                        vec![n, case.q_heads, case.dim],
                        (0..n * q_elems).map(|_| draws.draw()).collect(),
                    ),
                    Tensor::f32(
                        vec![n, case.heads, case.dim],
                        (0..n * elems).map(|_| draws.draw()).collect(),
                    ),
                    Tensor::f32(
                        vec![n, case.heads, case.dim],
                        (0..n * elems).map(|_| draws.draw()).collect(),
                    ),
                ];
                inputs.extend(weights.iter().cloned());
                inputs.push(Tensor::u32(vec![n], slots.clone()));
                inputs.push(Tensor::u32(vec![n], pos.clone()));
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let mut dev = Device::guess(&settings)
                    .with_compute(Compute::Exact)
                    .pinned(Pins::all(x_f).kept(kv_f))
                    .favoring("kv_norm_scatter");
                if case.vec_one {
                    dev.knobs.parse("kv_norm_scatter:vec=1").unwrap();
                }
                let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
                if settings.gpu().is_some() {
                    assert!(
                        plan.steps.iter().any(|s| s.kernel.name() == case.expect),
                        "expected {} in {:?}",
                        case.expect,
                        plan.steps
                            .iter()
                            .map(|s| s.kernel.name())
                            .collect::<Vec<_>>()
                    );
                }
                if let Some(r) = runner.as_mut() {
                    r.replan(&plan).unwrap();
                } else {
                    runner = Some(open(plan, &settings).unwrap());
                }
                let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
                let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(off < tol, "expect={} n={n}: off {off:e}", case.expect);
            }
        }
    }
}

#[test]
fn kv_norm_scatter_matches() {
    let mut draws = Noise(73);
    let batches = [
        (vec![0; 10], (0..10).collect()),
        (vec![0, 0, 0, 1, 1, 1, 1], vec![10, 11, 12, 0, 1, 2, 3]),
    ];
    let forms: &[(&'static dyn Stored, &'static dyn Stored, f32)] = &[(F32_FORM, F32_FORM, 1e-3)];
    for (window, mode, expect) in [
        (None, Mode::L2Clip, "l2_clip_scatter"),
        (Some(12), Mode::L2Clip, "l2_clip_scatter"),
        (Some(12), Mode::BareRms, "rms_scatter"),
    ] {
        verify_case(
            &Case {
                q_heads: 4,
                heads: 4,
                dim: 64,
                window,
                mode,
                expect,
                vec_one: window.is_some(),
                batches: &batches,
                forms,
            },
            &mut draws,
        );
    }
}

#[test]
fn kv_rope_scatter_matches() {
    let mut draws = Noise(91);
    let batches = [(vec![0; 6], (0..6).collect()), (vec![0, 1], vec![6, 0])];
    let forms: &[(&'static dyn Stored, &'static dyn Stored, f32)] =
        &[(F32_FORM, F32_FORM, 5e-3), (BF16_FORM, FP8_FORM, 8e-2)];
    for (q_heads, window, mode, expect) in [
        (2, None, Mode::WeightedRms(None), "rms_scatter"),
        (
            2,
            Some(12),
            Mode::WeightedRms(Some(Pairs::Adjacent)),
            "rms_rope_scatter",
        ),
        (
            2,
            None,
            Mode::WeightedRms(Some(Pairs::Halves)),
            "rms_rope_scatter",
        ),
        (8, None, Mode::QkvWeighted(None), "qkv_norm_scatter"),
        (
            8,
            Some(12),
            Mode::QkvWeighted(Some(Pairs::Adjacent)),
            "qkv_rope_scatter",
        ),
        (
            8,
            None,
            Mode::QkvWeighted(Some(Pairs::Halves)),
            "qkv_rope_scatter",
        ),
    ] {
        verify_case(
            &Case {
                q_heads,
                heads: 2,
                dim: 128,
                window,
                mode,
                expect,
                vec_one: false,
                batches: &batches,
                forms,
            },
            &mut draws,
        );
    }
}
