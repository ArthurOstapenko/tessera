//! Lowering, CUDA parity, EP OOB, and microbench tests for `cuda_picked_mxfp4`.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Placement, Port,
    Role, Row, Select, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Shape, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const WIDE: &str = "cuda_picked_mxfp4_dec_wide";
const NAR4: &str = "cuda_picked_mxfp4_dec_nar4";
const NAR8: &str = "cuda_picked_mxfp4_dec_nar8";
const GROUP: &str = "cuda_picked_mxfp4_group";
const GRP4: &str = "cuda_picked_mxfp4_grp4";

fn cuda_platform(arch: &str, name: &str, units: usize, bw: f64) -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = arch.into();
    plat.name = name.into();
    plat.units = units;
    plat.bandwidth = bw;
    plat
}

fn gb10_platform() -> Platform {
    cuda_platform("sm_121a", "NVIDIA GB10", 48, 273e9)
}

fn mxfp4_dev(plat: &Platform, bf16: bool, compute: Compute) -> Device {
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::default()
        .pin("w", mx4)
        .pin("up", mx4)
        .pin("down", mx4)
        .activations(form)
        .outputs(form);
    Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(compute)
}

fn step_entry(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

fn step_text(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

#[derive(Clone, Copy)]
struct PickSpec {
    experts: u64,
    top_k: u64,
    n: u64,
    k: u64,
    stride: u64,
    offset: u64,
    repeat: bool,
    bf16: bool,
    relu2: bool,
    ep_split: bool,
}

impl PickSpec {
    const fn new(experts: u64, top_k: u64, n: u64, k: u64) -> Self {
        Self {
            experts,
            top_k,
            n,
            k,
            stride: n,
            offset: 0,
            repeat: true,
            bf16: false,
            relu2: false,
            ep_split: false,
        }
    }
    const fn slice(mut self, stride: u64, offset: u64) -> Self {
        (self.stride, self.offset) = (stride, offset);
        self
    }
    const fn repeat(mut self, v: bool) -> Self {
        self.repeat = v;
        self
    }
    const fn bf16(mut self, v: bool) -> Self {
        self.bf16 = v;
        self
    }
    const fn relu2(mut self, v: bool) -> Self {
        self.relu2 = v;
        self
    }
    const fn ep(mut self, v: bool) -> Self {
        self.ep_split = v;
        self
    }
}

fn add_weight(g: &mut Graph, name: &str, shape: Vec<DimExpr>, dt: DType, ep: bool) -> NodeId {
    let mut ty = TensorType::new(shape, dt);
    if ep {
        ty.placement = Placement::Split { axis: 0, groups: 0 };
    }
    let id = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(id), Vec::new(), ty)
}

fn push_inputs(g: &mut Graph, x_ty: &TensorType, ids_ty: &TensorType) -> (NodeId, NodeId) {
    let x = push_node(g, Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let ids = push_node(g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty.clone());
    (x, ids)
}

fn push_entry(g: &mut Graph, x_ty: TensorType, ids_ty: TensorType, out: NodeId) {
    let inputs = vec![
        Port {
            role: Role::Logits,
            ty: x_ty,
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty,
        },
    ];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
}

fn picked_graph(s: PickSpec) -> Graph {
    let dt = if s.bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (row, tk) = (DimExpr::from(Rows), DimExpr::Const(s.top_k));
    let (k_d, n_d) = (DimExpr::Const(s.k), DimExpr::Const(s.n));
    let x_shape = if s.repeat {
        vec![row.clone(), k_d.clone()]
    } else {
        vec![row.clone(), tk.clone(), k_d.clone()]
    };
    let (x_ty, ids_ty) = (
        TensorType::new(x_shape, dt),
        TensorType::new(vec![row.clone(), tk.clone()], DType::U32),
    );
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);

    let ex = DimExpr::Const(s.experts);
    let w = add_weight(
        &mut g,
        "w",
        vec![ex.clone(), DimExpr::Const(s.stride), k_d.clone()],
        dt,
        s.ep_split,
    );
    let w_src = if s.offset != 0 || s.stride != s.n {
        let sl = View::Slice {
            axis: 1,
            start: DimExpr::Const(s.offset),
            len: n_d.clone(),
        };
        let ty = TensorType::new(vec![ex, n_d.clone(), k_d.clone()], dt);
        push_node(&mut g, Op::View(sl), vec![w], ty)
    } else {
        w
    };
    let pick_ty = TensorType::new(vec![row.clone(), tk.clone(), n_d.clone(), k_d], dt);
    let w_pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w_src, ids_in],
        pick_ty,
    );
    let out_ty = TensorType::new(vec![row, tk, n_d], dt);
    let mm = push_node(&mut g, Op::Matmul, vec![x_in, w_pick], out_ty.clone());
    let out = if s.relu2 {
        let r = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(tessera_graph::Act::Relu)])),
            vec![mm],
            out_ty.clone(),
        );
        push_node(&mut g, Op::Row(Row(vec![Stage::Mul])), vec![r, r], out_ty)
    } else {
        mm
    };
    push_entry(&mut g, x_ty, ids_ty, out);
    g
}

fn ergo_moe_graph(experts: u64, top_k: u64, hidden: u64, ffn: u64, bf16: bool, ep: bool) -> Graph {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let (row, tk) = (DimExpr::from(Rows), DimExpr::Const(top_k));
    let (h_d, f_d, ex) = (
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
        DimExpr::Const(experts),
    );
    let x_ty = TensorType::new(vec![row.clone(), h_d.clone()], dt);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let (x_in, ids_in) = push_inputs(&mut g, &x_ty, &ids_ty);

    let w_up = add_weight(
        &mut g,
        "up",
        vec![ex.clone(), f_d.clone(), h_d.clone()],
        dt,
        ep,
    );
    let w_down = add_weight(&mut g, "down", vec![ex, h_d.clone(), f_d.clone()], dt, ep);
    let up_ty = TensorType::new(vec![row.clone(), tk.clone(), f_d.clone(), h_d.clone()], dt);
    let up_pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w_up, ids_in],
        up_ty,
    );
    let mid_ty = TensorType::new(vec![row.clone(), tk.clone(), f_d.clone()], dt);
    let up_mm = push_node(&mut g, Op::Matmul, vec![x_in, up_pick], mid_ty.clone());
    let up_r = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(tessera_graph::Act::Relu)])),
        vec![up_mm],
        mid_ty.clone(),
    );
    let up_sq = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![up_r, up_r],
        mid_ty,
    );
    let dn_ty = TensorType::new(vec![row.clone(), tk.clone(), h_d.clone(), f_d], dt);
    let dn_pick = push_node(
        &mut g,
        Op::Select(Select::Gather),
        vec![w_down, ids_in],
        dn_ty,
    );
    let out_ty = TensorType::new(vec![row, tk, h_d], dt);
    let dn_mm = push_node(&mut g, Op::Matmul, vec![up_sq, dn_pick], out_ty);
    push_entry(&mut g, x_ty, ids_ty, dn_mm);
    g
}

#[test]
fn picked_mxfp4_lowers() {
    let plats = [
        gb10_platform(),
        cuda_platform("sm_120a", "NVIDIA RTX 5090", 170, 1792e9),
        cuda_platform("sm_75", "NVIDIA T4", 40, 300e9),
    ];

    for plat in &plats {
        for compute in [Compute::Bf16, Compute::Exact] {
            for bf16 in [false, true] {
                let dev = mxfp4_dev(plat, bf16, compute);

                // C=1 Ergo decode: wide direct kernel.
                for (n, k, repeat) in [(4096u64, 8192u64, true), (8192, 4096, false)] {
                    let g = picked_graph(PickSpec::new(256, 8, n, k).repeat(repeat).bf16(bf16));
                    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 1);
                    assert_eq!(plan.steps[0].rule, "cuda_picked_mxfp4");
                    assert_eq!(step_entry(&plan.steps[0]), "cuda_picked_mxfp4_dec_wide");
                    assert_eq!(
                        plan.steps[0].kernel.shape(),
                        Some(Shape::Grid {
                            across: (n as usize).div_ceil(4),
                            down: 8,
                            threads: 128,
                        })
                    );
                }

                // Narrow-N direct decode: nar4 and nar8.
                for (k, want_entry, want_threads) in [
                    (2048u64, "cuda_picked_mxfp4_dec_nar4", 128usize),
                    (4096, "cuda_picked_mxfp4_dec_nar8", 256),
                ] {
                    let g = picked_graph(PickSpec::new(64, 8, 128, k).bf16(bf16));
                    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 1);
                    assert_eq!(step_entry(&plan.steps[0]), want_entry);
                    assert_eq!(
                        plan.steps[0].kernel.shape(),
                        Some(Shape::Grid {
                            across: 128,
                            down: 8,
                            threads: want_threads,
                        })
                    );
                }

                // Batched / prefill: grouped kernel.
                for (tok, n, k, rep) in [
                    (16u64, 4096u64, 8192u64, true),
                    (64, 4096, 8192, true),
                    (64, 8192, 4096, false),
                ] {
                    let g = picked_graph(PickSpec::new(256, 8, n, k).repeat(rep).bf16(bf16));
                    let plan = lower(&g, 0, &[(Rows, tok)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 2);
                    assert_eq!(step_entry(&plan.steps[0]), "cuda_picked_mxfp4_group");
                    assert_eq!(step_entry(&plan.steps[1]), "cuda_picked_mxfp4_grp4");
                }
            }
        }
    }

    // Knobs control group_min_rows, narrow_max_n, and clamped min_blocks.
    let plat = gb10_platform();
    let mut dev = mxfp4_dev(&plat, true, Compute::Bf16);
    assert!(dev.knobs.parse("cuda_picked_mxfp4:min_blocks=7").is_err());
    dev.knobs
        .parse("cuda_picked_mxfp4:group_min_rows=32")
        .unwrap();
    dev.knobs.parse("cuda_picked_mxfp4:narrow_max_n=0").unwrap();
    dev.knobs.parse("cuda_picked_mxfp4:min_blocks=6").unwrap();
    let g_small = picked_graph(PickSpec::new(64, 8, 128, 4096).bf16(true));
    let p = lower(&g_small, 0, &[(Rows, 2)], &dev).expect("lowers");
    assert_eq!(step_entry(&p.steps[0]), WIDE);
    assert!(step_text(&p.steps[0]).contains("#define MX4_WIDE_BLK 6"));
    let pg = lower(&g_small, 0, &[(Rows, 4)], &dev).expect("lowers");
    assert_eq!(step_entry(&pg.steps[1]), GRP4);
    assert!(step_text(&pg.steps[1]).contains("#define MX4_GRP_BLK 4"));
    dev.knobs
        .parse("cuda_picked_mxfp4:narrow_max_n=256")
        .unwrap();
    let pn = lower(&g_small, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(step_entry(&pn.steps[0]), NAR8);
    assert!(step_text(&pn.steps[0]).contains("#define MX4_NAR8_BLK 3"));
}

#[test]
fn picked_mxfp4_ergo_moe() {
    let plat = gb10_platform();
    for bf16 in [false, true] {
        for ep in [false, true] {
            let g = ergo_moe_graph(256, 8, 8192, 4096, bf16, ep);
            let mut dev = mxfp4_dev(&plat, bf16, Compute::Exact);
            if ep {
                dev = dev.ranked(vec![0; 8]).as_rank(2);
            }

            // C=1 decode: fused up + plain down.
            let p1 = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
            let e1: Vec<_> = p1.steps.iter().map(step_entry).collect();
            assert_eq!(e1, [WIDE, WIDE], "bf16={bf16} ep={ep}");

            // C=16 and C=64: shared grouper emitted once.
            for tok in [16u64, 64] {
                let p = lower(&g, 0, &[(Rows, tok)], &dev).expect("lowers");
                let e: Vec<_> = p.steps.iter().map(step_entry).collect();
                assert_eq!(e, [GROUP, GRP4, GRP4], "bf16={bf16} ep={ep} tok={tok}");
            }
        }
    }
}

#[test]
fn picked_mxfp4_declines() {
    let gb10 = gb10_platform();
    let g = picked_graph(PickSpec::new(16, 4, 128, 256));

    // Non-MXFP4 form declines cuda_picked_mxfp4.
    let mx8 = named("mxfp8").expect("mxfp8");
    let dev_mx8 = Device::default()
        .on(gb10.clone())
        .pinned(Pins::default().pin("w", mx8));
    let p_mx8 = lower(&g, 0, &[(Rows, 1)], &dev_mx8).expect("lowers");
    assert!(p_mx8.steps.iter().all(|s| s.rule != "cuda_picked_mxfp4"));

    // ROCm backend declines cuda_picked_mxfp4.
    let mut rocm = gb10.clone();
    rocm.backend = "rocm".into();
    let dev_rocm = mxfp4_dev(&rocm, false, Compute::Bf16);
    let p_rocm = lower(&g, 0, &[(Rows, 1)], &dev_rocm).expect("lowers");
    assert!(p_rocm.steps.iter().all(|s| s.rule != "cuda_picked_mxfp4"));

    // Unaligned k rejected by mxfp4 alignment.
    let dev_mx4 = mxfp4_dev(&gb10, false, Compute::Bf16);
    let g_bad_k = picked_graph(PickSpec::new(8, 2, 64, 48));
    assert!(lower(&g_bad_k, 0, &[(Rows, 1)], &dev_mx4).is_err());

    // Shared matmul must not fuse ReLU^2 away.
    let mut g_shared = picked_graph(PickSpec::new(8, 2, 64, 128).relu2(true));
    let mm_idx = g_shared
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .unwrap() as u32;
    g_shared.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: NodeId(mm_idx),
    });
    let p_sh = lower(&g_shared, 0, &[(Rows, 1)], &dev_mx4).expect("lowers");
    assert!(p_sh.steps.len() > 1, "shared matmul must stay unfused");
    assert!(p_sh.steps.iter().any(|s| s.rule == "cuda_picked_mxfp4"));
}

fn cpu_picked_reference(
    w_f32: &[f32],
    x_f32: &[f32],
    ids: &[u32],
    s: PickSpec,
    tok_rows: usize,
    (first, local_count): (usize, usize),
) -> Vec<f32> {
    let rows = tok_rows * s.top_k as usize;
    let (n, k, stride, offset) = (
        s.n as usize,
        s.k as usize,
        s.stride as usize,
        s.offset as usize,
    );
    let repeat = if s.repeat { s.top_k as usize } else { 1 };
    let mut out = vec![0.0f32; rows * n];
    for row in 0..rows {
        let raw = ids[row] as usize;
        if raw < first || (raw - first) >= local_count {
            continue;
        }
        let id = raw - first;
        let x_base = (row / repeat) * k;
        for col in 0..n {
            let w_base = (id * stride + offset + col) * k;
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x_f32[x_base + i] * w_f32[w_base + i];
            }
            if s.relu2 {
                if s.bf16 {
                    acc = BF16_FORM.roundtrip(&[acc])[0];
                }
                let r = acc.max(0.0);
                acc = r * r;
            }
            if s.bf16 {
                acc = BF16_FORM.roundtrip(&[acc])[0];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

fn run_cuda_picked(
    s: PickSpec,
    tok_rows: usize,
    rank: Option<(usize, u32)>,
    w_packed: &[u8],
    x_raw: &[f32],
    ids: &[u32],
    want_entry: &str,
) -> Option<Vec<f32>> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|st| st.gpu() == Some(Backend::Cuda))?;
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let act = if s.bf16 { BF16_FORM } else { F32_FORM };
    let mut dev = Device::guess(&settings)
        .pinned(Pins::default().pin("w", mx4).activations(act).outputs(act));
    if let Some((ranks, r)) = rank {
        dev = dev.ranked(vec![0; ranks]).as_rank(r);
    }
    let g = picked_graph(s);
    let plan = lower(&g, 0, &[(Rows, tok_rows as u64)], &dev).expect("lower");
    assert!(
        plan.steps
            .iter()
            .any(|st| st.rule == "cuda_picked_mxfp4" && step_entry(st) == want_entry),
        "expected {want_entry}, got {:?}",
        plan.steps
            .iter()
            .map(|st| (st.rule, step_entry(st)))
            .collect::<Vec<_>>()
    );
    let x_shape = if s.repeat {
        vec![tok_rows, s.k as usize]
    } else {
        vec![tok_rows, s.top_k as usize, s.k as usize]
    };
    let x_in = if s.bf16 {
        Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(x_raw))
    } else {
        Tensor::f32(x_shape, x_raw.to_vec())
    };
    let ids_in = Tensor::u32(vec![tok_rows, s.top_k as usize], ids.to_vec());
    let mut rt = open(plan, &settings).expect("open");
    rt.load_packed(0, w_packed).expect("load_packed w");
    Some(
        rt.run(&[x_in.view(), ids_in.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32"),
    )
}

#[test]
fn picked_mxfp4_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let p = PickSpec::new;
    let e4 = |r| Some((4usize, r));
    let cases = [
        // Wide direct: small K, tails, odd N, offset.
        ("wide_k32", p(8, 4, 67, 32).slice(80, 7), 2, None, 0, WIDE),
        (
            "wide_k1056",
            p(8, 4, 131, 1056).slice(140, 5).bf16(true).relu2(true),
            2,
            None,
            0,
            WIDE,
        ),
        (
            "wide_k1536",
            p(16, 4, 300, 1536).repeat(false),
            2,
            None,
            0,
            WIDE,
        ),
        (
            "wide_ep_oob",
            p(32, 4, 512, 2048).bf16(true).relu2(true).ep(true),
            2,
            e4(2),
            2,
            WIDE,
        ),
        (
            "wide_ep_mix",
            p(32, 4, 512, 2048).repeat(false).relu2(true).ep(true),
            2,
            e4(1),
            1,
            WIDE,
        ),
        // Narrow split-K: nar4 and nar8.
        (
            "nar4_k2080",
            p(32, 4, 64, 2080).slice(72, 4).relu2(true).ep(true),
            2,
            e4(2),
            1,
            NAR4,
        ),
        ("nar8_k4096", p(8, 4, 64, 4096).bf16(true), 2, None, 0, NAR8),
        // Grouped BM=4: multi-row tiles, tails, EP OOB.
        (
            "grp4_k1536",
            p(12, 4, 131, 1536).slice(144, 5).relu2(true),
            16,
            None,
            0,
            GRP4,
        ),
        (
            "grp4_k1056",
            p(16, 4, 256, 1056).repeat(false).bf16(true),
            12,
            None,
            0,
            GRP4,
        ),
        (
            "grp4_ep_mix",
            p(64, 4, 260, 2048).bf16(true).relu2(true).ep(true),
            16,
            e4(1),
            1,
            GRP4,
        ),
        (
            "grp4_ep_oob",
            p(64, 4, 256, 2048).repeat(false).ep(true),
            8,
            e4(3),
            2,
            GRP4,
        ),
        ("grp4_1100", p(1100, 4, 32, 64), 8, None, 0, GRP4),
    ];

    for (ci, &(name, s, tok_rows, ep, oob_mode, want_entry)) in cases.iter().enumerate() {
        let rows = tok_rows * s.top_k as usize;
        let x_rows = if s.repeat { tok_rows } else { rows };
        let (first, local_count) = match ep {
            Some((ranks, r)) => {
                let per = s.experts as usize / ranks;
                (r as usize * per, per)
            }
            None => (0, s.experts as usize),
        };
        let mut rng = Noise(1647 + ci as u64 * 97);
        let w_raw: Vec<f32> = (0..local_count * s.stride as usize * s.k as usize)
            .map(|_| rng.draw() * 0.35)
            .collect();
        let w_rt = mx4.roundtrip(&w_raw);
        let w_packed = mx4.pack(&w_rt);
        let act = if s.bf16 { BF16_FORM } else { F32_FORM };
        let x_raw: Vec<f32> = (0..x_rows * s.k as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let x_rt = act.roundtrip(&x_raw);

        let ids: Vec<u32> = (0..rows)
            .map(|r| match oob_mode {
                0 => ((r * 7 + (r / 3)) % local_count) as u32,
                1 => match r % 5 {
                    0 => first.saturating_sub(1 + (r % 3)) as u32,
                    1 => (first + local_count + (r % 5)) as u32,
                    _ => (first + ((r / 2) % local_count)) as u32,
                },
                _ => {
                    if r % 2 == 0 {
                        first.saturating_sub(1) as u32
                    } else {
                        (first + local_count + (r % 4)) as u32
                    }
                }
            })
            .collect();

        let expected = cpu_picked_reference(&w_rt, &x_rt, &ids, s, tok_rows, (first, local_count));
        let Some(got) = run_cuda_picked(s, tok_rows, ep, &w_packed, &x_rt, &ids, want_entry) else {
            return;
        };
        assert_eq!(got.len(), expected.len(), "{name}");
        assert!(got.iter().all(|v| v.is_finite()), "non-finite in {name}");
        for row in 0..rows {
            let raw = ids[row] as usize;
            if raw < first || (raw - first) >= local_count {
                let slice = &got[row * s.n as usize..(row + 1) * s.n as usize];
                assert!(slice.iter().all(|&v| v == 0.0), "{name} row={row} OOB!=0");
            }
        }
        let diff = max_abs_diff(&expected, &got);
        if oob_mode == 2 {
            assert_eq!(diff, 0.0, "{name} all-OOB must be 0.0");
        } else {
            let cos = cosine_f32(&expected, &got);
            let tol = if s.bf16 {
                if s.relu2 { 1.5 } else { 0.25 }
            } else if s.relu2 {
                2e-2
            } else {
                2e-3
            };
            assert!(
                cos > 0.9999 && diff <= tol,
                "{name}: cos={cos:.6} diff={diff:e}"
            );
        }
    }

    // Verify Ergo up+relu2+down against tessera_interp.
    let settings = runs()
        .into_iter()
        .find(|st| st.gpu() == Some(Backend::Cuda))
        .expect("cuda");
    for (tok_rows, bf16) in [(1usize, false), (1, true), (8, false), (8, true)] {
        let g_ref = ergo_moe_graph(16, 4, 512, 256, false, false);
        let g_dev = ergo_moe_graph(16, 4, 512, 256, bf16, false);
        let mut rng = Noise(777 + tok_rows as u64 + bf16 as u64);
        let up_raw: Vec<f32> = (0..16 * 256 * 512).map(|_| rng.draw() * 0.25).collect();
        let dn_raw: Vec<f32> = (0..16 * 512 * 256).map(|_| rng.draw() * 0.25).collect();
        let w_up = Tensor::f32(vec![16, 256, 512], mx4.roundtrip(&up_raw));
        let w_dn = Tensor::f32(vec![16, 512, 256], mx4.roundtrip(&dn_raw));
        let act = if bf16 { BF16_FORM } else { F32_FORM };
        let x_raw: Vec<f32> = (0..tok_rows * 512).map(|_| rng.draw() * 0.5).collect();
        let x_rt = act.roundtrip(&x_raw);
        let ids: Vec<u32> = (0..tok_rows * 4).map(|i| ((i * 3) % 16) as u32).collect();
        let x_ref = Tensor::f32(vec![tok_rows, 512], x_rt.clone());
        let ids_t = Tensor::u32(vec![tok_rows, 4], ids);
        let expected = run(
            &g_ref,
            &[w_up.clone(), w_dn.clone()],
            0,
            &[x_ref, ids_t.clone()],
        )
        .expect("interp")
        .remove(0)
        .floats()
        .expect("f32")
        .to_vec();

        let dev = Device::guess(&settings).pinned(
            Pins::default()
                .pin("up", mx4)
                .pin("down", mx4)
                .activations(act)
                .outputs(act),
        );
        let plan = lower(&g_dev, 0, &[(Rows, tok_rows as u64)], &dev).expect("lower");
        let x_in = if bf16 {
            Tensor::from_bytes(vec![tok_rows, 512], DType::Bf16, &BF16_FORM.pack(&x_rt))
        } else {
            Tensor::f32(vec![tok_rows, 512], x_rt)
        };
        let mut rt = open(plan, &settings).expect("open");
        rt.load(0, w_up.view()).expect("load up");
        rt.load(1, w_dn.view()).expect("load down");
        let got = rt
            .run(&[x_in.view(), ids_t.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32");
        let cos = cosine_f32(&expected, &got);
        let diff = max_abs_diff(&expected, &got);
        let tol = if bf16 { 0.75 } else { 5e-3 };
        assert!(
            cos > 0.999 && diff <= tol,
            "ergo tok={tok_rows} bf16={bf16}"
        );
    }
}

#[test]
fn picked_mxfp4_codes_scale() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mx4 = named("mxfp4").expect("mxfp4 form");
    // All 16 E2M1 codes plus extreme finite E8M0 scale.
    let e2m1_vals: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let (w_tiny, x_huge, want_ext) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(29));
    assert_eq!(mx4.roundtrip(&[w_tiny; 32])[0], w_tiny);

    let configs = [
        (1usize, 4u64, 300u64, 128u64, WIDE),
        (1, 4, 300, 2048, WIDE),
        (1, 4, 64, 2048, NAR4),
        (1, 4, 64, 4096, NAR8),
        (6, 4, 300, 2048, GRP4),
    ];
    let raw_blk = |eb: u8, nibs: u8| {
        let mut b = [nibs; 17];
        b[0] = eb;
        b
    };
    let (b_zero, b_inf, b_nan) = (
        raw_blk(0x00, 0x66),
        raw_blk(0xFF, 0x66),
        raw_blk(0xFF, 0x00),
    );
    assert!(mx4.unpack_all(&b_zero).iter().all(|&v| v == 0.0));
    assert!(
        mx4.unpack_all(&b_inf)
            .iter()
            .all(|&v| v.is_infinite() && v > 0.0)
    );
    assert!(mx4.unpack_all(&b_nan).iter().all(|&v| v.is_nan()));
    for bf16 in [false, true] {
        for (tok_rows, top_k, n, k, want_entry) in configs {
            let s = PickSpec::new(4, top_k, n, k).bf16(bf16);
            let mut w_raw = vec![0.0f32; 4 * n as usize * k as usize];
            for (i, &v) in e2m1_vals.iter().enumerate() {
                w_raw[i] = v;
                w_raw[16 + i] = v;
            }
            w_raw[k as usize + 32] = w_tiny;
            let mut w_packed = mx4.pack(&w_raw);
            let row_b = (k as usize / 32) * 17;
            // Raw E8M0 edge bytes: 0x00 and 0xFF.
            w_packed[2 * row_b + 17..2 * row_b + 34].copy_from_slice(&b_zero);
            w_packed[3 * row_b + 34..3 * row_b + 51].copy_from_slice(&b_inf);
            w_packed[4 * row_b + 34..4 * row_b + 51].copy_from_slice(&b_nan);
            let mut x_raw = vec![0.0f32; tok_rows * k as usize];
            for r in 0..tok_rows {
                for i in 0..16 {
                    x_raw[r * k as usize + i] = (i as f32) + 1.0;
                }
                x_raw[r * k as usize + 32] = x_huge;
                for i in 64..96 {
                    x_raw[r * k as usize + i] = 1.0;
                }
            }
            let ids = vec![0u32; tok_rows * top_k as usize];
            let Some(got) = run_cuda_picked(s, tok_rows, None, &w_packed, &x_raw, &ids, want_entry)
            else {
                return;
            };
            let want_codes: f32 = e2m1_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| v * ((i + 1) as f32))
                .sum();
            let want_rt = if bf16 {
                BF16_FORM.roundtrip(&[want_codes])[0]
            } else {
                want_codes
            };
            for row in 0..(tok_rows * top_k as usize) {
                let b = row * n as usize;
                assert_eq!(got[b], want_rt, "{want_entry} k={k} bf16={bf16}");
                assert_eq!(got[b + 1], want_ext, "{want_entry} k={k} bf16={bf16}");
                assert_eq!(got[b + 2], 0.0, "{want_entry} k={k} bf16={bf16} raw0");
                assert!(got[b + 3].is_infinite() && got[b + 3] > 0.0, "raw255 inf");
                assert!(got[b + 4].is_nan(), "{want_entry} k={k} bf16={bf16} nan");
            }
        }
    }
}

#[test]
#[ignore = "RTX 5090 summed isolated-step Run::repeat paired ABBA vs scalar picked_mxfp4"]
fn picked_mxfp4_bench_rtx5090() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let settings = runs()
        .into_iter()
        .find(|st| st.gpu() == Some(Backend::Cuda))
        .expect("cuda");
    let mx4 = named("mxfp4").expect("mxfp4");
    let up_tp = PickSpec::new(32, 8, 4096, 8192).bf16(true).relu2(true);
    let dn_tp = PickSpec::new(32, 8, 8192, 4096).repeat(false).bf16(true);
    let up_ep = PickSpec::new(256, 8, 4096, 8192)
        .bf16(true)
        .relu2(true)
        .ep(true);
    let dn_ep = PickSpec::new(256, 8, 8192, 4096)
        .repeat(false)
        .bf16(true)
        .ep(true);
    let e8 = Some((8usize, 2u32));
    let cases = [
        ("C1_up_TP_8x4096x8192", up_tp, 1, None, 8, 30),
        ("C1_dn_TP_8x8192x4096", dn_tp, 1, None, 8, 30),
        ("C1_up_EP8_0act", up_ep, 1, e8, 0, 30),
        ("C1_up_EP8_1act", up_ep, 1, e8, 1, 30),
        ("C1_up_EP8_2act", up_ep, 1, e8, 2, 30),
        ("C16_up_EP8_128x4096x8192", up_ep, 16, e8, 16, 20),
        ("C64_up_EP8_512x4096x8192", up_ep, 64, e8, 64, 15),
        ("C64_dn_EP8_512x8192x4096", dn_ep, 64, e8, 64, 15),
        ("C64_up_dense_512x4096x8192", up_tp, 64, None, 512, 10),
    ];

    // Reusable 32-expert MXFP4 packed buffer (570 MB).
    let local_ex = 32usize;
    let mut w_bytes = vec![0u8; ((local_ex * 4096 * 8192) / 32) * 17];
    for (bi, blk) in w_bytes.as_chunks_mut::<17>().0.iter_mut().enumerate() {
        blk[0] = 125;
        let pat = ((bi as u8).wrapping_mul(37)) | 0x11;
        blk[1..].fill(pat);
    }

    let time_rt = |rt: &mut dyn Run, x_in: &Tensor, ids_in: &Tensor, iters: usize| -> f64 {
        rt.feed(&[x_in.view(), ids_in.view()]).expect("feed");
        let nsteps = rt.plan().steps.len();
        for i in 0..nsteps {
            let _ = rt.repeat(i, 2).expect("warmup");
        }
        (0..nsteps)
            .map(|i| rt.repeat(i, iters).expect("repeat") * 1e6)
            .sum()
    };

    eprintln!(
        "Note: summed isolated-step Run::repeat means; uniq_w_GB/s = unique active expert weight bytes / cuda_step_us (not measured DRAM traffic)."
    );
    eprintln!(
        "{:<36} | {:>14} | {:>12} | {:>8} | {:>11}",
        "case", "scalar_step_us", "cuda_step_us", "speedup", "uniq_w_GB/s"
    );
    for &(label, s, tok_rows, ep, active_rows, iters) in &cases {
        let rows = tok_rows * s.top_k as usize;
        let x_rows = if s.repeat { tok_rows } else { rows };
        let first = ep.map_or(0, |(ranks, r)| (s.experts as usize / ranks) * r as usize);
        let x_shape = if s.repeat {
            vec![tok_rows, s.k as usize]
        } else {
            vec![tok_rows, s.top_k as usize, s.k as usize]
        };
        let x_raw: Vec<f32> = (0..x_rows * s.k as usize)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let x_in = Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(&x_raw));
        let ids: Vec<u32> = (0..rows)
            .map(|r| {
                if r < active_rows {
                    (first + (r % local_ex)) as u32
                } else if first > 0 {
                    0
                } else {
                    (local_ex + 1) as u32
                }
            })
            .collect();
        let ids_in = Tensor::u32(vec![tok_rows, s.top_k as usize], ids);

        let g = picked_graph(s);
        let mk_dev = |use_cuda: bool| {
            let mut dev = Device::guess(&settings).pinned(
                Pins::default()
                    .pin("w", mx4)
                    .activations(BF16_FORM)
                    .outputs(BF16_FORM),
            );
            if !use_cuda {
                dev = dev
                    .without("cuda_picked_mxfp4")
                    .without("cuda_picked_mxfp4_grp")
                    .without("cuda_picked_mxfp4_group");
            }
            if let Some((ranks, r)) = ep {
                dev = dev.ranked(vec![0; ranks]).as_rank(r);
            }
            dev
        };
        let p_scalar = lower(&g, 0, &[(Rows, tok_rows as u64)], &mk_dev(false)).unwrap();
        let p_cuda = lower(&g, 0, &[(Rows, tok_rows as u64)], &mk_dev(true)).unwrap();
        assert!(
            p_scalar
                .steps
                .iter()
                .all(|st| st.rule != "cuda_picked_mxfp4")
        );
        assert!(p_cuda.steps.iter().any(|st| st.rule == "cuda_picked_mxfp4"));
        let mut rt_scalar = open(p_scalar, &settings).unwrap();
        let mut rt_cuda = open(p_cuda, &settings).unwrap();
        rt_scalar.load_packed(0, &w_bytes).unwrap();
        rt_cuda.load_packed(0, &w_bytes).unwrap();

        let s1 = time_rt(&mut *rt_scalar, &x_in, &ids_in, iters.min(5));
        let c1 = time_rt(&mut *rt_cuda, &x_in, &ids_in, iters);
        let c2 = time_rt(&mut *rt_cuda, &x_in, &ids_in, iters);
        let s2 = time_rt(&mut *rt_scalar, &x_in, &ids_in, iters.min(5));
        let (scalar_us, cuda_us) = (0.5 * (s1 + s2), 0.5 * (c1 + c2));
        let unique_ex = active_rows.min(local_ex);
        let eff_bytes = (unique_ex as f64) * (s.n as f64) * (s.k as f64) * (17.0 / 32.0);
        eprintln!(
            "{:<36} | {:>14.1} | {:>12.1} | {:>7.1}x | {:>11.1}",
            label,
            scalar_us,
            cuda_us,
            scalar_us / cuda_us,
            eff_bytes / (cuda_us * 1e3)
        );
    }
}
