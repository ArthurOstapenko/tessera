//! CUDA picked trellis selection and parity tests.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, NodeId, Op, PathSeg, Port, Region, Role, Row,
    Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Recipe, Scoped, Settings, Source, Weight, explain,
    lower,
};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPERTS: usize = 8;
const TOP_K: usize = 4;
const INP: usize = 256;
const OUT: usize = 256;

fn cuda_arch(arch: &str, mxfp8: bool) -> Platform {
    let mut plat = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: format!("NVIDIA {arch}"),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    };
    plat.row.as_mut().unwrap().mxfp8_tile = mxfp8.then_some([16, 8, 32]);
    plat
}

fn cuda_platform() -> Platform {
    cuda_arch("sm_120", true)
}

fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let vals = (0..len).map(|_| rng.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

fn pack_weights_n(
    experts: usize,
    fname: &str,
    widths: Option<&[u32]>,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(INP, OUT, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            let end = off + INP * OUT * k as usize / 8;
            buf[off..end].fill_with(|| (rng.word() & 0xFF) as u8);
        }
        return buf;
    }
    let (k, _) = trellis::parse_form(fname).unwrap();
    let entries: Vec<u8> = (0..experts * OUT * INP * k as usize / 8)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(INP, OUT, side, &entries)
}

fn pack_weights(fname: &str, widths: Option<&[u32]>, side: u32, rng: &mut Noise) -> Vec<u8> {
    pack_weights_n(EXPERTS, fname, widths, side, rng)
}

struct GpuEnv<'a> {
    platform: &'a Platform,
    settings: &'a Settings,
    compute: Compute,
}

fn run_gpu_expect(
    env: &GpuEnv<'_>,
    g: &tessera_graph::Graph,
    shape: (u64, bool, Option<&str>),
    packed: &Weight,
    extra_weights: &[Tensor],
    inputs: &[Tensor],
) -> Tensor {
    let (m, bf16_out, want_entry) = shape;
    let Weight::Packed(form, _) = packed else {
        panic!("expected packed weight");
    };
    let mut pins = Pins::default().pin("w", *form);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default()
        .on(env.platform.clone())
        .with_compute(env.compute)
        .pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .rfind(|s| s.rule.starts_with("picked_trellis"))
        .unwrap_or_else(|| {
            panic!(
                "{} m={m} bf16={bf16_out} missed picked_trellis",
                form.name()
            )
        });
    if let Some(want) = want_entry {
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want, "{} m={m} bf16={bf16_out}", form.name());
    }
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, packed).unwrap();
    for (idx, w) in extra_weights.iter().enumerate() {
        runner.load((idx + 1) as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap().remove(0)
}

fn run_gpu(
    env: &GpuEnv<'_>,
    g: &tessera_graph::Graph,
    m: u64,
    packed: &Weight,
    extra_weights: &[Tensor],
    inputs: &[Tensor],
    bf16_out: bool,
) -> Tensor {
    run_gpu_expect(env, g, (m, bf16_out, None), packed, extra_weights, inputs)
}

#[test]
fn cuda_picked_trellis_selection() {
    let cuda = cuda_platform();
    let cases = [
        ("trellis_mix_pmcgx", true, true, 0u32, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, false, 1, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, true, 2, "ptr_pmcgx_t"),
        ("trellis_k2_pmcgx", true, true, 0, "ptr_pmcgx_t"),
        ("trellis_k3_pmcgx", true, true, 0, "ptr_k3_pmcgx_t"),
        ("trellis_k4_pmcgx", true, true, 0, "ptr_k4_pmcgx_t"),
        ("trellis_mix_pmcgx", false, true, 0, "ptr_gen"),
        ("trellis_mix", true, true, 0, "ptr_gen"),
        ("trellis_mix_mul1", true, true, 0, "ptr_gen"),
    ];
    for (fname, turned, repeat, post, want_entry) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, repeat, post);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "picked_trellis")
            .unwrap_or_else(|| {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                panic!("{fname} turned={turned} post={post}: missed picked_trellis ({names:?})")
            });
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry, "{fname} turned={turned} post={post}");
        let r = explain(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname}: {}", r.format(10));
    }
}

fn picked_softcap_graph(dims: [u64; 4], repeat: bool, post: u32, cap: f32) -> Graph {
    let mut g = picked_trellis(dims, true, repeat, 0);
    let cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>| {
        push_node(g, Op::Row(Row(vec![st])), args, ty.clone())
    };
    let s1 = row(&mut g, Stage::Scale(cap.recip()), vec![cur]);
    let th = row(&mut g, Stage::Act(Act::Tanh), vec![s1]);
    let capped = row(&mut g, Stage::Scale(cap), vec![th]);
    let out = if post == 3 {
        capped
    } else {
        g.entries[0].inputs.push(Port {
            role: Role::Logits,
            ty: ty.clone(),
        });
        let extra = push_node(
            &mut g,
            Op::Input { entry: 0, port: 2 },
            Vec::new(),
            ty.clone(),
        );
        let half = row(&mut g, Stage::Scale(0.5), vec![capped]);
        let g_half = row(&mut g, Stage::Scale(0.5), vec![cur]);
        let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
        let swung = row(&mut g, Stage::Mul, vec![half, g_th]);
        let lhs = row(&mut g, Stage::Add, vec![half, swung]);
        row(&mut g, Stage::Mul, vec![lhs, extra])
    };
    g.entries[0].outputs[0].node = out;
    g
}

#[test]
fn cuda_picked_softcap_selection() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", form));
    for (post, cap) in [(3u32, 25.0f32), (4u32, 4.0f32)] {
        let g = picked_softcap_graph([128, 8, 2304, 1152], true, post, cap);
        for (m, want_entry) in [
            (1u64, "ptr_pmcgx_t"),
            (8u64, "ptr_pf1_pmcgx_t"),
            (64u64, "ptr_pf2_pmcgx_t"),
            (256u64, "ptr_pf4_pmcgx_t"),
            (512u64, "ptr_pre8_pmcgx_t"),
            (2048u64, "ptr_pre16_pmcgx_t"),
        ] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                !names.iter().any(|nm| nm.starts_with("map")),
                "post={post} m={m}: unfused map in {names:?}"
            );
            let step = plan
                .steps
                .iter()
                .rfind(|s| s.rule.starts_with("picked_trellis"))
                .unwrap_or_else(|| panic!("post={post} m={m}: missed picked_trellis ({names:?})"));
            let Source::Fixed { entry, .. } = step.kernel.source() else {
                panic!("expected fixed source");
            };
            assert_eq!(entry, want_entry, "post={post} m={m}");
            let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(!r.has_fallbacks(), "post={post} m={m}: {}", r.format(10));
        }
    }
}

#[test]
fn cuda_picked_prefill_selection() {
    let cuda = cuda_platform();
    let cases = [
        (
            "trellis_mix_pmcgx",
            true,
            512u64,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre8_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre16_pmcgx_t"],
        ),
        (
            "trellis_mix_pmcgx",
            true,
            2048,
            Compute::Exact,
            vec!["ptr_group", "ptr_pf4_pmcgx_t"],
        ),
        (
            "trellis_k3_pmcgx",
            true,
            512,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre8_t"],
        ),
        (
            "trellis_k4_pmcgx",
            true,
            2048,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre16_k4_t"],
        ),
        (
            "trellis_mix_pmcgx",
            false,
            512,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre8_gen"],
        ),
        (
            "trellis_mix",
            true,
            2048,
            Compute::Bf16,
            vec!["ptr_group", "ptr_prep", "ptr_pre16_gen"],
        ),
    ];
    for (fname, turned, m, compute, want_entries) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, true, 0);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .with_compute(compute)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let entries: Vec<&str> = plan
            .steps
            .iter()
            .filter(|s| s.rule.starts_with("picked_trellis"))
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            })
            .collect();
        assert_eq!(
            entries, want_entries,
            "{fname} turned={turned} m={m} compute={compute:?}"
        );
        let r = explain(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname} m={m}: {}", r.format(10));
    }
}

#[test]
fn cuda_prefill_sm_fallback() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    for arch in ["sm_80", "sm_89"] {
        let dev = Device::default()
            .on(cuda_arch(arch, false))
            .with_compute(Compute::Bf16)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
        let entries: Vec<&str> = plan
            .steps
            .iter()
            .filter(|s| s.rule.starts_with("picked_trellis"))
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                _ => None,
            })
            .collect();
        assert_eq!(entries, vec!["ptr_group", "ptr_pf4_pmcgx_t"], "arch={arch}");
    }
}

#[test]
fn cuda_prefill_exact_override() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_softcap_graph([128, 8, 2304, 1152], true, 3, 25.0);
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    let mm_id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: mm_id,
        end: NodeId(mm_id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![mm_id],
    });
    let recipe = Recipe {
        pins: Pins::default().pin("w", form),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev = Device::default().on(cuda).with(&recipe);
    let plan = lower(&g, 0, &[(Rows, 2048)], &dev).unwrap();
    assert!(
        !plan
            .steps
            .iter()
            .any(|s| s.rule == "picked_trellis_prefill"),
        "per-Matmul Exact override inside Bf16 graph must skip picked_trellis_prefill"
    );
}

#[test]
fn cuda_prefill_mix_axis0() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    // Three-matmul MoE graph with Mix(0) over [Rows, 4, 128].
    let mut g = picked_trellis([8, 4, 128, 128], true, true, 0);
    let up_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[up_out.0 as usize].ty.clone();
    // Clone up into gate, SwiGLU, down, and Mix(0).
    let clone_branch =
        |g: &mut Graph, src_end: usize, suffix: &str, x_override: Option<NodeId>| -> NodeId {
            let w_base = g.weights.len() as u32;
            for i in 0..3 {
                let mut w = g.weights[i].clone();
                w.path.push(PathSeg::Field(suffix.into()));
                g.weights.push(w);
            }
            let mut remap = vec![NodeId(0); src_end];
            for i in 0..src_end {
                let n = g.nodes[i].clone();
                if matches!(n.op, Op::Input { port: 0, .. }) {
                    remap[i] = x_override.unwrap_or(NodeId(i as u32));
                } else if matches!(n.op, Op::Input { .. }) {
                    remap[i] = NodeId(i as u32);
                } else {
                    let op = match n.op {
                        Op::Weight(k) => Op::Weight(k + w_base),
                        other => other,
                    };
                    let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
                    remap[i] = push_node(g, op, args, n.ty);
                }
            }
            remap[src_end - 1]
        };
    let orig_len = g.nodes.len();
    let gate_raw = clone_branch(&mut g, orig_len, "gate", None);
    let gate_silu = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![gate_raw],
        ty.clone(),
    );
    let gated = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![gate_silu, up_out],
        ty.clone(),
    );
    // Down matmul: takes `gated` ([Rows, 4, 128]) with repeat=false.
    let down_w_base = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("down".into()));
        g.weights.push(w);
    }
    let ids_in = NodeId(1);
    let mut down_w_nodes = Vec::new();
    for k in 0..3u32 {
        let wty = g.weights[(down_w_base + k) as usize].ty.clone();
        down_w_nodes.push(push_node(&mut g, Op::Weight(down_w_base + k), vec![], wty));
    }
    let gather = |g: &mut Graph, w: NodeId, out_ty: TensorType| {
        push_node(
            g,
            Op::Select(tessera_graph::Select::Gather),
            vec![w, ids_in],
            out_ty,
        )
    };
    let r = DimExpr::from(Rows);
    let tk = DimExpr::Const(4);
    let d128 = DimExpr::Const(128);
    let w_pick = gather(
        &mut g,
        down_w_nodes[0],
        TensorType::new(
            vec![r.clone(), tk.clone(), d128.clone(), d128.clone()],
            DType::F32,
        ),
    );
    let su_pick = gather(
        &mut g,
        down_w_nodes[1],
        TensorType::new(vec![r.clone(), tk.clone(), d128.clone()], DType::F32),
    );
    let sv_pick = gather(
        &mut g,
        down_w_nodes[2],
        TensorType::new(vec![r.clone(), tk.clone(), d128.clone()], DType::F32),
    );
    let down_out = {
        let mut add = |op, args| push_node(&mut g, op, args, ty.clone());
        let sc = add(Op::Row(Row(vec![Stage::Mul])), vec![gated, su_pick]);
        let ht = add(Op::Row(Row(vec![Stage::Hadamard { block: 128 }])), vec![sc]);
        let mm = add(Op::Matmul, vec![ht, w_pick]);
        let yh = add(Op::Row(Row(vec![Stage::Hadamard { block: 128 }])), vec![mm]);
        add(Op::Row(Row(vec![Stage::Mul])), vec![yh, sv_pick])
    };
    // Mix(0) over [Rows, 4, 128] -> [4, 128].
    let w_mix_ty = TensorType::new(vec![r], DType::F32);
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: w_mix_ty.clone(),
    });
    let w_mix = push_node(&mut g, Op::Input { entry: 0, port: 2 }, vec![], w_mix_ty);
    let mix_out = push_node(
        &mut g,
        Op::Mix(0),
        vec![down_out, w_mix],
        TensorType::new(vec![tk, d128], DType::F32),
    );
    g.entries[0].outputs[0].node = mix_out;
    let pins = Pins::default()
        .pin("w", form)
        .pin("w.gate", form)
        .pin("w.down", form);
    let dev = Device::default()
        .on(cuda)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    let last = plan.steps.last().expect("empty plan");
    assert_ne!(
        last.rule, "picked_trellis_prefill",
        "Mix(0) on [512, 4, 128] must not fuse into picked_trellis_prefill"
    );

    // Positive Mix(1) fuses down+Mix and reports Order::Any.
    let w_mix1_ty = TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(4)], DType::F32);
    g.entries[0].inputs[2].ty = w_mix1_ty.clone();
    g.nodes[w_mix.0 as usize].ty = w_mix1_ty;
    g.nodes[mix_out.0 as usize].op = Op::Mix(1);
    g.nodes[mix_out.0 as usize].ty =
        TensorType::new(vec![DimExpr::from(Rows), DimExpr::Const(128)], DType::F32);
    let plan1 = lower(&g, 0, &[(Rows, 512)], &dev).unwrap();
    let fused = plan1.steps.last().expect("empty Mix(1) plan");
    assert_eq!(fused.rule, "picked_trellis_prefill");
    assert_eq!(
        fused.kernel.order(),
        tessera_graph::Order::Any,
        "fused Mix(1) atomicAdd must report Order::Any"
    );
    let unfused_orders: Vec<_> = plan1
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre"))
        .map(|s| s.kernel.order())
        .collect();
    assert_eq!(
        unfused_orders,
        vec![
            tessera_graph::Order::PerConfig,
            tessera_graph::Order::PerConfig,
            tessera_graph::Order::Any,
        ]
    );
}

#[test]
fn cuda_picked_trellis_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0xC0DA_91C3);
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let cases = [
        ("trellis_k2_pmcgx", None, true, true, 0u32, 1u32, 1u64),
        ("trellis_k3_pmcgx", None, true, false, 1, 2, 4),
        ("trellis_k4_pmcgx", None, true, true, 2, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 1, 2, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 2, 1, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), false, true, 0, 1, 2),
        ("trellis_mix", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_mul1", Some(&mix_w[..]), true, true, 0, 2, 2),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 64),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 2, 2, 72),
    ];
    for (fname, widths, turned, repeat, post, side, m) in cases {
        let g = picked_trellis(
            [EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            turned,
            repeat,
            post,
        );
        let form = named(fname).unwrap();
        let bytes = pack_weights(fname, widths, side, &mut rng);
        let mut ref_w = vec![Tensor::f32(
            vec![EXPERTS, OUT, INP],
            form.unpack_all(&bytes),
        )];
        let mut extra_w = Vec::new();
        if turned {
            extra_w.push(rand_tensor(vec![EXPERTS, INP], &mut rng));
            extra_w.push(rand_tensor(vec![EXPERTS, OUT], &mut rng));
        }
        if post == 1 {
            extra_w.push(rand_tensor(vec![OUT], &mut rng));
        }
        ref_w.extend(extra_w.iter().cloned());

        let ms = m as usize;
        let x_shape = match repeat {
            true => vec![ms, INP],
            false => vec![ms, TOP_K, INP],
        };
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(x_shape, &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 2 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }

        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let packed = Weight::Packed(form, bytes);
        let env = GpuEnv {
            platform: &platform,
            settings: &settings,
            compute: Compute::Exact,
        };
        let got = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, false);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999,
            "{fname} turned={turned} post={post} side={side} m={m}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, true);
            let want_bf = BF16_FORM.roundtrip(want[0].floats().unwrap());
            let cos_bf = cosine_f32(got_bf.floats().unwrap(), &want_bf);
            assert!(cos_bf >= 0.9999, "{fname} bf16: cos={cos_bf}");
        }
    }
    let form = named("trellis_mix_pmcgx").unwrap();
    let bytes = pack_weights("trellis_mix_pmcgx", Some(&mix_w[..]), 1, &mut rng);
    let packed = Weight::Packed(form, bytes.clone());
    let extra_w = vec![
        rand_tensor(vec![EXPERTS, INP], &mut rng),
        rand_tensor(vec![EXPERTS, OUT], &mut rng),
    ];
    let mut ref_w = vec![Tensor::f32(
        vec![EXPERTS, OUT, INP],
        form.unpack_all(&bytes),
    )];
    ref_w.extend(extra_w.iter().cloned());
    for (post, cap, m, compute, min_cos) in [
        (3u32, 25.0f32, 1u64, Compute::Exact, 0.9999f32),
        (3, 15.0, 64, Compute::Exact, 0.9999),
        (3, 15.0, 64, Compute::Bf16, 0.995),
        (3, 15.0, 200, Compute::Bf16, 0.995),
        (4, 4.0, 1, Compute::Exact, 0.9999),
        (4, 6.5, 4, Compute::Exact, 0.9999),
        (4, 5.0, 8, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Exact, 0.9999),
        (4, 4.0, 65, Compute::Bf16, 0.995),
        (4, 4.0, 205, Compute::Bf16, 0.995),
    ] {
        let g = picked_softcap_graph(
            [EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            true,
            post,
            cap,
        );
        let ms = m as usize;
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(vec![ms, INP], &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 4 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let env = GpuEnv {
            platform: &platform,
            settings: &settings,
            compute,
        };
        let got = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, false);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= min_cos,
            "softcap post={post} cap={cap} m={m} compute={compute:?}: cos={cos} max_abs={diff}"
        );
    }

    // Cover bm=8 (ptr_pf1_*): count=16, m=8 -> rows=32.
    let f32_env = GpuEnv {
        platform: &platform,
        settings: &settings,
        compute: Compute::Exact,
    };
    const PF1_EXPERTS: usize = 16;
    let mix16 = [2u32, 3, 4, 3, 2, 4, 3, 4, 3, 2, 4, 2, 3, 4, 2, 3];
    let pf1_cases = [
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            true,
            0u32,
            "ptr_pf1_pmcgx_t",
        ),
        (
            "trellis_mix_pmcgx",
            Some(&mix16[..]),
            true,
            false,
            2,
            "ptr_pf1_pmcgx_t",
        ),
        ("trellis_k3_pmcgx", None, true, true, 0, "ptr_pf1_t"),
        ("trellis_k4_pmcgx", None, true, true, 0, "ptr_pf1_k4_t"),
        (
            "trellis_mix",
            Some(&mix16[..]),
            true,
            true,
            0,
            "ptr_pf1_gen",
        ),
    ];
    for (fname, widths, turned, repeat, post, want_entry) in pf1_cases {
        let g = picked_trellis(
            [PF1_EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            turned,
            repeat,
            post,
        );
        let form = named(fname).unwrap();
        let bytes = pack_weights_n(PF1_EXPERTS, fname, widths, 1, &mut rng);
        let mut ref_w = vec![Tensor::f32(
            vec![PF1_EXPERTS, OUT, INP],
            form.unpack_all(&bytes),
        )];
        let extra_w = vec![
            rand_tensor(vec![PF1_EXPERTS, INP], &mut rng),
            rand_tensor(vec![PF1_EXPERTS, OUT], &mut rng),
        ];
        ref_w.extend(extra_w.iter().cloned());
        let ms = 8usize;
        let x_shape = match repeat {
            true => vec![ms, INP],
            false => vec![ms, TOP_K, INP],
        };
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % PF1_EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(x_shape, &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 2 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }
        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let packed = Weight::Packed(form, bytes);
        let got = run_gpu_expect(
            &f32_env,
            &g,
            (ms as u64, false, Some(want_entry)),
            &packed,
            &extra_w,
            &inputs,
        );
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999,
            "pf1 {fname} post={post}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu_expect(
                &f32_env,
                &g,
                (ms as u64, true, Some(want_entry)),
                &packed,
                &extra_w,
                &inputs,
            );
            let want_bf = BF16_FORM.roundtrip(want[0].floats().unwrap());
            let cos_bf = cosine_f32(got_bf.floats().unwrap(), &want_bf);
            assert!(cos_bf >= 0.9999, "pf1 {fname} bf16: cos={cos_bf}");
        }
    }
    let g_sc = picked_softcap_graph(
        [PF1_EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
        true,
        4,
        5.0,
    );
    let form16 = named("trellis_mix_pmcgx").unwrap();
    let bytes16 = pack_weights_n(
        PF1_EXPERTS,
        "trellis_mix_pmcgx",
        Some(&mix16[..]),
        1,
        &mut rng,
    );
    let extra16 = vec![
        rand_tensor(vec![PF1_EXPERTS, INP], &mut rng),
        rand_tensor(vec![PF1_EXPERTS, OUT], &mut rng),
    ];
    let mut ref16 = vec![Tensor::f32(
        vec![PF1_EXPERTS, OUT, INP],
        form16.unpack_all(&bytes16),
    )];
    ref16.extend(extra16.iter().cloned());
    let ids16: Vec<u32> = (0..8 * TOP_K).map(|i| (i % PF1_EXPERTS) as u32).collect();
    let in16 = vec![
        rand_tensor(vec![8, INP], &mut rng),
        Tensor::u32(vec![8, TOP_K], ids16),
        rand_tensor(vec![8, TOP_K, OUT], &mut rng),
    ];
    let want16 = run(&g_sc, &ref16, 0, &in16).unwrap();
    let got16 = run_gpu_expect(
        &f32_env,
        &g_sc,
        (8, false, Some("ptr_pf1_pmcgx_t")),
        &Weight::Packed(form16, bytes16),
        &extra16,
        &in16,
    );
    let cos16 = cosine_f32(got16.floats().unwrap(), want16[0].floats().unwrap());
    assert!(cos16 >= 0.9999, "pf1 softcap post=4: cos={cos16}");
}

#[test]
fn cuda_picked_group_shared() {
    let cuda = cuda_platform();
    let form = named("trellis_mix_pmcgx").unwrap();
    let mut g = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let first_out = g.entries[0].outputs[0].node;
    let ty = g.nodes[first_out.0 as usize].ty.clone();
    // Duplicate picked_trellis sharing x and ids inputs.
    let w_idx = g.weights.len() as u32;
    for i in 0..3 {
        let mut w = g.weights[i].clone();
        w.path.push(PathSeg::Field("2".into()));
        g.weights.push(w);
    }
    let orig_len = g.nodes.len();
    let mut remap = vec![NodeId(0); orig_len];
    for i in 0..orig_len {
        let n = g.nodes[i].clone();
        if matches!(n.op, Op::Input { .. }) {
            remap[i] = NodeId(i as u32);
        } else {
            let op = match n.op {
                Op::Weight(k) => Op::Weight(k + w_idx),
                other => other,
            };
            let args = n.args.iter().map(|a| remap[a.0 as usize]).collect();
            remap[i] = push_node(&mut g, op, args, n.ty);
        }
    }
    let second_out = remap[first_out.0 as usize];
    let sum = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Add])),
        vec![first_out, second_out],
        ty,
    );
    g.entries[0].outputs[0].node = sum;
    let dev = Device::default()
        .on(cuda)
        .pinned(Pins::default().pin("w", form).pin("w.2", form));
    let plan = lower(&g, 0, &[(Rows, 8)], &dev).unwrap();
    let groups = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name() == "picked_trellis_group")
        .count();
    let matmuls = plan
        .steps
        .iter()
        .filter(|s| s.rule == "picked_trellis" && s.kernel.name() != "picked_trellis_group")
        .count();
    assert_eq!(groups, 1, "expected shared PickGroup to deduplicate");
    assert_eq!(matmuls, 2, "expected both gate and up picked_trellis steps");
}

#[test]
fn cuda_trellis_sw_parity() {
    use tessera_lower::{Kernel, KernelRef, Launch, Shape, Step};
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    const SRC: &str = r#"#include <tessera/1/trellis>
extern "C" __global__ void check_sw(float* out) {
    unsigned int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st >= 65536u) return;
    using namespace tessera::trellis;
    unsigned int m_pair = decode_pair_f16x2<BOOK_MUL1>(st, st);
    unsigned int g_pair = decode_pair_f16x2<BOOK_MCG>(st, st);
    unsigned int z = st * MUL1;
    unsigned int s = (z & 255u) + ((z >> 8u) & 255u) + ((z >> 16u) & 255u) + (z >> 24u);
    float m_raw = float(1024u + s) * MUL1_SCALE + MUL1_OFFSET;
    unsigned int gx = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float g_raw = half_to_f32(gx & 0xFFFFu) + half_to_f32(gx >> 16u);
    unsigned int pm = st * 16u + (st & 15u);
    unsigned int px = ((pm * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int py = ((pm * PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int p_pair = decode_pmcgx_f16x2(pm);
    float p_raw = half_to_f32(px & 0xFFFFu) + half_to_f32(py >> 16u);
    float* dst = out + st * 6u;
    dst[0] = f16_to_f32(narrow_f16x2_e4m3_sw(m_pair) & 0xFFFFu);
    dst[1] = narrow_f32_sw(m_raw);
    dst[2] = f16_to_f32(narrow_f16x2_e4m3_sw(g_pair) & 0xFFFFu);
    dst[3] = narrow_f32_sw(g_raw);
    dst[4] = f16_to_f32(narrow_f16x2_e4m3_sw(p_pair) & 0xFFFFu);
    dst[5] = narrow_f32_sw(p_raw);
}
"#;
    #[derive(Debug)]
    struct CheckSw;
    impl Kernel for CheckSw {
        fn name(&self) -> &'static str {
            "check_trellis_e4m3_sw"
        }
        fn source(&self) -> Source {
            Source::cuda(
                tessera_device::flatten_for(tessera_device::Backend::Cuda, "check_sw.cu", SRC),
                "check_sw",
            )
        }
        fn launches(&self, step: &Step) -> Vec<Launch> {
            vec![Launch::plain(step, &[], Shape::Line(65536))]
        }
    }
    let n = 65536usize;
    let g = linear(&[Dim::bounded(Rows, n as u64)], 1, 6);
    let mut plan = lower(&g, 0, &[(Rows, n as u64)], &Device::guess(&settings)).unwrap();
    let mut step = plan.steps.pop().unwrap();
    step.kernel = KernelRef::new(CheckSw);
    step.reads.clear();
    plan.steps = vec![step];
    let mut runner = open(plan, &settings).unwrap();
    let w = Tensor::f32(vec![6, 1], vec![0.0; 6]);
    runner.load(0, w.view()).unwrap();
    let inp = Tensor::f32(vec![n, 1], vec![0.0; n]);
    let out = runner.run(&[inp.view()]).unwrap().remove(0);
    let got = out.floats().unwrap();
    assert_eq!(trellis::Codebook::Mul1.weight(167, false), -2.0);
    for st in 0..n as u32 {
        let base = st as usize * 6;
        let pm = st * 16 + (st & 15);
        let refs = [
            trellis::Codebook::Mul1.weight(st, false),
            trellis::Codebook::Mcg.weight(st, false),
            trellis::Codebook::Pmcgx.weight(pm, false),
        ];
        for (k, &want) in refs.iter().enumerate() {
            let (packed, scalar) = (got[base + k * 2], got[base + k * 2 + 1]);
            assert_eq!(
                packed, want,
                "sw packed book={k} st={st}: {packed} != {want}"
            );
            assert_eq!(
                scalar, want,
                "sw scalar book={k} st={st}: {scalar} != {want}"
            );
        }
    }
}
