//! Lowering and guard tests for prefill matmul rules.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Region, Row, Stage,
    TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Recipe, Scoped, Settings, Shape, Site, explain, lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn cuda_platform(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units: 48,
        bandwidth: 273e9,
        integrated: arch.starts_with("sm_121"),
        memory: 128 << 30,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_smem,
            ..Limits::assumed()
        })
    };
    if let Some(row) = p.row.as_mut() {
        row.bf16_tile = Some([16, 8, 16]);
        if arch.starts_with("sm_12") {
            row.mxfp8_tile = Some([16, 8, 32]);
        }
    }
    p
}

fn gb10() -> Platform {
    cuda_platform("sm_121", "NVIDIA GB10", 99 * 1024)
}

fn mm_graph(n: u64, k: u64, with_add: bool, dtype: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8192)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dtype),
    ));
    if with_add {
        let [x, resid] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Logits,
                    ty: TensorType::new(vec![rows.clone(), k.into()], dtype),
                },
                Port {
                    role: Role::Logits,
                    ty: TensorType::new(vec![rows, n.into()], dtype),
                },
            ],
        );
        let y = x.matmul(&w).add(&resid);
        return m.finish([(Role::Logits, &y)]);
    }
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], dtype),
        }],
    );
    let y = x.matmul(&w);
    m.finish([(Role::Logits, &y)])
}

fn sigmoid_mul_graph(n: u64, k: u64) -> Graph {
    let mut g = mm_graph(n, k, true, DType::F32);
    let add_idx = g.entries[0].outputs[0].node.0 as usize;
    let [mat, gate] = [g.nodes[add_idx].args[0], g.nodes[add_idx].args[1]];
    let ty = g.nodes[add_idx].ty.clone();
    let numerics = g.nodes[add_idx].numerics;
    g.nodes[add_idx] = Node {
        op: Op::Row(Row(vec![Stage::Act(Act::Sigmoid)])),
        args: vec![mat],
        ty: ty.clone(),
        numerics,
    };
    let sig = NodeId(add_idx as u32);
    let mul = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op: Op::Row(Row(vec![Stage::Mul])),
        args: vec![sig, gate],
        ty,
        numerics,
    });
    g.entries[0].outputs[0].node = mul;
    g
}

fn with_matmul_layer(mut g: Graph) -> Graph {
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    let id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![id],
    });
    g
}

fn pins_mx8(act: &'static dyn Stored, out: &'static dyn Stored) -> Pins {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let mut pins = Pins::all(act).pin("w", mx8);
    pins.activations = act;
    pins.outputs = out;
    pins
}

fn qkv_graph(k: u64, nq: u64, nkv: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let rows: DimExpr = Rows.into();
    let wq = Linear::of(m.weight(
        &[PathSeg::Field("wq".into())],
        TensorType::new(vec![nq.into(), k.into()], DType::F32),
    ));
    let wk = Linear::of(m.weight(
        &[PathSeg::Field("wk".into())],
        TensorType::new(vec![nkv.into(), k.into()], DType::F32),
    ));
    let wv = Linear::of(m.weight(
        &[PathSeg::Field("wv".into())],
        TensorType::new(vec![nkv.into(), k.into()], DType::F32),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], DType::F32),
        }],
    );
    let q = x.matmul(&wq);
    let kv_k = x.matmul(&wk);
    let kv_v = x.matmul(&wv);
    m.finish([
        (Role::Logits, &q),
        (Role::Logits, &kv_k),
        (Role::Logits, &kv_v),
    ])
}

#[test]
fn mxfp8_256x128_gb10() {
    let settings = Settings::default();
    let plat = gb10();
    let shapes = [
        (2048u64, 2048u64, 8192u64),
        (1536, 2048, 8192),
        (2048, 8192, 2048),
        (1536, 8192, 2048),
        (2048, 8192, 8192),
        (1536, 8192, 8192),
        (2048, 8192, 32768),
    ];

    for (act, dtype, add_opts) in [
        (F32_FORM, DType::F32, &[false, true][..]),
        (BF16_FORM, DType::Bf16, &[false][..]),
    ] {
        let dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_mx8(act, act))
            .with_compute(Compute::Bf16);
        for &(m, n, k) in &shapes {
            for &with_add in add_opts {
                let g = mm_graph(n, k, with_add, dtype);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower 256x128");
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                let expected = if k >= 32768 {
                    "cuda_mm_mxfp8_256x128"
                } else {
                    "cuda_mm_mxfp8_128"
                };
                assert_eq!(
                    names,
                    vec!["cuda_mm_mxfp8_prep", expected],
                    "m={m} n={n} k={k} act={} add={with_add}: {}",
                    act.name(),
                    explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                );
            }
        }
    }
}

#[test]
fn mxfp8_128_sk_gb10() {
    let settings = Settings::default();
    let plat = gb10();
    let cases = [
        (2048u64, 256u64, 8192u64, 3usize),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 8),
    ];

    for (act, dtype, add_opts) in [
        (F32_FORM, DType::F32, &[false, true][..]),
        (BF16_FORM, DType::Bf16, &[false][..]),
    ] {
        let dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_mx8(act, act))
            .with_compute(Compute::Bf16);
        for &(m, n, k, want_ks) in &cases {
            for &with_add in add_opts {
                let g = mm_graph(n, k, with_add, dtype);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower 128_sk");
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(
                    names,
                    vec![
                        "cuda_mm_mxfp8_prep",
                        "cuda_mm_mxfp8_128_sk",
                        "cuda_mm_mxfp8_reduce",
                    ],
                    "m={m} n={n} k={k} act={} add={with_add}: {}",
                    act.name(),
                    explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                );
                let Shape::Grid {
                    across,
                    down,
                    threads,
                } = plan.steps[1].kernel.shape().unwrap()
                else {
                    panic!("expected grid shape");
                };
                assert_eq!(threads, 256);
                assert_eq!(across, (n as usize / 128) * want_ks);
                assert_eq!(down, (m as usize).div_ceil(128));
            }
        }
    }
}

#[test]
fn mxfp8_qkv_shared_prep() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let pins = Pins::all(BF16_FORM)
        .pin("wq", mx8)
        .pin("wk", mx8)
        .pin("wv", mx8);
    let dev = Device::guess(&settings)
        .on(gb10())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let g = qkv_graph(8192, 2048, 256);

    for m in [2048u64, 1536] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower qkv");
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let preps = names.iter().filter(|&&n| n == "cuda_mm_mxfp8_prep").count();
        let q128 = names.iter().filter(|&&n| n == "cuda_mm_mxfp8_128").count();
        let kv128 = names
            .iter()
            .filter(|&&n| n == "cuda_mm_mxfp8_128_sk")
            .count();
        let reds = names
            .iter()
            .filter(|&&n| n == "cuda_mm_mxfp8_reduce")
            .count();
        assert_eq!(
            (preps, q128, kv128, reds),
            (1, 1, 2, 2),
            "m={m} unexpected QKV plan: {names:?}"
        );
    }
}

#[test]
fn arch_and_smem_guards() {
    let settings = Settings::default();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let sm90 = cuda_platform("sm_90", "NVIDIA H100", 227 * 1024);
    let dev_mx_sm90 = Device::guess(&settings)
        .on(sm90)
        .pinned(Pins::all(BF16_FORM).pin("w", mx8))
        .with_compute(Compute::Bf16);
    for &(m, n, k) in &[(2048u64, 2048u64, 8192u64), (2048, 256, 8192)] {
        let g = mm_graph(n, k, false, DType::F32);
        if let Ok(plan) = lower(&g, 0, &[(Rows, m)], &dev_mx_sm90) {
            for s in &plan.steps {
                assert!(
                    !s.kernel.name().starts_with("cuda_mm_mxfp8_"),
                    "sm_90 must not pick {}: {:?}",
                    s.kernel.name(),
                    plan.steps
                        .iter()
                        .map(|x| x.kernel.name())
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    // 48 KB dynamic SMEM cap excludes large-SMEM prefill rules.
    let small_smem = cuda_platform("sm_121", "NVIDIA GB10", 48 * 1024);
    let dev_small_mx = Device::guess(&settings)
        .on(small_smem)
        .pinned(Pins::all(BF16_FORM).pin("w", mx8))
        .with_compute(Compute::Bf16);
    let plan_small_mx = lower(
        &mm_graph(2048, 8192, false, DType::F32),
        0,
        &[(Rows, 2048)],
        &dev_small_mx,
    )
    .expect("small smem mx");
    assert!(
        plan_small_mx
            .steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_mm_mxfp8_256x128")
    );
}

#[test]
fn mxfp8_exact_rejects_prefill() {
    let settings = Settings::default();
    let plat = gb10();
    let cases = [
        (2048u64, 2048u64, 8192u64, "cuda_mm_mxfp8_256x128"),
        (2048, 256, 8192, "cuda_mm_mxfp8_128"),
        (128, 2048, 8192, "cuda_mm_mxfp8_128"),
    ];

    // Device-level Compute::Exact rejects both prefill rules.
    for (act, dtype) in [(F32_FORM, DType::F32), (BF16_FORM, DType::Bf16)] {
        let base_dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_mx8(act, act))
            .with_compute(Compute::Exact);
        for &(m, n, k, rule) in &cases {
            for with_add in [false, true] {
                let g = mm_graph(n, k, with_add, dtype);
                for dev in [base_dev.clone(), base_dev.clone().favoring(rule)] {
                    let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("Exact lowers");
                    assert!(
                        plan.steps
                            .iter()
                            .all(|s| !s.kernel.name().starts_with("cuda_mm_mxfp8_")),
                        "Exact must reject {rule} (m={m} n={n} k={k} act={} add={with_add}): {:?}",
                        act.name(),
                        plan.steps
                            .iter()
                            .map(|s| s.kernel.name())
                            .collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    // Scoped Compute::Exact override rejects both rules.
    let scoped_recipe = Recipe {
        pins: pins_mx8(BF16_FORM, BF16_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev_scoped = Device::guess(&settings).on(plat).with(&scoped_recipe);
    for &(m, n, k, rule) in &cases {
        for with_add in [false, true] {
            let g = with_matmul_layer(mm_graph(n, k, with_add, DType::Bf16));
            let plan = lower(&g, 0, &[(Rows, m)], &dev_scoped.clone().favoring(rule))
                .expect("scoped Exact lowers");
            assert!(
                plan.steps
                    .iter()
                    .all(|s| !s.kernel.name().starts_with("cuda_mm_mxfp8_")),
                "scoped Exact must reject {rule} (m={m} n={n} k={k} add={with_add}): {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn mxfp8_bf16_declines_fusion() {
    let settings = Settings::default();
    let plat = gb10();
    let cases = [
        (
            2048u64,
            2048u64,
            8192u64,
            "cuda_mm_mxfp8_256x128",
            "cuda_mm_mxfp8_256x128",
            2usize,
        ),
        (
            2048,
            256,
            8192,
            "cuda_mm_mxfp8_128",
            "cuda_mm_mxfp8_reduce",
            3,
        ),
    ];

    // BF16 matmul declines fused add for BF16/F32 outputs.
    for out in [BF16_FORM, F32_FORM] {
        let dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_mx8(BF16_FORM, out))
            .with_compute(Compute::Bf16);
        for &(m, n, k, rule, mm_tail, fused_steps) in &cases {
            let g = mm_graph(n, k, true, DType::Bf16);
            let plan = lower(&g, 0, &[(Rows, m)], &dev.clone().favoring(rule))
                .expect("bf16 matmul + add lowers");
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.len() > fused_steps,
                "bf16 matmul -> add -> {} must not fuse: {names:?}",
                out.name(),
            );
            assert_eq!(names[fused_steps - 1], mm_tail);
            assert!(plan.steps[fused_steps - 1].kernel.emits(BF16_FORM));
            assert!(plan.steps.last().unwrap().kernel.emits(out));
        }
    }

    // F32 matmul -> BF16 sigmoid -> F32 mul declines fusion.
    let mid_pins = pins_mx8(BF16_FORM, F32_FORM).site(Site::Matmul, F32_FORM);
    let dev_mid = Device::guess(&settings)
        .on(plat.clone())
        .pinned(mid_pins)
        .with_compute(Compute::Bf16);
    for &(m, n, k, rule, mm_tail, fused_steps) in &cases {
        let g = sigmoid_mul_graph(n, k);
        let plan = lower(&g, 0, &[(Rows, m)], &dev_mid.clone().favoring(rule))
            .expect("mid-bf16 sigmoid mul lowers");
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.len() > fused_steps,
            "f32 matmul -> bf16 sigmoid -> f32 mul must not fuse: {names:?}"
        );
        assert_eq!(names[fused_steps - 1], mm_tail);
        assert!(plan.steps[fused_steps - 1].kernel.emits(F32_FORM));
    }

    // F32 matmul + F32 intermediates still fuse cleanly.
    for out in [F32_FORM, BF16_FORM] {
        let dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_mx8(F32_FORM, out))
            .with_compute(Compute::Bf16);
        for &(m, n, k, rule, mm_tail, fused_steps) in &cases {
            for g in [mm_graph(n, k, true, DType::F32), sigmoid_mul_graph(n, k)] {
                let plan = lower(&g, 0, &[(Rows, m)], &dev.clone().favoring(rule))
                    .expect("f32 intermediates fuse");
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(
                    names.len(),
                    fused_steps,
                    "f32 intermediates should fuse: {names:?}"
                );
                assert_eq!(names[fused_steps - 1], mm_tail);
                assert!(plan.steps[fused_steps - 1].kernel.emits(out));
            }
        }
    }
}

fn run_prefill_case(c: (bool, bool, usize, usize, usize, &str, &str)) {
    let (bf16, add, m, n, k, rule, tail) = c;
    let Some(s) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    if Device::guess(&s).platform.mxfp8_tile().is_none() {
        return;
    }
    let (mx8, act) = (
        named("mxfp8").unwrap(),
        if bf16 { BF16_FORM } else { F32_FORM },
    );
    let g = mm_graph(
        n as u64,
        k as u64,
        add,
        if bf16 { DType::Bf16 } else { DType::F32 },
    );
    let dev = Device::guess(&s)
        .pinned(pins_mx8(act, act))
        .with_compute(Compute::Bf16)
        .favoring(rule);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower");
    assert_eq!(plan.steps[0].kernel.name(), "cuda_mm_mxfp8_prep");
    assert_eq!(plan.steps.last().unwrap().kernel.name(), tail);
    let mut rng = Noise(0x5EED_0000 + (m as u64) * 31 + (n as u64) * 7 + k as u64);
    let w_t = Tensor::f32(
        vec![n, k],
        mx8.roundtrip(&(0..n * k).map(|_| rng.draw() * 0.25).collect::<Vec<_>>()),
    );
    let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
    let r_raw: Vec<f32> = (0..m * n).map(|_| rng.draw() * 0.5).collect();
    let ref_g = mm_graph(n as u64, k as u64, add, DType::F32);
    let mut ref_in = vec![Tensor::f32(vec![m, k], act.roundtrip(&x_raw))];
    if add {
        ref_in.push(Tensor::f32(vec![m, n], act.roundtrip(&r_raw)));
    }
    let want = run(&ref_g, std::slice::from_ref(&w_t), 0, &ref_in)
        .expect("interp")
        .remove(0)
        .view()
        .to_f32()
        .unwrap();
    let pack = |sh: Vec<usize>, v: &[f32]| {
        if bf16 {
            Tensor::from_bytes(sh, DType::Bf16, &BF16_FORM.pack(v))
        } else {
            Tensor::f32(sh, act.roundtrip(v))
        }
    };
    let (x_in, r_in) = (pack(vec![m, k], &x_raw), pack(vec![m, n], &r_raw));
    let mut rt = open(plan, &s).expect("open");
    rt.load(0, w_t.view()).expect("load w");
    let got = if add {
        rt.run(&[x_in.view(), r_in.view()])
    } else {
        rt.run(&[x_in.view()])
    }
    .expect("run")
    .remove(0)
    .view()
    .to_f32()
    .unwrap();
    assert!(got.iter().all(|v| v.is_finite()));
    let (cos, diff) = (cosine_f32(&want, &got), max_abs_diff(&want, &got));
    assert!(
        cos > 0.998 && diff < 2.0,
        "{c:?}: cos={cos:.6} diff={diff:e}"
    );
}

#[test]
fn prefill_knobs() {
    let run = |m, n, k, fav: &str, kvs: &[&str]| {
        let mut d = Device::default()
            .on(gb10())
            .pinned(pins_mx8(BF16_FORM, BF16_FORM));
        d = d.with_compute(Compute::Bf16).favoring(fav);
        for s in kvs {
            d.knobs
                .parse(&format!("cuda_mm_mxfp8_prefill:{s}"))
                .unwrap();
        }
        lower(&mm_graph(n, k, false, DType::Bf16), 0, &[(Rows, m)], &d).unwrap()
    };
    let pfx = |s: &tessera_lower::Step| match s.kernel.source() {
        tessera_lower::Source::Fixed { text, .. } => {
            text[Backend::Cuda].split_once("using ").unwrap().0
        }
        _ => panic!(),
    };
    let (k128, k256) = ("cuda_mm_mxfp8_128", "cuda_mm_mxfp8_256x128");
    let p0 = run(512, 256, 1024, k128, &[]);
    assert!(p0.steps.len() == 3 && p0.steps.iter().all(|s| !pfx(s).contains("CMX_")));
    let ovr = &[
        "evict=0",
        "prep_min_blocks=8",
        "mm128_min_blocks=2",
        "red_min_blocks=8",
    ];
    let p1 = run(512, 256, 1024, k128, ovr);
    assert!(pfx(&p1.steps[0]).contains("#define CMX_EVICT 0"));
    assert!(pfx(&p1.steps[0]).contains("#define CMX_PREP_MIN_BLK 8"));
    assert!(pfx(&p1.steps[1]).contains("#define CMX_128_MIN_BLK 2"));
    assert!(pfx(&p1.steps[2]).contains("#define CMX_RED_MIN_BLK 8"));
    let diff = |(a, b): (&tessera_lower::Step, &tessera_lower::Step)| {
        a.kernel.load_key() != b.kernel.load_key()
    };
    assert!(p0.steps.iter().zip(&p1.steps).all(diff));
    let ks = &["min_groups_128=1", "target_sk_groups=1"];
    assert_eq!(run(512, 256, 1024, k128, ks).steps.len(), 2);
    let has = |p: tessera_lower::Plan, nm| p.steps.iter().any(|s| s.kernel.name() == nm);
    assert!(!has(run(64, 256, 512, k128, &[]), k128));
    assert!(has(run(64, 256, 512, k128, &["min_rows_128=64"]), k128));
    let k2 = &["min_rows_256=128", "min_groups_256=1"];
    assert!(has(run(128, 256, 512, k256, k2), k256));
}

#[test]
fn mxfp8_prefill_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    const K128: &str = "cuda_mm_mxfp8_128";
    const K256: &str = "cuda_mm_mxfp8_256x128";
    const KRED: &str = "cuda_mm_mxfp8_reduce";
    // Cover 128, split-K, and 256x128 with odd dimensions.
    for c in [
        (false, false, 128, 128, 256, K128, K128),
        (true, false, 130, 144, 512, K128, K128),
        (false, true, 256, 256, 512, K128, K128),
        (true, false, 512, 256, 1024, K128, KRED),
        (false, false, 2048, 768, 512, K256, K256),
        (true, false, 1664, 1024, 512, K256, K256),
        (false, true, 1664, 1040, 512, K256, K256),
    ] {
        run_prefill_case(c);
    }
}
