//! Tests for fused CUDA decode ReLU^2 MoE.

use tessera_device::{Backend, flatten_for};
use tessera_gpukit::backend::Backend as GpuBackend;
use tessera_gpukit::testing::gpu_required;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, MoeShard, NodeId, Numerics, Op, Output,
    Parts, PathSeg, Port, Role, Row, Select, Shape as GShape, Stage, TensorType, View, shard_mode,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{
    Arg, Cluster, Compute, Device, Knobs, Limits, Pins, Plan, Platform, Source, Weight, ZoneKind,
    lower,
};
use tessera_mem::trellis;
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

#[derive(Clone, Copy)]
struct DecSpec {
    dims: [u64; 4],
    signs: [bool; 2],
    tail: bool,
    extra_reader: bool,
}

impl DecSpec {
    const fn ergo() -> Self {
        Self {
            dims: [256, 8, 8192, 4096],
            signs: [true, true],
            tail: true,
            extra_reader: false,
        }
    }

    const fn tiny() -> Self {
        Self {
            dims: [8, 2, 256, 256],
            signs: [true, true],
            tail: true,
            extra_reader: false,
        }
    }
}

fn gpu_plat(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut plat = Platform::host(limits);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), arch.into(), name.into());
    (plat.units, plat.bandwidth) = (units, bw);
    plat.row.as_mut().unwrap().mxfp8_tile = mx8.then_some([16, 8, 32]);
    plat
}

fn make_dev(
    plat: &Platform,
    up_f: &str,
    dn_f: &str,
    bf16: bool,
    compute: Compute,
    ranks: usize,
    rank: u32,
) -> Device {
    let base_pins = if bf16 {
        Pins {
            activations: BF16_FORM,
            outputs: BF16_FORM,
            ..Pins::default()
        }
    } else {
        Pins::default()
    };
    let pins = base_pins
        .pin("w.down", named(dn_f).unwrap())
        .pin("w", named(up_f).unwrap());
    let dev = Device::default()
        .pinned(pins)
        .with_compute(compute)
        .on(plat.clone());
    if ranks <= 1 {
        return dev;
    }
    let mesh: Vec<u32> = (0..ranks as u32).collect();
    dev.as_rank(rank)
        .ranked(mesh)
        .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
}

fn push_wt(g: &mut Graph, path: &[&str], shape: Vec<DimExpr>) -> NodeId {
    let idx = g.weights.len() as u32;
    let ty = TensorType::new(shape, DType::F32);
    g.weights.push(tessera_graph::Weight {
        path: path.iter().map(|s| PathSeg::Field((*s).into())).collect(),
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn push_stage(g: &mut Graph, st: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![st])), args, ty)
}

fn build_relu2_graph(s: DecSpec) -> Graph {
    let [ex_v, tk_v, h_v, f_v] = s.dims;
    let (r, ex, tk, h, f) = (
        DimExpr::from(Rows),
        DimExpr::Const(ex_v),
        DimExpr::Const(tk_v),
        DimExpr::Const(h_v),
        DimExpr::Const(f_v),
    );
    let x_ty = TensorType::new(vec![r.clone(), h.clone()], DType::F32);
    let ids_ty = TensorType::new(vec![r.clone(), tk.clone()], DType::U32);
    let ffn_ty = TensorType::new(vec![r.clone(), tk.clone(), f.clone()], DType::F32);
    let hid_ty = TensorType::new(vec![r.clone(), tk.clone(), h.clone()], DType::F32);
    let mut inputs = vec![
        Port {
            role: Role::Logits,
            ty: x_ty.clone(),
        },
        Port {
            role: Role::Tokens,
            ty: ids_ty.clone(),
        },
    ];
    let mut g = Graph::new(vec![Dim::bounded(Rows, 4096)]);
    let x_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(&mut g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty);
    let mut x = x_in;
    if s.signs[0] {
        let sg = push_wt(&mut g, &["signs_in"], vec![h.clone()]);
        x = push_stage(&mut g, Stage::Mul, vec![x, sg], x_ty);
    }
    let x_rsh = push_node(
        &mut g,
        Op::View(View::Reshape(GShape(vec![
            r.clone(),
            DimExpr::Const(1),
            h.clone(),
        ]))),
        vec![x],
        TensorType::new(vec![r.clone(), DimExpr::Const(1), h.clone()], DType::F32),
    );
    let x_exp = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: tk.clone(),
        }),
        vec![x_rsh],
        hid_ty.clone(),
    );

    let proj =
        |g: &mut Graph, src: NodeId, names: [&[&str]; 3], out_d: &DimExpr, in_d: &DimExpr| {
            let w = push_wt(g, names[0], vec![ex.clone(), out_d.clone(), in_d.clone()]);
            let su = push_wt(g, names[1], vec![ex.clone(), in_d.clone()]);
            let sv = push_wt(g, names[2], vec![ex.clone(), out_d.clone()]);
            let in_ty = TensorType::new(vec![r.clone(), tk.clone(), in_d.clone()], DType::F32);
            let out_ty = TensorType::new(vec![r.clone(), tk.clone(), out_d.clone()], DType::F32);
            let wp = push_node(
                g,
                Op::Select(Select::Gather),
                vec![w, ids],
                TensorType::new(
                    vec![r.clone(), tk.clone(), out_d.clone(), in_d.clone()],
                    DType::F32,
                ),
            );
            let sup = push_node(g, Op::Select(Select::Gather), vec![su, ids], in_ty.clone());
            let svp = push_node(g, Op::Select(Select::Gather), vec![sv, ids], out_ty.clone());
            let sc = push_stage(g, Stage::Mul, vec![src, sup], in_ty.clone());
            let ht = push_stage(g, Stage::Hadamard { block: 128 }, vec![sc], in_ty);
            let mm = push_node(g, Op::Matmul, vec![ht, wp], out_ty.clone());
            g.nodes[mm.0 as usize].numerics = Some(Numerics::default());
            let yh = push_stage(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
            push_stage(g, Stage::Mul, vec![yh, svp], out_ty)
        };

    let up_y = proj(&mut g, x_exp, [&["w"], &["su"], &["sv"]], &f, &h);
    let relu = push_stage(&mut g, Stage::Act(Act::Relu), vec![up_y], ffn_ty.clone());
    let sq = push_stage(&mut g, Stage::Mul, vec![relu, relu], ffn_ty);
    let mut cur = proj(
        &mut g,
        sq,
        [&["w", "down"], &["su", "down"], &["sv", "down"]],
        &h,
        &f,
    );
    if s.signs[1] {
        let sg = push_wt(&mut g, &["signs_out"], vec![h.clone()]);
        cur = push_stage(&mut g, Stage::Mul, vec![cur, sg], hid_ty.clone());
    }
    if s.tail {
        let en_w = push_wt(&mut g, &["expert_norm"], vec![ex, h.clone()]);
        let en = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![en_w, ids],
            hid_ty.clone(),
        );
        let rms = push_stage(&mut g, Stage::Rms { eps: 1e-6 }, vec![cur], hid_ty.clone());
        g.nodes[rms.0 as usize].numerics = Some(Numerics::default());
        let normed = push_stage(&mut g, Stage::Mul, vec![rms, en], hid_ty);
        let gty = TensorType::new(vec![r.clone(), tk], DType::F32);
        inputs.push(Port {
            role: Role::Logits,
            ty: gty.clone(),
        });
        let gates = push_node(&mut g, Op::Input { entry: 0, port: 2 }, vec![], gty);
        cur = push_node(
            &mut g,
            Op::Mix(1),
            vec![normed, gates],
            TensorType::new(vec![r, h], DType::F32),
        );
        g.nodes[cur.0 as usize].numerics = Some(Numerics::default());
    }
    let out_nodes: Vec<NodeId> = if s.extra_reader {
        vec![cur, relu]
    } else {
        vec![cur]
    };
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs: out_nodes
            .into_iter()
            .map(|node| Output {
                node,
                role: Role::Logits,
            })
            .collect(),
    });
    g
}

fn drop_all_reduce(mut g: Graph) -> Graph {
    let mut keep = vec![true; g.nodes.len()];
    let mut sub: Vec<NodeId> = (0..g.nodes.len()).map(|i| NodeId(i as u32)).collect();
    for (i, n) in g.nodes.iter().enumerate() {
        if matches!(&n.op, Op::Row(r) if r.0 == [Stage::AllReduce]) {
            keep[i] = false;
            sub[i] = n.args[0];
        }
    }
    let mut remap = vec![NodeId(0); g.nodes.len()];
    let mut nodes = Vec::with_capacity(g.nodes.len());
    for (i, mut n) in g.nodes.into_iter().enumerate() {
        if !keep[i] {
            continue;
        }
        for a in &mut n.args {
            *a = remap[sub[a.0 as usize].0 as usize];
        }
        remap[i] = NodeId(nodes.len() as u32);
        nodes.push(n);
    }
    for o in &mut g.entries[0].outputs {
        o.node = remap[sub[o.node.0 as usize].0 as usize];
    }
    g.nodes = nodes;
    g
}

fn names_of(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn entry_of<'a>(plan: &'a Plan, name: &str) -> &'a str {
    let step = plan.steps.iter().find(|s| s.kernel.name() == name).unwrap();
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("non-Fixed source for {name}"),
    }
}

fn assert_dec_picked(plan: &Plan, grouped: Option<bool>, tag: &str) {
    let ns = names_of(plan);
    assert!(ns.contains(&"picked_trellis_r2_dec_up"), "{tag}: {ns:?}");
    assert!(ns.contains(&"picked_trellis_r2_dec_down"), "{tag}: {ns:?}");
    if let Some(g) = grouped {
        assert_eq!(
            ns.contains(&"picked_trellis_r2_pf_group"),
            g,
            "{tag}: {ns:?}"
        );
    }
    assert!(
        !ns.iter()
            .any(|n| n.starts_with("picked_trellis_mma") || n.starts_with("picked_trellis_pre")),
        "{tag}: unfused trellis step remained in {ns:?}"
    );
}

#[test]
fn dec_ergo_shards() {
    let base = build_relu2_graph(DecSpec::ergo());
    let tp = drop_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp)
            .unwrap()
            .graph,
    );
    let ep = drop_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );
    let plats = [
        ("gb10", gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)),
        (
            "sm120",
            gpu_plat("sm_120", "NVIDIA sm_120", 170, 1792e9, true),
        ),
    ];
    for (pname, plat) in plats {
        for (sname, g, rank) in [("ep-r0", &ep, 0u32), ("ep-r1", &ep, 1)] {
            let dev = make_dev(
                &plat,
                "trellis_k2_mul1",
                "trellis_k2_mul1",
                true,
                Compute::Bf16,
                4,
                rank,
            );
            for (rows, grouped, want_sk, want_up, want_dn) in [
                (
                    1u64,
                    false,
                    3usize,
                    "r2c_dec_up_k2_mul1",
                    "r2c_dec_dn1_k2_mul1",
                ),
                (2, true, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
                (4, true, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
                (8, true, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
                (32, true, 1, "r2c_dec_up2_k2_mul1", "r2c_dec_dn1_k2_mul1"),
                (72, true, 1, "r2c_dec_up2_k2_mul1", "r2c_dec_dn2_k2_mul1"),
            ] {
                let tag = format!("{pname}/{sname}/r={rows}");
                let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                assert_dec_picked(&plan, Some(grouped), &tag);
                assert_eq!(
                    entry_of(&plan, "picked_trellis_r2_dec_up"),
                    want_up,
                    "{tag}"
                );
                assert_eq!(
                    entry_of(&plan, "picked_trellis_r2_dec_down"),
                    want_dn,
                    "{tag}"
                );
                let up_step = plan
                    .steps
                    .iter()
                    .find(|s| s.kernel.name() == "picked_trellis_r2_dec_up")
                    .unwrap();
                assert_eq!(up_step.kernel.sizes()[3], want_sk, "{tag}");
                if matches!(rows, 2 | 4) {
                    let grp = plan
                        .steps
                        .iter()
                        .find(|s| s.kernel.name() == "picked_trellis_r2_pf_group")
                        .unwrap();
                    assert_eq!(grp.kernel.sizes()[2], 4, "{tag}");
                }
            }
            for rows in [73u64, 74, 191, 192] {
                let over = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                let over_names = names_of(&over);
                assert!(
                    !over_names.contains(&"picked_trellis_r2_dec_up")
                        && over_names.contains(&"picked_trellis_r2_pf_up"),
                    "{pname}/{sname}/r={rows}: {over_names:?}"
                );
            }
            let ex_dev = make_dev(
                &plat,
                "trellis_k2_mul1",
                "trellis_k2_mul1",
                false,
                Compute::Exact,
                4,
                rank,
            );
            for rows in [1u64, 72] {
                assert!(
                    !names_of(&lower(g, 0, &[(Rows, rows)], &ex_dev).unwrap())
                        .contains(&"picked_trellis_r2_dec_up"),
                    "{pname}/{sname}/exact/r={rows}"
                );
            }
        }

        let tp_dev = make_dev(
            &plat,
            "trellis_k2_mul1",
            "trellis_k2_mul1",
            true,
            Compute::Bf16,
            4,
            0,
        );
        let tp_rows: &[(u64, bool)] = if pname == "gb10" {
            &[(1, false), (4, true)]
        } else {
            &[(4, true), (8, true), (32, true), (72, true)]
        };
        for &(rows, grouped) in tp_rows {
            let tag = format!("{pname}/tp-r0/r={rows}");
            let plan = lower(&tp, 0, &[(Rows, rows)], &tp_dev).unwrap();
            assert_dec_picked(&plan, Some(grouped), &tag);
        }
        for rows in [73u64, 74, 191, 192] {
            let over = lower(&tp, 0, &[(Rows, rows)], &tp_dev).unwrap();
            let over_names = names_of(&over);
            assert!(
                !over_names.contains(&"picked_trellis_r2_dec_up")
                    && over_names.contains(&"picked_trellis_r2_pf_up"),
                "{pname}/tp-r0/r={rows}: {over_names:?}"
            );
        }
    }
}

#[test]
fn dec_dual_up() {
    let plat = gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true);
    let dev = make_dev(
        &plat,
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        1,
        0,
    );

    // Chunks=12 (ffn=1536) enables dual_up when split_k=1.
    let g12 = build_relu2_graph(DecSpec {
        dims: [64, 8, 2048, 1536],
        signs: [true, true],
        tail: false,
        extra_reader: false,
    });
    let mut dual_dev = dev.clone();
    dual_dev
        .knobs
        .set("picked_trellis_relu2_decode:up_split_k", 1)
        .unwrap();
    let p12 = lower(&g12, 0, &[(Rows, 4)], &dual_dev).unwrap();
    assert_eq!(
        names_of(&p12),
        vec![
            "picked_trellis_r2_pf_group",
            "picked_trellis_r2_dec_up",
            "picked_trellis_r2_dec_down"
        ]
    );
    assert_eq!(
        entry_of(&p12, "picked_trellis_r2_dec_up"),
        "r2c_dec_up2_k2_mul1"
    );

    let g = build_relu2_graph(DecSpec {
        tail: false,
        ..DecSpec::tiny()
    });
    let p_grp = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
    assert_eq!(
        names_of(&p_grp),
        vec![
            "picked_trellis_r2_pf_group",
            "picked_trellis_r2_dec_up",
            "picked_trellis_r2_dec_down"
        ]
    );
    assert_eq!(
        entry_of(&p_grp, "picked_trellis_r2_dec_up"),
        "r2c_dec_up_k2_mul1"
    );

    let mut ungrp = dev.clone();
    ungrp
        .knobs
        .set("picked_trellis_relu2_decode:group_min_rows", 17)
        .unwrap();
    assert_eq!(
        names_of(&lower(&g, 0, &[(Rows, 16)], &ungrp).unwrap()),
        vec!["picked_trellis_r2_dec_up", "picked_trellis_r2_dec_down"]
    );
}

#[test]
fn dec_ergo_split_k() {
    let base = build_relu2_graph(DecSpec::ergo());
    let ep = drop_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );
    let plat = gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true);
    let dev = make_dev(
        &plat,
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        4,
        0,
    );
    let cases = [
        (1u64, 3usize, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (5, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (8, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (9, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (16, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (20, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (24, 3, "r2c_dec_up_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (32, 1, "r2c_dec_up2_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (40, 1, "r2c_dec_up2_k2_mul1", "r2c_dec_dn1_k2_mul1"),
        (64, 1, "r2c_dec_up2_k2_mul1", "r2c_dec_dn2_k2_mul1"),
    ];
    for (rows, want_sk, want_up, want_dn) in cases {
        let p = lower(&ep, 0, &[(Rows, rows)], &dev).unwrap();
        let tag = format!("gb10/ep-r0/r={rows}");
        assert_dec_picked(&p, Some(rows > 1), &tag);
        let up = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_r2_dec_up")
            .unwrap();
        assert_eq!(up.kernel.sizes()[3], want_sk, "{tag}");
        assert_eq!(entry_of(&p, "picked_trellis_r2_dec_up"), want_up, "{tag}");
        assert_eq!(entry_of(&p, "picked_trellis_r2_dec_down"), want_dn, "{tag}");
    }
    for (label, dims) in [
        ("blk_per_lt_12", [256, 8, 1024, 4096]),
        ("active_base_gt_1024", [256, 8, 8192, 6144]),
    ] {
        let g = build_relu2_graph(DecSpec {
            dims,
            ..DecSpec::ergo()
        });
        let ep_neg = drop_all_reduce(
            shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
                .unwrap()
                .graph,
        );
        let p = lower(&ep_neg, 0, &[(Rows, 24)], &dev).unwrap();
        let up = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_r2_dec_up")
            .unwrap();
        assert_eq!(up.kernel.sizes()[3], 1, "gb10/ep-r0/r=24/{label}");
    }
}

#[test]
fn dec_format_guards() {
    let plats = [
        ("gb10", gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)),
        (
            "sm89",
            gpu_plat("sm_89", "NVIDIA sm_89", 128, 1008e9, false),
        ),
    ];
    let forms = [
        ("trellis_k2_mul1", "trellis_k2_mul1"),
        ("trellis_k3_mul1", "trellis_k3_mul1"),
        ("trellis_k4_mul1", "trellis_k4_mul1"),
        ("trellis_k3_pmcgx", "trellis_k3_pmcgx"),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx"),
        ("trellis_k2_mul1", "trellis_k3_pmcgx"),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx"),
    ];
    for signs in [[true, true], [true, false], [false, true], [false, false]] {
        let g = build_relu2_graph(DecSpec {
            signs,
            ..DecSpec::tiny()
        });
        for &(uf, df) in &forms {
            for bf16 in [false, true] {
                for &(pn, ref plat) in &plats {
                    let dev = make_dev(plat, uf, df, bf16, Compute::Bf16, 1, 0);
                    let p = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
                    assert_dec_picked(&p, Some(true), &format!("{pn}/{uf}/{df}/{bf16}"));
                }
            }
        }
    }

    let plat = gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true);
    let g_extra = build_relu2_graph(DecSpec {
        extra_reader: true,
        ..DecSpec::tiny()
    });
    let dev = make_dev(
        &plat,
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        1,
        0,
    );
    for r in [1u64, 4, 32] {
        assert!(
            !names_of(&lower(&g_extra, 0, &[(Rows, r)], &dev).unwrap())
                .contains(&"picked_trellis_r2_dec_up")
        );
    }

    let g = build_relu2_graph(DecSpec::tiny());
    for (uf, df, bf16) in [
        ("trellis_k2_mul1", "trellis_k2_mul1", false),
        ("trellis_k2_mul1", "trellis_k2_mul1", true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", true),
    ] {
        let dev_exact = make_dev(&plat, uf, df, bf16, Compute::Exact, 1, 0);
        for rows in [1u64, 16] {
            assert!(
                !names_of(&lower(&g, 0, &[(Rows, rows)], &dev_exact).unwrap())
                    .contains(&"picked_trellis_r2_dec_up"),
                "exact/{uf}/{df}/{bf16}/r={rows}"
            );
        }
    }

    let mut kn = Knobs::default();
    for (k, v) in [
        ("picked_trellis_decode:max_rows", 1),
        ("picked_trellis_relu2_decode:group_min_rows", 2),
        ("picked_trellis_relu2_decode:dual_ob_min_rows", 2),
        ("picked_trellis_relu2_decode:dual_up", 1),
        ("picked_trellis_relu2_decode:up_split_k", 1),
    ] {
        kn.set(k, v).unwrap();
    }
    let mut kdev = dev.clone();
    kdev.knobs = kn;
    let kp = lower(&g, 0, &[(Rows, 2)], &kdev).unwrap();
    assert_dec_picked(&kp, Some(true), "knobs");
    assert_eq!(
        entry_of(&kp, "picked_trellis_r2_dec_up"),
        "r2c_dec_up2_k2_mul1"
    );
    assert_eq!(
        entry_of(&kp, "picked_trellis_r2_dec_down"),
        "r2c_dec_dn2_k2_mul1"
    );
}

#[test]
fn dec_flatten_symbols() {
    let dec = flatten_for(
        Backend::Cuda,
        "moe_relu2.kernel",
        include_str!("../src/trellis_relu2/decode.cu"),
    );
    for sym in [
        "r2c_dec_up_k2_mul1",
        "r2c_dec_up_k3_mul1",
        "r2c_dec_up_k4_mul1",
        "r2c_dec_up_k3_pmcgx",
        "r2c_dec_up_k4_pmcgx",
        "r2c_dec_up_gen",
        "r2c_dec_up_k2_gen",
        "r2c_dec_up2_k2_mul1",
        "r2c_dec_up2_k3_mul1",
        "r2c_dec_up2_k4_mul1",
        "r2c_dec_up2_k3_pmcgx",
        "r2c_dec_up2_k4_pmcgx",
        "r2c_dec_up2_gen",
        "r2c_dec_up2_k2_gen",
        "r2c_dec_dn1_k2_mul1",
        "r2c_dec_dn1_k3_mul1",
        "r2c_dec_dn1_k4_mul1",
        "r2c_dec_dn1_k3_pmcgx",
        "r2c_dec_dn1_k4_pmcgx",
        "r2c_dec_dn1_gen",
        "r2c_dec_dn1_k2_gen",
        "r2c_dec_dn2_k2_mul1",
        "r2c_dec_dn2_k3_mul1",
        "r2c_dec_dn2_k4_mul1",
        "r2c_dec_dn2_k3_pmcgx",
        "r2c_dec_dn2_k4_pmcgx",
        "r2c_dec_dn2_gen",
        "r2c_dec_dn2_k2_gen",
    ] {
        assert!(dec.contains(sym), "missing {sym}");
        let legacy = sym.replacen("r2c_", "r2_", 1);
        assert!(
            !dec.contains(&legacy),
            "legacy entry still exported: {legacy}"
        );
    }
}

#[test]
fn dec_cuda_parity() {
    let found = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(GpuBackend::Cuda));
    let Some(settings) = found else {
        assert!(!gpu_required(GpuBackend::Cuda), "no cuda run");
        return;
    };
    let probe = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe_plan = lower(&probe, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe_plan, &settings).unwrap().platform();
    let spec = DecSpec {
        dims: [4, 2, 256, 256],
        signs: [true, true],
        tail: false,
        extra_reader: false,
    };
    let g = build_relu2_graph(spec);
    let form = named("trellis_k2_mul1").unwrap();
    let mut rng = Noise(23);
    let pack = |e: usize, k: usize, n: usize, r: &mut Noise| -> Vec<u8> {
        let raw: Vec<u8> = (0..(e * n * k * 4 / 16))
            .map(|_| (r.word() & 0xFF) as u8)
            .collect();
        trellis::packed(k, n, 0, &raw)
    };
    let rand = |sh: Vec<usize>, r: &mut Noise| -> Tensor {
        let n: usize = sh.iter().product();
        Tensor::f32(sh, (0..n).map(|_| r.draw() * 0.4).collect())
    };
    let (e, h, f) = (4usize, 256usize, 256usize);
    let sg_in = rand(vec![h], &mut rng);
    let up_p = pack(e, h, f, &mut rng);
    let (up_su, up_sv) = (rand(vec![e, h], &mut rng), rand(vec![e, f], &mut rng));
    let dn_p = pack(e, f, h, &mut rng);
    let (dn_su, dn_sv) = (rand(vec![e, f], &mut rng), rand(vec![e, h], &mut rng));
    let sg_out = rand(vec![h], &mut rng);
    let ref_w = vec![
        sg_in.clone(),
        Tensor::f32(vec![e, f, h], form.unpack_all(&up_p)),
        up_su.clone(),
        up_sv.clone(),
        Tensor::f32(vec![e, h, f], form.unpack_all(&dn_p)),
        dn_su.clone(),
        dn_sv.clone(),
        sg_out.clone(),
    ];

    type ParityCase = (usize, bool, &'static [(&'static str, u64)]);
    let cases: &[ParityCase] = &[
        (
            16,
            false,
            &[
                ("picked_trellis_relu2_decode:group_min_rows", 17),
                ("picked_trellis_relu2_decode:dual_ob_min_rows", 17),
                ("picked_trellis_relu2_decode:up_split_k", 2),
            ],
        ),
        (
            4,
            true,
            &[
                ("picked_trellis_decode:max_rows", 1),
                ("picked_trellis_relu2_decode:dual_up", 1),
            ],
        ),
        (16, true, &[]),
    ];
    for bf16 in [false, true] {
        let base_dev = make_dev(
            &plat,
            "trellis_k2_mul1",
            "trellis_k2_mul1",
            bf16,
            Compute::Bf16,
            1,
            0,
        );
        for &(rows, grouped, overrides) in cases {
            let mut dev = base_dev.clone();
            for &(k, v) in overrides {
                dev.knobs.set(k, v).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_dec_picked(
                &plan,
                Some(grouped),
                &format!("parity/{bf16}/{rows}/{grouped}"),
            );
            let mut runner = open(plan, &settings).unwrap();
            runner.load(0, sg_in.view()).unwrap();
            runner
                .load_weight(1, &Weight::Packed(form, up_p.clone()))
                .unwrap();
            runner.load(2, up_su.view()).unwrap();
            runner.load(3, up_sv.view()).unwrap();
            runner
                .load_weight(4, &Weight::Packed(form, dn_p.clone()))
                .unwrap();
            runner.load(5, dn_su.view()).unwrap();
            runner.load(6, dn_sv.view()).unwrap();
            runner.load(7, sg_out.view()).unwrap();
            let x = rand(vec![rows, h], &mut rng);
            let ids_v: Vec<u32> = (0..rows * 2).map(|i| (i % e) as u32).collect();
            let ids = Tensor::u32(vec![rows, 2], ids_v);
            let got = runner.run(&[x.view(), ids.view()]).unwrap();
            let want = run(&g, &ref_w, 0, &[x, ids]).unwrap();
            let (g_f, w_f) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            let cos = cosine_f32(g_f, w_f);
            let err = max_abs_diff(g_f, w_f);
            let lim = if bf16 { 5e-2 } else { 5e-3 };
            assert!(
                cos > 0.999 && err < lim,
                "bf16={bf16} r={rows} g={grouped} cos={cos} err={err}"
            );
        }
    }
}

#[test]
fn dec_shard_fallback_zeros() {
    let base = build_relu2_graph(DecSpec::ergo());
    let ep = drop_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );
    let plat = gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true);
    let mut dev = make_dev(
        &plat,
        "trellis_k2_mul1",
        "trellis_k2_mul1",
        true,
        Compute::Bf16,
        4,
        0,
    );
    dev.knobs.set("rms_gather_mix:min_rows", 128).unwrap();
    dev.knobs.set("rms_scale_mix:max_rows", 1).unwrap();
    let plan = lower(&ep, 0, &[(Rows, 16)], &dev).unwrap();
    let ns = names_of(&plan);
    assert!(ns.contains(&"block_rms"), "{ns:?}");
    let dn = plan
        .steps
        .iter()
        .find(|s| s.kernel.name() == "picked_trellis_r2_dec_down")
        .unwrap();
    let launches = dn.launches();
    let Some(Arg::Value(raw)) = launches[0].args.last() else {
        panic!("expected flags value arg");
    };
    let flags = u32::from_le_bytes(raw.as_slice().try_into().unwrap());
    assert_eq!(flags & (1 << 4), 0, "unexpected skip-zero bit: {flags:#x}");
}

#[test]
fn dec_ergo_knobs() {
    let g = build_relu2_graph(DecSpec::tiny());
    let plat = gpu_plat("sm_121", "NVIDIA GB10", 48, 273e9, true);
    let inspect = |form: &str, specs: &[&str]| -> [(String, u64, u32); 2] {
        let mut dev = make_dev(&plat, form, form, true, Compute::Bf16, 1, 0);
        for spec in specs {
            dev.knobs.parse(spec).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
        ["picked_trellis_r2_dec_up", "picked_trellis_r2_dec_down"].map(|name| {
            let step = plan
                .steps
                .iter()
                .find(|s| s.kernel.name() == name)
                .unwrap_or_else(|| panic!("missing {name} for {form} {specs:?}"));
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!("expected fixed source");
            };
            let prefix = text[Backend::Cuda]
                .lines()
                .take_while(|l| l.starts_with("#define "))
                .collect::<Vec<_>>()
                .join("\n");
            let launches = step.launches();
            let Some(Arg::Value(raw)) = launches[0].args.last() else {
                panic!("expected flags arg");
            };
            let flags = u32::from_le_bytes(raw.as_slice().try_into().unwrap());
            (prefix, step.kernel.load_key().unwrap(), flags)
        })
    };

    // Default keeps the base `decode.cu` prefix defines.
    let def_k2 = inspect("trellis_k2_mul1", &[]);
    for (pre, _, _) in &def_k2 {
        for m in [
            "R2_DEC_EVICT",
            "R2_DEC_K2_BLK",
            "R2_DEC_K3_BLK",
            "R2_DEC_GEN_BLK",
        ] {
            assert!(!pre.contains(m), "unexpected default define {m} in {pre}");
        }
    }

    // `evict=0` emits `R2_DEC_EVICT 0` and updates `load_key`.
    let ev0 = inspect("trellis_k2_mul1", &["picked_trellis_relu2_decode:evict=0"]);
    for i in 0..2 {
        assert!(ev0[i].0.contains("#define R2_DEC_EVICT 0"));
        assert_ne!(ev0[i].1, def_k2[i].1);
    }

    // `bm=4` toggles `R2_BM4` and updates `load_key`.
    let bm4 = inspect("trellis_k2_mul1", &["picked_trellis_relu2_decode:bm=4"]);
    let bm8 = inspect("trellis_k2_mul1", &["picked_trellis_relu2_decode:bm=8"]);
    assert_ne!(bm4[0].2 & (1 << 8), 0);
    assert_eq!(bm8[0].2 & (1 << 8), 0);
    assert_ne!(bm4[0].1, bm8[0].1);

    // k2_min_blocks=4, k3_min_blocks=4, gen_min_blocks=3, and k2_gen cap to 2.
    let k2_mb = inspect(
        "trellis_k2_mul1",
        &["picked_trellis_relu2_decode:k2_min_blocks=4"],
    );
    assert!(k2_mb[0].0.contains("#define R2_DEC_K2_BLK 4"));
    assert!(k2_mb[1].0.contains("#define R2_DEC_K2_BLK 4"));
    assert_ne!(k2_mb[0].1, def_k2[0].1);

    let def_k3 = inspect("trellis_k3_mul1", &[]);
    let k3_mb = inspect(
        "trellis_k3_mul1",
        &["picked_trellis_relu2_decode:k3_min_blocks=4"],
    );
    assert!(!def_k3[0].0.contains("R2_DEC_K3_BLK"));
    assert!(k3_mb[0].0.contains("#define R2_DEC_K3_BLK 4"));
    assert_ne!(k3_mb[0].1, def_k3[0].1);

    let gen_mb = inspect(
        "trellis_k4_mul1",
        &["picked_trellis_relu2_decode:gen_min_blocks=3"],
    );
    assert!(gen_mb[0].0.contains("#define R2_DEC_GEN_BLK 3"));

    let k2gen_mb = inspect(
        "trellis_k1p5_pmcgx",
        &["picked_trellis_relu2_decode:gen_min_blocks=3"],
    );
    assert!(k2gen_mb[0].0.contains("#define R2_DEC_GEN_BLK 2"));
    assert!(k2gen_mb[1].0.contains("#define R2_DEC_GEN_BLK 2"));
}
