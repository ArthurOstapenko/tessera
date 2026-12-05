//! Planner, needs, source, and CUDA tests for ReLU^2 prefill.

#[derive(Clone, Copy)]
struct R2Cfg {
    experts: u64,
    top_k: u64,
    hidden: u64,
    ffn: u64,
    signs_in: bool,
    signs_out: bool,
    with_tail: bool,
    extra_relu_reader: bool,
}

use tessera_device::{Backend, flatten_for};
use tessera_gpukit::backend::picked;
use tessera_graph::{
    Act, Bf16, DType, Dim, DimExpr, DimName::Rows, Entry, EntryKind, Graph, MoeShard, NodeId,
    Numerics, Op, Output, Parts, PathSeg, Placement, Port, Role, Row, Select, Shape as GShape,
    Stage, TensorType, View, shard_mode,
};
use tessera_interp::{Tensor, run};
use tessera_lower::{
    Cluster, Compute, Device, Knobs, Limits, Pins, Plan, Platform, Settings, Source, Step, Weight,
    ZoneKind, form, lower,
};
use tessera_mem::trellis;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, graphs};

use form::{BF16_FORM, Load as Stored, named};
use graphs::{linear, push_node, with_bf16_x};
use tessera_cuda_linear as _;
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

impl R2Cfg {
    const fn new(e: u64, tk: u64, h: u64, f: u64, si: bool, so: bool, tail: bool) -> Self {
        Self {
            experts: e,
            top_k: tk,
            hidden: h,
            ffn: f,
            signs_in: si,
            signs_out: so,
            with_tail: tail,
            extra_relu_reader: false,
        }
    }
    const fn ergo() -> Self {
        Self::new(256, 8, 8192, 4096, true, true, true)
    }
    const fn small() -> Self {
        Self::new(8, 2, 256, 256, true, true, true)
    }
}

fn cuda_plat(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), arch.into(), name.into());
    (plat.units, plat.bandwidth) = (units, bw);
    plat.row.as_mut().unwrap().mxfp8_tile = mx8.then_some([16, 8, 32]);
    plat
}

fn gb10_plat() -> Platform {
    cuda_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)
}
fn sm120_plat() -> Platform {
    cuda_plat("sm_120", "NVIDIA RTX 5090", 170, 1792e9, true)
}
fn sm89_plat() -> Platform {
    cuda_plat("sm_89", "NVIDIA sm_89", 128, 1008e9, false)
}

fn r2_device(
    plat: &Platform,
    up_f: &str,
    dn_f: &str,
    bf16: bool,
    compute: Compute,
    ranks: usize,
    rank: u32,
) -> Device {
    let mut pins = Pins::default()
        .pin("w", named(up_f).unwrap())
        .pin("w.down", named(dn_f).unwrap());
    if bf16 {
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    }
    let mut dev = Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins);
    if ranks > 1 {
        dev = dev
            .zoned(Cluster::mesh(ranks, ZoneKind::Gpu))
            .ranked((0..ranks as u32).collect())
            .as_rank(rank);
    }
    dev
}

fn r2_dev(plat: &Platform, up_f: &str, dn_f: &str, bf16: bool) -> Device {
    r2_device(plat, up_f, dn_f, bf16, Compute::Bf16, 1, 0)
}

fn pf_knobs(pairs: &[(&str, u64)]) -> Knobs {
    let mut k = Knobs::default();
    for &(name, val) in pairs {
        k.set(&format!("picked_trellis_relu2_prefill:{name}"), val)
            .unwrap();
    }
    k
}

fn add_weight(g: &mut Graph, path: &[&str], shape: Vec<DimExpr>) -> NodeId {
    let (idx, ty) = (g.weights.len() as u32, TensorType::new(shape, DType::F32));
    let segs = path.iter().map(|s| PathSeg::Field((*s).into())).collect();
    g.weights.push(tessera_graph::Weight {
        path: segs,
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), vec![], ty)
}

fn add_row(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

fn ergo_moe_graph(c: R2Cfg) -> Graph {
    let (r, tk, h, f, ex) = (
        DimExpr::from(Rows),
        DimExpr::Const(c.top_k),
        DimExpr::Const(c.hidden),
        DimExpr::Const(c.ffn),
        DimExpr::Const(c.experts),
    );
    let ty = |s: Vec<DimExpr>| TensorType::new(s, DType::F32);
    let (x_ty, ids_ty) = (
        ty(vec![r.clone(), h.clone()]),
        TensorType::new(vec![r.clone(), tk.clone()], DType::U32),
    );
    let (ffn_ty, hid_ty) = (
        ty(vec![r.clone(), tk.clone(), f.clone()]),
        ty(vec![r.clone(), tk.clone(), h.clone()]),
    );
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
    let mut x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        vec![],
        x_ty.clone(),
    );
    let ids = push_node(&mut g, Op::Input { entry: 0, port: 1 }, vec![], ids_ty);
    if c.signs_in {
        let sg = add_weight(&mut g, &["signs_in"], vec![h.clone()]);
        x = add_row(&mut g, Stage::Mul, vec![x, sg], x_ty);
    }
    let sh1 = vec![r.clone(), DimExpr::Const(1), h.clone()];
    let x_rsh = push_node(
        &mut g,
        Op::View(View::Reshape(GShape(sh1.clone()))),
        vec![x],
        ty(sh1),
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
    let turn =
        |g: &mut Graph, src: NodeId, names: [&[&str]; 3], out_d: &DimExpr, in_d: &DimExpr| {
            let w = add_weight(g, names[0], vec![ex.clone(), out_d.clone(), in_d.clone()]);
            let su = add_weight(g, names[1], vec![ex.clone(), in_d.clone()]);
            let sv = add_weight(g, names[2], vec![ex.clone(), out_d.clone()]);
            let (in_ty, out_ty) = (
                ty(vec![r.clone(), tk.clone(), in_d.clone()]),
                ty(vec![r.clone(), tk.clone(), out_d.clone()]),
            );
            let w_ty = ty(vec![r.clone(), tk.clone(), out_d.clone(), in_d.clone()]);
            let wp = push_node(g, Op::Select(Select::Gather), vec![w, ids], w_ty);
            let sup = push_node(g, Op::Select(Select::Gather), vec![su, ids], in_ty.clone());
            let svp = push_node(g, Op::Select(Select::Gather), vec![sv, ids], out_ty.clone());
            let sc = add_row(g, Stage::Mul, vec![src, sup], in_ty.clone());
            let ht = add_row(g, Stage::Hadamard { block: 128 }, vec![sc], in_ty);
            let mm = push_node(g, Op::Matmul, vec![ht, wp], out_ty.clone());
            g.nodes[mm.0 as usize].numerics = Some(Numerics::default());
            let yh = add_row(g, Stage::Hadamard { block: 128 }, vec![mm], out_ty.clone());
            add_row(g, Stage::Mul, vec![yh, svp], out_ty)
        };
    let up_out = turn(&mut g, x_exp, [&["w"], &["su"], &["sv"]], &f, &h);
    let relu = add_row(&mut g, Stage::Act(Act::Relu), vec![up_out], ffn_ty.clone());
    let inner = add_row(&mut g, Stage::Mul, vec![relu, relu], ffn_ty);
    let mut cur = turn(
        &mut g,
        inner,
        [&["w", "down"], &["su", "down"], &["sv", "down"]],
        &h,
        &f,
    );
    if c.signs_out {
        let sg = add_weight(&mut g, &["signs_out"], vec![h.clone()]);
        cur = add_row(&mut g, Stage::Mul, vec![cur, sg], hid_ty.clone());
    }
    if c.with_tail {
        let en_w = add_weight(&mut g, &["expert_norm"], vec![ex, h.clone()]);
        let en = push_node(
            &mut g,
            Op::Select(Select::Gather),
            vec![en_w, ids],
            hid_ty.clone(),
        );
        let rms = add_row(&mut g, Stage::Rms { eps: 1e-6 }, vec![cur], hid_ty.clone());
        g.nodes[rms.0 as usize].numerics = Some(Numerics::default());
        let normed = add_row(&mut g, Stage::Mul, vec![rms, en], hid_ty);
        let g_ty = ty(vec![r.clone(), tk]);
        inputs.push(Port {
            role: Role::Logits,
            ty: g_ty.clone(),
        });
        let gates = push_node(&mut g, Op::Input { entry: 0, port: 2 }, vec![], g_ty);
        cur = push_node(&mut g, Op::Mix(1), vec![normed, gates], ty(vec![r, h]));
        g.nodes[cur.0 as usize].numerics = Some(Numerics::default());
    }
    let mut outputs = vec![Output {
        node: cur,
        role: Role::Logits,
    }];
    if c.extra_relu_reader {
        outputs.push(Output {
            node: relu,
            role: Role::Logits,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn step_names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

fn find_step<'a>(plan: &'a Plan, name: &str) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == name)
        .unwrap_or_else(|| panic!("missing step {name}"))
}

fn step_entry<'a>(plan: &'a Plan, name: &str) -> &'a str {
    match find_step(plan, name).kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("unexpected non-Fixed source for {name}"),
    }
}

fn has_def(plan: &Plan, name: &str, needle: &str) -> bool {
    match find_step(plan, name).kernel.source() {
        Source::Fixed { text, .. } => text.0.iter().any(|s| s.contains(needle)),
        _ => panic!("expected fixed source"),
    }
}

fn assert_pf_selected(plan: &Plan, label: &str) {
    let names = step_names(plan);
    for want in [
        "picked_trellis_r2_pf_group",
        "picked_trellis_r2_pf_prep",
        "picked_trellis_r2_pf_up",
        "picked_trellis_r2_pf_down",
    ] {
        assert!(
            names.contains(&want),
            "{label}: missing {want} in {names:?}"
        );
    }
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_mma")
            || n.starts_with("picked_trellis_pre")
            || *n == "picked_trellis_prep"),
        "{label}: unfused trellis step remained in {names:?}"
    );
}

fn assert_pf_declined(plan: &Plan, label: &str) {
    let names = step_names(plan);
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_r2_pf_")),
        "{label}: unexpected r2_pf step in {names:?}"
    );
}

fn strip_all_reduce(mut g: Graph) -> Graph {
    let ar: Vec<(NodeId, NodeId)> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| match &n.op {
            Op::Row(r) if r.0 == [Stage::AllReduce] => Some((NodeId(i as u32), n.args[0])),
            _ => None,
        })
        .collect();
    assert!(!ar.is_empty(), "shard_mode should insert AllReduce");
    let mut keep = vec![true; g.nodes.len()];
    for &(id, src) in &ar {
        keep[id.0 as usize] = false;
        for n in &mut g.nodes {
            n.args
                .iter_mut()
                .filter(|a| **a == id)
                .for_each(|a| *a = src);
        }
        g.entries[0]
            .outputs
            .iter_mut()
            .filter(|o| o.node == id)
            .for_each(|o| o.node = src);
    }
    let (mut remap, mut nodes) = (vec![NodeId(0); g.nodes.len()], Vec::new());
    for (i, mut n) in g.nodes.into_iter().enumerate() {
        if keep[i] {
            n.args.iter_mut().for_each(|a| *a = remap[a.0 as usize]);
            remap[i] = NodeId(nodes.len() as u32);
            nodes.push(n);
        }
    }
    g.entries[0]
        .outputs
        .iter_mut()
        .for_each(|o| o.node = remap[o.node.0 as usize]);
    g.nodes = nodes;
    g
}

#[test]
fn r2_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let tp = strip_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Tp)
            .unwrap()
            .graph,
    );
    let ep = strip_all_reduce(
        shard_mode(&base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );

    for (pname, plat) in [("gb10", gb10_plat()), ("sm120", sm120_plat())] {
        for (sname, g, rank) in [("tp-r0", &tp, 0u32), ("ep-r0", &ep, 0), ("ep-r1", &ep, 1)] {
            let f = "trellis_k2_mul1";
            let dev = r2_device(&plat, f, f, true, Compute::Bf16, 4, rank);
            for rows in [1u64, 4, 8, 9, 18, 36, 72] {
                assert_pf_declined(
                    &lower(g, 0, &[(Rows, rows)], &dev).unwrap(),
                    &format!("{pname}/{sname}/spec-verify={rows}"),
                );
            }
            for &rows in &[16u64, 64, 73, 74, 256, 512, 768, 896, 1023, 1024, 2048] {
                let lbl = format!("{pname}/{sname}/rows={rows}");
                let p = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
                if rows <= 72 {
                    assert_pf_declined(&p, &lbl);
                    continue;
                }
                assert_pf_selected(&p, &lbl);
                let bm128 = rows >= 1024;
                let (want_up, want_dn) = if bm128 {
                    ("r2_pf16_up_k2_mul1", "r2_pf16_dn1_k2_mul1")
                } else {
                    ("r2_pf_up_k2_mul1", "r2_pf_dn2_k2_mul1")
                };
                let up_e = step_entry(&p, "picked_trellis_r2_pf_up");
                let dn_e = step_entry(&p, "picked_trellis_r2_pf_down");
                assert_eq!((up_e, dn_e), (want_up, want_dn), "{lbl}");
            }
            let ex = r2_device(&plat, f, f, true, Compute::Exact, 4, rank);
            assert_pf_declined(&lower(g, 0, &[(Rows, 256)], &ex).unwrap(), "exact");
        }
    }
    let f = "trellis_k2_mul1";
    let d89 = r2_device(&sm89_plat(), f, f, true, Compute::Bf16, 4, 0);
    assert_pf_declined(&lower(&tp, 0, &[(Rows, 256)], &d89).unwrap(), "sm89/tp-r0");
    let mut ep_base = base.clone();
    for w in &mut ep_base.weights {
        if w.path.last() == Some(&PathSeg::Field("expert_norm".into())) {
            w.ty.placement = Placement::split(0);
        }
    }
    let ep_rgm = strip_all_reduce(
        shard_mode(&ep_base, &Parts::even(4), &|_, _, _, _| true, MoeShard::Ep)
            .unwrap()
            .graph,
    );
    let mut ep_dev = r2_device(&sm120_plat(), f, f, true, Compute::Bf16, 4, 0);
    let ep_def = lower(&ep_rgm, 0, &[(Rows, 256)], &ep_dev).unwrap();
    ep_dev.knobs = pf_knobs(&[("skip_zero", 0)]);
    let ep_nosz = lower(&ep_rgm, 0, &[(Rows, 256)], &ep_dev).unwrap();
    ep_dev.knobs = pf_knobs(&[("skip_zero", 1)]);
    let ep_sz1 = lower(&ep_rgm, 0, &[(Rows, 256)], &ep_dev).unwrap();
    let dn = "picked_trellis_r2_pf_down";
    assert_ne!(lkey(&ep_def, dn), lkey(&ep_nosz, dn));
    assert_eq!(lkey(&ep_def, dn), lkey(&ep_sz1, dn));
    let load_def = find_step(&ep_def, dn).kernel.load(0).unwrap();
    let load_nosz = find_step(&ep_nosz, dn).kernel.load(0).unwrap();
    assert_eq!(load_def.written, (2 * 512 * 8192) as f64);
    assert_eq!(load_nosz.written, (2 * 2048 * 8192) as f64);
    assert_eq!(load_def.trip.fp8_flops, load_nosz.trip.fp8_flops);
}

#[test]
fn r2_step_fusion() {
    let g = ergo_moe_graph(R2Cfg {
        with_tail: false,
        ..R2Cfg::small()
    });
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    let pf = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
    assert_eq!(
        step_names(&pf),
        vec![
            "picked_trellis_r2_pf_group",
            "picked_trellis_r2_pf_prep",
            "picked_trellis_r2_pf_up",
            "picked_trellis_r2_pf_down",
        ],
    );
}

#[test]
fn r2_format_matrix() {
    let plats = [("gb10", gb10_plat(), true), ("sm89", sm89_plat(), false)];
    let forms = [
        ("trellis_k2_mul1", "trellis_k2_mul1", true),
        ("trellis_k3_mul1", "trellis_k3_mul1", true),
        ("trellis_k4_mul1", "trellis_k4_mul1", true),
        ("trellis_k3_pmcgx", "trellis_k3_pmcgx", true),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx", true),
        ("trellis_k2_mul1", "trellis_k3_pmcgx", true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", false),
    ];
    for (si, so) in [(true, true), (true, false), (false, true), (false, false)] {
        let g = ergo_moe_graph(R2Cfg {
            signs_in: si,
            signs_out: so,
            ..R2Cfg::small()
        });
        for &(up_f, dn_f, mx8_form) in &forms {
            for bf16 in [false, true] {
                for &(pname, ref plat, has_mx8) in &plats {
                    let p = lower(&g, 0, &[(Rows, 96)], &r2_dev(plat, up_f, dn_f, bf16)).unwrap();
                    let lbl = format!("{pname}/{up_f}/{dn_f}/bf={bf16}/si={si}/so={so}");
                    if mx8_form && has_mx8 {
                        assert_pf_selected(&p, &lbl);
                    } else {
                        assert_pf_declined(&p, &lbl);
                    }
                }
            }
        }
    }
}

#[test]
fn r2_extra_reader() {
    let g = ergo_moe_graph(R2Cfg {
        extra_relu_reader: true,
        ..R2Cfg::small()
    });
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    assert_pf_declined(&lower(&g, 0, &[(Rows, 96)], &dev).unwrap(), "extra-reader");
}

fn lkey(plan: &Plan, step: &str) -> u64 {
    find_step(plan, step).kernel.load_key().expect("load key")
}

#[test]
fn knob_overrides_apply() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10_plat());
    let (p, u, d) = (
        "picked_trellis_r2_pf_prep",
        "picked_trellis_r2_pf_up",
        "picked_trellis_r2_pf_down",
    );
    let run = |k: Knobs| {
        let mut dev = r2_dev(&plat, "trellis_k2_mul1", "trellis_k2_mul1", true);
        dev.knobs = k;
        lower(&g, 0, &[(Rows, 96)], &dev).unwrap()
    };
    let lk = |pairs: &[(&str, u64)]| run(pf_knobs(pairs));
    let (pf, pf16) = (lk(&[("dual_ob", 0)]), lk(&[("bm", 128)]));
    assert_pf_selected(&pf, "knob-prefill");
    assert_pf_selected(&pf16, "knob-bm128");
    assert_eq!(step_entry(&pf, d), "r2_pf_dn1_k2_mul1");
    assert_eq!(step_entry(&pf16, u), "r2_pf16_up_k2_mul1");
    assert_eq!(step_entry(&pf16, d), "r2_pf16_dn1_k2_mul1");
    assert!(!has_def(&pf16, d, "#define R2_PF_DN_SWIZZLE 8"));
    let dn2 = lk(&[("bm", 128), ("dual_ob", 1)]);
    assert_eq!(step_entry(&dn2, d), "r2_pf_dn2_k2_mul1");
    let sh = lk(&[("bm", 128), ("dual_ob", 0), ("dn_split_half", 1)]);
    assert_eq!(step_entry(&sh, d), "r2_pf_dn1_k2_mul1");
    assert_eq!(find_step(&sh, d).kernel.needs().group_bytes, 17_472);
    assert_ne!(lkey(&pf16, d), lkey(&sh, d));
    for (base, bm, dob, shv) in [(&pf16, 128, 0, 0), (&dn2, 128, 1, 0), (&pf, 64, 0, 1)] {
        let got = lk(&[("bm", bm), ("dual_ob", dob), ("dn_split_half", shv)]);
        assert_eq!(lkey(base, d), lkey(&got, d));
    }
    let bad = "picked_trellis_relu2_prefill:dn_split_half=2";
    assert!(Knobs::default().parse(bad).is_err());
    let sz = lk(&[("bm", 128), ("dual_ob", 1), ("skip_zero", 1)]);
    assert!(lkey(&pf16, d) != lkey(&dn2, d) && lkey(&dn2, d) == lkey(&sz, d));
    let sw = lk(&[("bm", 128), ("down_swizzle", 8)]);
    assert!(has_def(&sw, d, "#define R2_PF_DN_SWIZZLE 8") && lkey(&pf16, d) != lkey(&sw, d));
    let cs = lk(&[("bm", 128), ("pre_cs", 1)]);
    let cs_d = "#define R2_PF_PRE_CS 1";
    for s in [p, u] {
        assert!(
            !has_def(&pf16, s, cs_d) && has_def(&cs, s, cs_d) && lkey(&pf16, s) != lkey(&cs, s)
        );
    }
    let blk = lk(&[
        ("prep_min_blocks", 8),
        ("up8_k2_min_blocks", 4),
        ("up_min_blocks", 1),
        ("dn_min_blocks", 1),
    ]);
    for (s, def) in [
        (p, "#define R2_PF_PREP_BLK 8"),
        (u, "#define R2_PF_UP8_K2_BLK 4"),
        (u, "#define R2_PF_UP_BLK 1"),
        (d, "#define R2_PF_DN_BLK 1"),
    ] {
        assert!(!has_def(&pf, s, def) && has_def(&blk, s, def) && lkey(&pf, s) != lkey(&blk, s));
    }
    // Plan Rows=96 (not routed picks 192) drives knob row scoping.
    let k_rule = "picked_trellis_relu2_prefill:prep_min_blocks=8";
    for (r, want) in [(96, true), (192, false)] {
        let mut k = Knobs::default();
        k.parse(&format!("{k_rule},rows={r}..{r}")).unwrap();
        assert_eq!(has_def(&run(k), p, "#define R2_PF_PREP_BLK 8"), want);
    }
}

#[test]
fn r2_needs_and_smem() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), sm120_plat());
    for (form, bm, dual_ob, up_smem, dn_smem) in [
        ("trellis_k2_mul1", 64u64, 1u64, 21_248usize, 17_472usize),
        ("trellis_k3_mul1", 64, 1, 38_400, 38_464),
        ("trellis_k4_mul1", 64, 1, 42_496, 42_560),
        ("trellis_k3_pmcgx", 64, 0, 38_400, 38_464),
        ("trellis_k4_pmcgx", 64, 0, 42_496, 42_560),
        ("trellis_k2_pmcgx", 64, 0, 42_560, 42_560),
        ("trellis_k2_mul1", 128, 1, 34_816, 17_472),
        ("trellis_k2_mul1", 128, 0, 34_816, 34_880),
        ("trellis_k3_mul1", 128, 0, 40_960, 41_024),
        ("trellis_k4_mul1", 128, 0, 43_008, 43_072),
        ("trellis_k2_pmcgx", 128, 0, 43_072, 43_072),
    ] {
        let mut dev = r2_dev(&plat, form, form, true);
        dev.knobs = pf_knobs(&[("bm", bm), ("dual_ob", dual_ob)]);
        let plan = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
        assert_pf_selected(&plan, form);
        for (name, want) in [
            ("picked_trellis_r2_pf_prep", 9_216usize),
            ("picked_trellis_r2_pf_up", up_smem),
            ("picked_trellis_r2_pf_down", dn_smem),
        ] {
            let needs = find_step(&plan, name).kernel.needs();
            assert!(
                needs.mxfp8_tile && needs.group_bytes == want,
                "{form}/{bm}/{dual_ob}/{name}"
            );
        }
        assert_eq!(
            find_step(&plan, "picked_trellis_r2_pf_group")
                .kernel
                .needs()
                .group_bytes,
            8_256
        );
    }
}

#[test]
fn r2_source_symbols() {
    let grp_flat = flatten_for(
        Backend::Cuda,
        "moe_relu2_group.kernel",
        include_str!("../src/relu2/group.cu"),
    );
    assert!(grp_flat.contains("r2_pf_group"), "missing r2_pf_group");
    let pf_flat = flatten_for(
        Backend::Cuda,
        "moe_relu2_pf.kernel",
        include_str!("../src/relu2/prefill.cu"),
    );
    for needle in [
        "r2_pf_prep",
        "R2_PF_UP_FAMILY(r2_pf_up,",
        "R2_PF_UP_FAMILY(r2_pf16_up,",
        "R2_PF_DN_FAMILY(r2_pf_dn1,",
        "R2_PF_DN_FAMILY(r2_pf_dn2,",
        "R2_PF_DN_FAMILY(r2_pf16_dn1,",
        "_k2_mul1",
        "_k3_mul1",
        "_k4_mul1",
        "_k3_pmcgx",
        "_k4_pmcgx",
        "_gen",
    ] {
        assert!(pf_flat.contains(needle), "missing {needle}");
    }
    let cfg = R2Cfg::new(4, 2, 128, 128, true, true, true);
    let (g, mut rng) = (ergo_moe_graph(cfg), Noise(19));
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let ins = [
        rand_f32(vec![2, 128], 0.5, &mut rng),
        Tensor::u32(vec![2, 2], vec![0, 2, 1, 3]),
        Tensor::f32(vec![2, 2], vec![0.6, 0.4, 0.3, 0.7]),
    ];
    let out = eval_ref(&g, &w, cfg, &ins);
    assert!(out.len() == 256 && out.iter().all(|v| v.is_finite()));
}

fn cuda_mx8_runner() -> Option<(Settings, Platform)> {
    let set = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()?;
    let g = linear(&[Dim::bounded(Rows, 256)], 64, 64);
    let p = lower(&g, 0, &[(Rows, 1)], &Device::guess(&set)).unwrap();
    let gpu = open(p, &set).unwrap().platform();
    gpu.mxfp8_tile().is_some().then_some((set, gpu))
}

fn rand_f32(shape: Vec<usize>, scale: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
}

fn rand_signs(len: usize, rng: &mut Noise) -> Tensor {
    Tensor::f32(
        vec![len],
        (0..len)
            .map(|_| if (rng.word() & 1) == 0 { 1.0 } else { -1.0 })
            .collect(),
    )
}

fn pack_trellis(e: usize, in_d: usize, out_d: usize, fname: &str, rng: &mut Noise) -> Vec<u8> {
    let (k2, _) = trellis::parse_form_half(fname).unwrap();
    let raw: Vec<u8> = (0..e * out_d * in_d * k2 as usize / 16)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(in_d, out_d, 1, &raw)
}

struct R2Weights {
    up_form: &'static dyn Stored,
    dn_form: &'static dyn Stored,
    signs_in: Option<Tensor>,
    up_w: Vec<u8>,
    up_su: Tensor,
    up_sv: Tensor,
    dn_w: Vec<u8>,
    dn_su: Tensor,
    dn_sv: Tensor,
    signs_out: Option<Tensor>,
    expert_norm: Option<Tensor>,
}

impl R2Weights {
    fn make(cfg: R2Cfg, up_name: &str, dn_name: &str, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        Self {
            up_form: named(up_name).unwrap(),
            dn_form: named(dn_name).unwrap(),
            signs_in: cfg.signs_in.then(|| rand_signs(h, rng)),
            up_w: pack_trellis(e, h, f, up_name, rng),
            up_su: rand_f32(vec![e, h], 0.5, rng),
            up_sv: rand_f32(vec![e, f], 0.5, rng),
            dn_w: pack_trellis(e, f, h, dn_name, rng),
            dn_su: rand_f32(vec![e, f], 0.5, rng),
            dn_sv: rand_f32(vec![e, h], 0.5, rng),
            signs_out: cfg.signs_out.then(|| rand_signs(h, rng)),
            expert_norm: cfg.with_tail.then(|| rand_f32(vec![e, h], 0.8, rng)),
        }
    }

    fn ref_tensors(&self, cfg: R2Cfg) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mut out: Vec<Tensor> = self.signs_in.iter().cloned().collect();
        out.push(Tensor::f32(
            vec![e, f, h],
            self.up_form.unpack_all(&self.up_w),
        ));
        out.extend([self.up_su.clone(), self.up_sv.clone()]);
        out.push(Tensor::f32(
            vec![e, h, f],
            self.dn_form.unpack_all(&self.dn_w),
        ));
        out.extend([self.dn_su.clone(), self.dn_sv.clone()]);
        out.extend(self.signs_out.iter().cloned());
        out.extend(self.expert_norm.iter().cloned());
        out
    }

    fn load_into(&self, r: &mut dyn Run) {
        let mut wi = 0u32;
        if let Some(t) = &self.signs_in {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
        for (form, w, su, sv) in [
            (self.up_form, &self.up_w, &self.up_su, &self.up_sv),
            (self.dn_form, &self.dn_w, &self.dn_su, &self.dn_sv),
        ] {
            r.load_weight(wi, &Weight::Packed(form, w.clone())).unwrap();
            r.load(wi + 1, su.view()).unwrap();
            r.load(wi + 2, sv.view()).unwrap();
            wi += 3;
        }
        for t in self.signs_out.iter().chain(&self.expert_norm) {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
    }
}

fn opt_bf16_x(g: Graph, bf16: bool) -> Graph {
    if bf16 { with_bf16_x(g) } else { g }
}

fn make_x(rows: usize, hidden: usize, bf16: bool, vals: Vec<f32>) -> (Tensor, Tensor) {
    if bf16 {
        let b: Vec<Bf16> = vals.iter().map(|&v| Bf16::from(v)).collect();
        let rf: Vec<f32> = b.iter().map(|v| f32::from(*v)).collect();
        let raw: Vec<u8> = b.iter().flat_map(|v| v.0.to_le_bytes()).collect();
        (
            Tensor::f32(vec![rows, hidden], rf),
            Tensor::from_bytes(vec![rows, hidden], DType::Bf16, &raw),
        )
    } else {
        (
            Tensor::f32(vec![rows, hidden], vals.clone()),
            Tensor::f32(vec![rows, hidden], vals),
        )
    }
}

fn make_ids(rows: usize, top_k: usize, experts: u32, rng: &mut Noise) -> Tensor {
    let mut ids = Vec::with_capacity(rows * top_k);
    for _ in 0..rows {
        let base = rng.word() % experts;
        ids.extend((0..top_k).map(|j| (base + j as u32 * 3) % experts));
    }
    Tensor::u32(vec![rows, top_k], ids)
}

fn unfused_plan(g: &Graph, rows: u64, base_dev: &Device) -> Plan {
    let mut dev = base_dev.clone();
    loop {
        let p = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let hit: Vec<String> = p
            .steps
            .iter()
            .filter(|s| s.kernel.name().starts_with("picked_trellis_r2_pf_"))
            .map(|s| s.kernel.name().to_string())
            .collect();
        if hit.is_empty() {
            let names = step_names(&p);
            assert!(
                names.contains(&"picked_trellis_group"),
                "missing group: {names:?}"
            );
            assert!(
                names
                    .iter()
                    .any(|n| n.starts_with("picked_pf_t_") || n.starts_with("picked_trellis_prep")),
                "missing unfused trellis baseline: {names:?}"
            );
            return p;
        }
        for name in hit {
            dev = dev.clone().without(&name);
        }
    }
}

fn eval_plan(plan: Plan, set: &Settings, w: &R2Weights, ins: &[Tensor]) -> Vec<f32> {
    let mut runner = open(plan, set).unwrap();
    w.load_into(&mut *runner);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    runner
        .run(&views)
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec()
}

fn eval_ref(base: &Graph, w: &R2Weights, cfg: R2Cfg, ins: &[Tensor]) -> Vec<f32> {
    run(base, &w.ref_tensors(cfg), 0, ins).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec()
}

#[test]
fn cuda_pf_parity() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x2A1E_5090);
    // Covers odd n_ob=3 (384), k2/k3/k4, signs, bf16_io, and tail.
    let cases = [
        (
            384u64,
            256u64,
            "trellis_k2_mul1",
            "trellis_k2_mul1",
            7u8,
            96u64,
        ),
        (256, 256, "trellis_k4_mul1", "trellis_k4_mul1", 1, 96),
        (256, 256, "trellis_k3_pmcgx", "trellis_k3_pmcgx", 6, 96),
        (256, 256, "trellis_k2_mul1", "trellis_k3_pmcgx", 8, 96),
    ];
    for (h, f, up_f, dn_f, mask, rows) in cases {
        let (si, so, bf16, tail) = (
            mask & 1 != 0,
            mask & 2 != 0,
            mask & 4 != 0,
            mask & 8 != 0 || mask == 7,
        );
        let cfg = R2Cfg::new(8, 2, h, f, si, so, tail);
        let base = ergo_moe_graph(cfg);
        let g = opt_bf16_x(base.clone(), bf16);
        let w = R2Weights::make(cfg, up_f, dn_f, &mut rng);
        let dev = r2_dev(&gpu, up_f, dn_f, bf16);
        let fused = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let lbl = format!("{up_f}/{dn_f}/h={h}/bf={bf16}/tail={tail}");
        assert_pf_selected(&fused, &lbl);
        let unfused = unfused_plan(&g, rows, &dev);
        let x_vals: Vec<f32> = (0..(rows * h) as usize).map(|_| rng.draw() * 0.5).collect();
        let (xr, xg) = make_x(rows as usize, h as usize, bf16, x_vals);
        let ids = make_ids(rows as usize, 2, 8, &mut rng);
        let (mut r_ins, mut g_ins) = (vec![xr, ids.clone()], vec![xg, ids]);
        if tail {
            let gates = rand_f32(vec![rows as usize, 2], 0.5, &mut rng);
            r_ins.push(gates.clone());
            g_ins.push(gates);
        }
        let ref_y = eval_ref(&base, &w, cfg, &r_ins);
        let (got, unf) = (
            eval_plan(fused, &set, &w, &g_ins),
            eval_plan(unfused, &set, &w, &g_ins),
        );
        assert!(got.iter().all(|v| v.is_finite()), "{lbl}: non-finite");
        let (cu, cr) = (cosine_f32(&got, &unf), cosine_f32(&got, &ref_y));
        assert!(cu >= 0.995 && cr >= 0.995, "{lbl}: cu={cu} cr={cr}");
    }
}

#[test]
fn cuda_pf_knobs() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x9A8B_1280);
    let cfg = R2Cfg::new(6, 2, 384, 256, true, true, false);
    let base = ergo_moe_graph(cfg);
    let g = with_bf16_x(base.clone());
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let x_vals: Vec<f32> = (0..96 * 384).map(|_| rng.draw() * 0.5).collect();
    let (xr, xg) = make_x(96, 384, true, x_vals);
    let ids = make_ids(96, 2, 6, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
    let g_ins = vec![xg, ids];
    let sw8 = &[("bm", 128), ("down_swizzle", 8), ("pre_cs", 1)][..];
    let knob_sets: &[(&str, &[(&str, u64)])] = &[
        ("bm64-dn1", &[("bm", 64), ("dual_ob", 0)]),
        ("bm128-dn2", &[("bm", 128), ("dual_ob", 1)]),
        ("bm128-dn1", &[("bm", 128), ("dual_ob", 0)]),
        ("bm128-sw8-cs1", sw8),
    ];
    for &(lbl, pairs) in knob_sets {
        let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", true);
        dev.knobs = pf_knobs(pairs);
        let plan = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
        assert_pf_selected(&plan, lbl);
        let got = eval_plan(plan, &set, &w, &g_ins);
        let ok = got.iter().all(|v| v.is_finite()) && cosine_f32(&got, &ref_y) >= 0.995;
        assert!(ok, "{lbl}");
    }
}

#[test]
fn cuda_pf_range() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x7A2E_9002);
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    let base = ergo_moe_graph(cfg);
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let ids = make_ids(48, 2, 4, &mut rng);
    // Exercises large-range overflow and tiny-range underflow in MXFP8.
    for (lbl, scale) in [("large", 8192.0f32), ("small", 2.0f32.powi(-32))] {
        for (bf16, bm) in [(false, 64u64), (true, 64), (true, 128)] {
            let g = opt_bf16_x(base.clone(), bf16);
            let x_vals: Vec<f32> = (0..48 * 256)
                .map(|i| scale * (1.0 + 0.125 * ((i % 5) as f32 - 2.0)))
                .collect();
            let (xr, xg) = make_x(48, 256, bf16, x_vals);
            let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
            let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", bf16);
            dev.knobs = pf_knobs(&[("bm", bm)]);
            let plan = lower(&g, 0, &[(Rows, 48)], &dev).unwrap();
            assert_pf_selected(&plan, lbl);
            let got = eval_plan(plan, &set, &w, &[xg, ids.clone()]);
            let finite = got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0);
            assert!(finite, "{lbl} {bf16} {bm}");
            let rmax = ref_y.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let gmax = got.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let ratio = gmax / rmax.max(1e-38);
            let ok = (0.7..=1.35).contains(&ratio) && cosine_f32(&got, &ref_y) >= 0.99;
            assert!(ok, "{lbl} {bf16} {bm}: ratio {ratio}");
        }
    }
}

#[test]
fn cuda_pf_nt16_tails() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x16A1_7A11);
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    let base = ergo_moe_graph(cfg);
    let g = with_bf16_x(base.clone());
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", true);
    let (up, dn) = ("picked_trellis_r2_pf_up", "picked_trellis_r2_pf_down");
    // Test NT=16 tails and dn_split_half second-half addressing.
    for nr in [5usize, 8, 37, 40, 69, 72, 101, 104] {
        let rows = 128usize;
        let x_vals: Vec<f32> = (0..rows * 256).map(|_| rng.draw() * 0.5).collect();
        let (xr, xg) = make_x(rows, 256, true, x_vals);
        let ids_v: Vec<u32> = (0..rows)
            .flat_map(|r| [u32::from(r >= nr), 2 + (r as u32 & 1)])
            .collect();
        let ids = Tensor::u32(vec![rows, 2], ids_v);
        let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
        for (sh, dn_e) in [(0u64, "r2_pf16_dn1_k2_mul1"), (1, "r2_pf_dn1_k2_mul1")] {
            if sh == 1 && nr <= 64 {
                continue;
            }
            dev.knobs = pf_knobs(&[("bm", 128), ("dual_ob", 0), ("dn_split_half", sh)]);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_pf_selected(&plan, &format!("nt16-tail-{nr}-sh{sh}"));
            assert_eq!(step_entry(&plan, up), "r2_pf16_up_k2_mul1");
            assert_eq!(step_entry(&plan, dn), dn_e);
            let got = eval_plan(plan, &set, &w, &[xg.clone(), ids.clone()]);
            let ok = got.iter().all(|v| v.is_finite()) && cosine_f32(&got, &ref_y) >= 0.995;
            assert!(ok, "nr={nr} sh={sh}");
        }
    }
}
