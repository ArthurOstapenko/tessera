//! Tests for non-gated ReLU^2 decode trellis MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, DimExpr, Graph, NodeId, Op, PathSeg, Row, Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load, named};
use tessera_lower::{Compute, Device, Pins, Weight};
use tessera_rule_cases::testing::trellis::{
    entry_of, fill_f32, gpu_platform, live_cuda, low, pack_form, push_weight, sm120,
};
use tessera_run::open;
use tessera_testkit::graphs::{picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32};

fn append_turned_down(g: &mut Graph, inner: NodeId, ids: NodeId, dims: [u64; 4]) -> NodeId {
    let [experts, top_k, hidden, ffn] = dims;
    let (r, tk, h, f) = (
        DimExpr::from(Rows),
        DimExpr::Const(top_k),
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
    );
    let ex = DimExpr::Const(experts);
    let add_w =
        |g: &mut Graph, name: &str, shape| push_weight(g, name, TensorType::new(shape, DType::F32));
    let w_d = add_w(g, "w_d", vec![ex.clone(), h.clone(), f.clone()]);
    let su_d = add_w(g, "su_d", vec![ex.clone(), f.clone()]);
    let sv_d = add_w(g, "sv_d", vec![ex, h.clone()]);
    let sg_out = add_w(g, "signs_out", vec![h.clone()]);
    let row_f = TensorType::new(vec![r.clone(), tk.clone(), f.clone()], DType::F32);
    let row_h = TensorType::new(vec![r.clone(), tk.clone(), h.clone()], DType::F32);
    let scale_turn = |g: &mut Graph, src: NodeId, vec_w: NodeId, ty: &TensorType, pre: bool| {
        let gathered = push_node(g, Op::Select(Select::Gather), vec![vec_w, ids], ty.clone());
        let had = Op::Row(Row(vec![Stage::Hadamard { block: 128 }]));
        let mul = Op::Row(Row(vec![Stage::Mul]));
        if pre {
            let m = push_node(g, mul, vec![src, gathered], ty.clone());
            push_node(g, had, vec![m], ty.clone())
        } else {
            let t = push_node(g, had, vec![src], ty.clone());
            push_node(g, mul, vec![t, gathered], ty.clone())
        }
    };
    let rot_in = scale_turn(g, inner, su_d, &row_f, true);
    let w_ty = TensorType::new(vec![r, tk, h, f], DType::F32);
    let pick_d = push_node(g, Op::Select(Select::Gather), vec![w_d, ids], w_ty);
    let mm_d = push_node(g, Op::Matmul, vec![rot_in, pick_d], row_h.clone());
    let scaled = scale_turn(g, mm_d, sv_d, &row_h, false);
    push_node(
        g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![scaled, sg_out],
        row_h,
    )
}

/// Pins `act` activations and `fname` trellis weights.
fn plain_pins(act: &'static dyn Load, fname: &str) -> Pins {
    let (form, f32_f) = (named(fname).unwrap(), named("f32").unwrap());
    let mut pins = Pins::all(act).pin("w", form).pin("w_d", form);
    for name in ["su", "sv", "su_d", "sv_d"] {
        pins = pins.pin(name, f32_f);
    }
    pins
}

fn plain_relu2_graph(dims: [u64; 4]) -> Graph {
    let [experts, top_k, hidden, ffn] = dims;
    let mut g = picked_trellis([experts, top_k, hidden, ffn], true, true, 0);
    let up_out = g.entries[0].outputs[0].node;
    let ffn_ty = g.nodes[up_out.0 as usize].ty.clone();
    let (r, h) = (DimExpr::from(Rows), DimExpr::Const(hidden));
    let x_in = NodeId(0);
    let ids = NodeId(1);
    let x_ty = TensorType::new(vec![r, h.clone()], DType::F32);
    let sg_ty = TensorType::new(vec![h], DType::F32);
    let sg_id = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field("signs_in".into())],
        ty: sg_ty.clone(),
    });
    g.nodes.insert(
        2,
        tessera_graph::Node {
            op: Op::Weight(sg_id),
            args: Vec::new(),
            ty: sg_ty,
            numerics: None,
        },
    );
    g.nodes.insert(
        3,
        tessera_graph::Node {
            op: Op::Row(Row(vec![Stage::Mul])),
            args: vec![x_in, NodeId(2)],
            ty: x_ty,
            numerics: None,
        },
    );
    for n in &mut g.nodes[4..] {
        for a in &mut n.args {
            a.0 = match a.0 {
                0 => 3,
                k if k >= 2 => k + 2,
                k => k,
            };
        }
    }
    let up_out = NodeId(up_out.0 + 2);
    let relu = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Act(Act::Relu)])),
        vec![up_out],
        ffn_ty.clone(),
    );
    let inner = push_node(
        &mut g,
        Op::Row(Row(vec![Stage::Mul])),
        vec![relu, relu],
        ffn_ty,
    );
    g.entries[0].outputs[0].node = append_turned_down(&mut g, inner, ids, dims);
    g
}

#[test]
fn plain_relu2_decode_selection() {
    let g = plain_relu2_graph([256, 8, 8192, 1024]);
    let pins = plain_pins(BF16_FORM, "trellis_k2_mul1");
    let ids = ["cuda", "sm_120", "NVIDIA sm_120"];
    let plat = gpu_platform(ids, 188, 1792e9, [48 * 1024, 99 * 1024], false);
    let dev = Device::default()
        .on(plat)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    for rows in [1u64, 2, 4, 8] {
        let plan = low(&g, rows, &dev);
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"picked_trellis_dec_fc1")
                && names.contains(&"picked_trellis_dec_down")
                && !names.iter().any(|nm| nm.starts_with("map")),
            "rows={rows}: {names:?}"
        );
    }
}

#[test]
fn plain_relu2_decode_parity() {
    let Some((settings, plat)) = live_cuda() else {
        return;
    };
    let (experts, top_k, hidden, ffn) = (8usize, 4usize, 512usize, 256usize);
    let g = plain_relu2_graph([experts as u64, top_k as u64, hidden as u64, ffn as u64]);
    let form = named("trellis_k2_mul1").unwrap();
    let f32_f = named("f32").unwrap();
    let mut rng = Noise(1337);
    let rand_t = |shape: Vec<usize>, r: &mut Noise| fill_f32(shape, 0.4, r);
    let packed_up = pack_form([experts, hidden, ffn], "trellis_k2_mul1", None, 1, &mut rng);
    let packed_dn = pack_form([experts, ffn, hidden], "trellis_k2_mul1", None, 1, &mut rng);
    let mut weights_f32 = vec![Tensor::f32(
        vec![experts, ffn, hidden],
        form.unpack_all(&packed_up),
    )];
    for shape in [vec![experts, hidden], vec![experts, ffn], vec![hidden]] {
        weights_f32.push(rand_t(shape, &mut rng));
    }
    weights_f32.push(Tensor::f32(
        vec![experts, hidden, ffn],
        form.unpack_all(&packed_dn),
    ));
    for shape in [vec![experts, ffn], vec![experts, hidden], vec![hidden]] {
        weights_f32.push(rand_t(shape, &mut rng));
    }
    for bf16 in [false, true] {
        let act_f = if bf16 { BF16_FORM } else { f32_f };
        let pins = plain_pins(act_f, "trellis_k2_mul1");
        let dev = Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(pins);
        for rows in [1usize, 2, 4, 8] {
            let x_t = rand_t(vec![rows, hidden], &mut rng);
            let ids_t = Tensor::u32(
                vec![rows, top_k],
                (0..rows * top_k)
                    .map(|i| ((i * 3 + 1) % experts) as u32)
                    .collect(),
            );
            let want = run(&g, &weights_f32, 0, &[x_t.clone(), ids_t.clone()]).unwrap();
            let plan = low(&g, rows as u64, &dev);
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.contains(&"picked_trellis_dec_fc1")
                    && names.contains(&"picked_trellis_dec_down"),
                "bf16={bf16} rows={rows}: {names:?}"
            );
            let mut exe = open(plan, &settings).unwrap();
            for (i, w) in weights_f32.iter().enumerate() {
                match i {
                    0 => exe.load_weight(0, &Weight::Packed(form, packed_up.clone())),
                    4 => exe.load_weight(4, &Weight::Packed(form, packed_dn.clone())),
                    _ => exe.load(i as u32, w.view()),
                }
                .unwrap();
            }
            let got = exe.run(&[x_t.view(), ids_t.view()]).unwrap();
            let cos = cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap());
            let min_cos = if bf16 { 0.99 } else { 0.999 };
            assert!(cos > min_cos, "bf16={bf16} rows={rows} cos={cos}");
        }
    }
}

#[test]
fn plain_decode_scoped() {
    let g = plain_relu2_graph([16, 4, 256, 256]);
    let pins = plain_pins(named("f32").unwrap(), "trellis_k3_pmcgx");
    let base = Device::default()
        .on(sm120("NVIDIA sm_120", 170, 1792e9))
        .with_compute(Compute::Bf16)
        .pinned(pins);
    // Plan Rows=1 drives scoping (not total_rows=4).
    for (spec, want_dual) in [
        (
            "picked_trellis_decode:dual_ob_min_rows=1,rows=1..1,chip=sm_120",
            true,
        ),
        (
            "picked_trellis_decode:dual_ob_min_rows=1,rows=4..4,chip=sm_120",
            false,
        ),
        (
            "picked_trellis_decode:dual_ob_min_rows=1,rows=1..1,chip=sm_121",
            false,
        ),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(spec).unwrap();
        let plan = low(&g, 1, &dev);
        let down = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_dec_down")
            .unwrap();
        assert_eq!(
            entry_of(down).starts_with("dec_down_d_"),
            want_dual,
            "{spec}"
        );
    }
}
