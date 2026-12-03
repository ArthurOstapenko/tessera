//! Tests for non-gated ReLU^2 decode trellis MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Graph, NodeId, Op, PathSeg, Row, Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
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
    let add_w = |g: &mut Graph, name: &str, shape: Vec<DimExpr>| {
        let id = g.weights.len() as u32;
        let ty = TensorType::new(shape, DType::F32);
        g.weights.push(tessera_graph::Weight {
            path: vec![PathSeg::Field(name.into())],
            ty: ty.clone(),
        });
        push_node(g, Op::Weight(id), Vec::new(), ty)
    };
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
    let form = named("trellis_k2_mul1").unwrap();
    let pins = Pins::all(BF16_FORM)
        .pin("w", form)
        .pin("w_d", form)
        .pin("su", named("f32").unwrap())
        .pin("sv", named("f32").unwrap())
        .pin("su_d", named("f32").unwrap())
        .pin("sv_d", named("f32").unwrap());
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_120".into();
    plat.name = "NVIDIA sm_120".into();
    plat.units = 188;
    plat.bandwidth = 1792e9;
    let dev = Device::default()
        .on(plat)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    for rows in [1u64, 2, 4, 8] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"picked_trellis_dec_fc1")
                && names.contains(&"picked_trellis_dec_down")
                && !names.iter().any(|nm| nm.starts_with("map")),
            "rows={rows}: {names:?}"
        );
    }
}

fn pack_k2_mul1(experts: usize, in_dim: usize, out_dim: usize, rng: &mut Noise) -> Vec<u8> {
    let nbytes = experts * out_dim * in_dim * 2 / 8;
    let raw: Vec<u8> = (0..nbytes).map(|_| (rng.word() & 0xFF) as u8).collect();
    trellis::packed(in_dim, out_dim, 1, &raw)
}

#[test]
fn plain_relu2_decode_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe_plan = lower(&probe, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe_plan, &settings).unwrap().platform();
    let (experts, top_k, hidden, ffn) = (8usize, 4usize, 512usize, 256usize);
    let g = plain_relu2_graph([experts as u64, top_k as u64, hidden as u64, ffn as u64]);
    let form = named("trellis_k2_mul1").unwrap();
    let f32_f = named("f32").unwrap();
    let mut rng = Noise(1337);
    let rand_t = |shape: Vec<usize>, r: &mut Noise| {
        let n: usize = shape.iter().product();
        Tensor::f32(shape, (0..n).map(|_| r.draw() * 0.4).collect())
    };
    let packed_up = pack_k2_mul1(experts, hidden, ffn, &mut rng);
    let packed_dn = pack_k2_mul1(experts, ffn, hidden, &mut rng);
    let su = rand_t(vec![experts, hidden], &mut rng);
    let sv = rand_t(vec![experts, ffn], &mut rng);
    let sg_in = rand_t(vec![hidden], &mut rng);
    let su_d = rand_t(vec![experts, ffn], &mut rng);
    let sv_d = rand_t(vec![experts, hidden], &mut rng);
    let sg_out = rand_t(vec![hidden], &mut rng);
    let weights_f32 = vec![
        Tensor::f32(vec![experts, ffn, hidden], form.unpack_all(&packed_up)),
        su.clone(),
        sv.clone(),
        sg_in.clone(),
        Tensor::f32(vec![experts, hidden, ffn], form.unpack_all(&packed_dn)),
        su_d.clone(),
        sv_d.clone(),
        sg_out.clone(),
    ];
    for bf16 in [false, true] {
        let act_f = if bf16 { BF16_FORM } else { f32_f };
        let pins = Pins::all(act_f)
            .pin("w", form)
            .pin("w_d", form)
            .pin("su", f32_f)
            .pin("sv", f32_f)
            .pin("su_d", f32_f)
            .pin("sv_d", f32_f);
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
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.contains(&"picked_trellis_dec_fc1")
                    && names.contains(&"picked_trellis_dec_down"),
                "bf16={bf16} rows={rows}: {names:?}"
            );
            let mut exe = open(plan, &settings).unwrap();
            exe.load_weight(0, &Weight::Packed(form, packed_up.clone()))
                .unwrap();
            exe.load(1, su.view()).unwrap();
            exe.load(2, sv.view()).unwrap();
            exe.load(3, sg_in.view()).unwrap();
            exe.load_weight(4, &Weight::Packed(form, packed_dn.clone()))
                .unwrap();
            exe.load(5, su_d.view()).unwrap();
            exe.load(6, sv_d.view()).unwrap();
            exe.load(7, sg_out.view()).unwrap();
            let got = exe.run(&[x_t.view(), ids_t.view()]).unwrap();
            let cos = cosine_f32(got[0].floats().unwrap(), want[0].floats().unwrap());
            let min_cos = if bf16 { 0.99 } else { 0.999 };
            assert!(cos > min_cos, "bf16={bf16} rows={rows} cos={cos}");
        }
    }
}
