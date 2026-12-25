//! Lowering and live CUDA parity for `cuda_dot_gate`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, TensorType as TT};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, Platform, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair_of};
use tessera_trace::{EntryKind::Forward, Model, Port, Role::Logits as L};

fn dot_gate_graph(hc: u64, hid: u64, dt: DType, norm: bool, save: bool, col_gain: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64)]);
    let (r, c) = (DimExpr::from(Rows), DimExpr::Const);
    let port = |dims| Port {
        role: L,
        ty: TT::new(dims, dt),
    };
    let hch = vec![r.clone(), c(hc), c(hid)];
    let mut ps = vec![port(hch.clone()), port(hch), port(vec![r.clone(), c(hid)])];
    if norm {
        ps.push(port(if col_gain {
            vec![r.clone(), c(1)]
        } else {
            vec![c(hc * hid)]
        }));
    }
    let ins = m.entry_many(Forward, &ps);
    let dot = ins[0].mul(&ins[1]).mean(2).scale((hid as f32).sqrt());
    let gate = dot.act(Act::SignedSqrt).act(Act::Sigmoid);
    let ve = ins[2].reshape(vec![r.clone(), c(1), c(hid)]).expand(1, hc);
    let ge = gate.reshape(vec![r.clone(), c(hc), c(1)]).expand(2, hid);
    let gv = ve.mul(&ge);
    if !norm {
        return m.finish([(L, &gv)]);
    }
    let gain = if col_gain {
        ins[3].expand(1, hc * hid)
    } else {
        ins[3].clone()
    };
    let rf = gv.rms(1e-6).reshape(vec![r, c(hc * hid)]);
    let gvn = rf.add(&rf.mul(&gain));
    if save {
        m.finish([(L, &gvn), (L, &gv.scale(0.5))])
    } else {
        m.finish([(L, &gvn)])
    }
}

#[test]
fn dot_gate_parity() {
    let mut sm120 = Platform::preset("cuda", "sm_120").unwrap();
    sm120.units = 188;
    let sm121 = Platform::preset("cuda", "sm_121").unwrap();
    let gpu = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda));
    let mut rng = Noise(0x4447_4D31);
    for (rows, hc, hid, bf16, norm, save) in [
        (4u64, 4u64, 2048u64, true, true, false),
        (1, 4, 2048, true, true, true),
        (8, 4, 2048, true, true, true),
        (62, 4, 2048, true, true, true),
        (3, 4, 2560, true, true, true),
        (2, 4, 60, false, true, true),
        (4, 4, 256, true, false, false),
        (2, 4, 60, false, false, false),
    ] {
        let dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let g = dot_gate_graph(hc, hid, dt, norm, save, false);
        let pins = Pins::all(form).activations(form).outputs(form);
        let want_k = if norm {
            "cuda_dot_gate_norm"
        } else {
            "cuda_dot_gate_mul"
        };
        for plat in [&sm120, &sm121] {
            let dev = Device::guess(&Settings::default())
                .on(plat.clone())
                .pinned(pins.clone());
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(plan.steps.iter().any(|s| s.kernel.name() == want_k));
            assert!(plan.steps.iter().all(|s| s.rule != "mean"));
        }
        let Some(s) = &gpu else { continue };
        let dev = Device::guess(s).pinned(pins);
        let mut rt = open(lower(&g, 0, &[(Rows, rows)], &dev).unwrap(), s).unwrap();
        for i in 0..rt.plan().steps.len() {
            assert_eq!(rt.step_attrs(i).unwrap().local_bytes, 0, "spill {i}");
        }
        let (r, c, h) = (rows as usize, hc as usize, hid as usize);
        let mut mk = |shape: Vec<usize>, sc: f32| {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|_| rng.draw() * sc).collect();
            x_pair_of(shape, vals, bf16)
        };
        let ((kf, kg), (qf, qg), (vf, vg)) = (
            mk(vec![r, c, h], 0.5),
            mk(vec![r, c, h], 0.5),
            mk(vec![r, h], 0.5),
        );
        let (mut ref_in, mut gpu_in) = (vec![kf, qf, vf], vec![kg, qg, vg]);
        if norm {
            let (gf, gg) = mk(vec![c * h], 0.25);
            ref_in.push(gf);
            gpu_in.push(gg);
        }
        let want = run(
            &dot_gate_graph(hc, hid, DType::F32, norm, save, false),
            &[],
            0,
            &ref_in,
        )
        .unwrap();
        let views: Vec<_> = gpu_in.iter().map(Tensor::view).collect();
        let got = rt.run(&views).unwrap();
        let tol = if bf16 { 6e-2 } else { 2e-4 };
        for (wt, gt) in want.iter().zip(&got) {
            let (wf, gf) = (wt.view().to_f32().unwrap(), gt.view().to_f32().unwrap());
            let (diff, cos) = (max_abs_diff(&wf, &gf), cosine_f32(&wf, &gf));
            assert!(
                diff <= tol && cos >= 0.9998,
                "r={rows} h={hid} {diff} {cos}"
            );
        }
    }
    let col_g = dot_gate_graph(4, 4, DType::Bf16, true, false, true);
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::guess(&Settings::default()).on(sm120).pinned(pins);
    let plan = lower(&col_g, 0, &[(Rows, 16)], &dev).unwrap();
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_dot_gate_norm")
    );
}
