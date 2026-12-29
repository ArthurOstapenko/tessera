//! Shared helpers for CUDA NVFP4 integration tests.
#![allow(dead_code)]

use tessera_graph::{DType, DimName::Rows, Graph, Op, Port, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, lower};
use tessera_rule_cases::testing::cuda::{cuda_gb10, cuda_settings_strict, gpu_out, with_knobs};
use tessera_rule_cases::testing::linear::{pin_projs, proj_graph, rand_tensor};
use tessera_run::open;
use tessera_testkit::Noise;
use tessera_trace::Role;

pub fn logits_port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

pub fn set_bf16_inputs(mut g: Graph, ports: &[u32]) -> Graph {
    for &port in ports {
        g.entries[0].inputs[port as usize].ty.dtype = DType::Bf16;
        for n in &mut g.nodes {
            if matches!(n.op, Op::Input { port: p, .. } if p == port) {
                n.ty.dtype = DType::Bf16;
            }
        }
    }
    g
}

pub fn live_cuda(a4: bool) -> Option<Settings> {
    cuda_settings_strict().filter(|set| {
        let p = tessera_run::sizer::platform(set);
        let cuda = tessera_gpukit::backend::Backend::Cuda;
        assert!(p.backend == cuda.name() || !tessera_gpukit::testing::gpu_required(cuda));
        p.backend == cuda.name()
            && p.bf16_tile().is_some()
            && (!a4 || matches!(p.arch.as_str(), "sm_120" | "sm_121" | "sm_120a" | "sm_121a"))
    })
}

pub fn make_dev(arch: &str, pins: Pins, a4: &str, multi: bool) -> Device {
    let mut d = Device::default()
        .on(cuda_gb10(arch))
        .pinned(pins)
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    d.knobs.parse(&format!("nvfp4:a4={a4}")).unwrap();
    if multi {
        d.knobs.parse("nvfp4:multi=1").unwrap();
    }
    d
}

pub fn run_plan(plan: Plan, set: &Settings, weights: &[&Tensor], ins: &[Tensor]) -> Vec<Vec<f32>> {
    let mut runner = open(plan, set).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    runner
        .run(&views)
        .unwrap()
        .into_iter()
        .map(|t| t.floats().unwrap().to_vec())
        .collect()
}

pub fn quant_static(vals: &[f32], scale: f32, bf: bool) -> Vec<f32> {
    let blocks = named("nvfp4_g16").unwrap();
    let mut x = if bf {
        BF16_FORM.roundtrip(vals)
    } else {
        vals.to_vec()
    };
    x.iter_mut().for_each(|a| *a /= scale);
    x = blocks.roundtrip(&x);
    x.iter_mut().for_each(|a| *a *= scale);
    x
}

pub fn quant_dyn_rows(vals: &[f32], m: usize, k: usize, bf: bool) -> Vec<f32> {
    let blocks = named("nvfp4_g16").unwrap();
    let mut x_q = if bf {
        BF16_FORM.roundtrip(vals)
    } else {
        vals.to_vec()
    };
    for r in 0..m {
        let row = &mut x_q[r * k..(r + 1) * k];
        let row_mx = row.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let row_sc = if row_mx > 1e-26f32 {
            row_mx * (1.0f32 / (6.0f32 * 448.0f32))
        } else {
            0.0f32
        };
        if row_sc > 0.0f32 {
            row.iter_mut().for_each(|a| *a /= row_sc);
            let rt = blocks.roundtrip(row);
            for (dst, src) in row.iter_mut().zip(rt) {
                *dst = src * row_sc;
            }
        } else {
            row.fill(0.0);
        }
    }
    x_q
}

pub fn edge_rows(rng: &mut Noise, m: usize, k: usize) -> Vec<f32> {
    let mut vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
    vals[0..k].fill(0.0);
    vals[k..2 * k].fill(0.0);
    vals[k] = 1e-37;
    for v in &mut vals[2 * k..3 * k] {
        *v *= 15.0;
    }
    vals
}

#[allow(clippy::too_many_arguments)]
pub fn check_multi_projs(
    ns: &[u64],
    k: usize,
    ms: &[u64],
    a4: &str,
    scales: &[f32],
    siblings: usize,
    live: &Option<Settings>,
    rng: &mut Noise,
) {
    let nv = named("nvfp4").unwrap();
    let g = proj_graph(ns, k as u64, 0);
    let mut pins = pin_projs(ns.len(), F32_FORM, nv);
    for (i, &v) in scales.iter().enumerate() {
        if v > 0.0 {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert(format!("proj_{i}"), v);
        }
    }
    let base = make_dev("sm_121", pins, a4, false);
    let multi = with_knobs(base.clone(), "nvfp4", &["multi=1"]);
    let weights: Vec<_> = ns
        .iter()
        .map(|&n| rand_tensor(rng, vec![n as usize, k], 0.125, nv))
        .collect();
    let ws: Vec<_> = weights.iter().collect();
    for &m in ms {
        let at = [(Rows, m)];
        let p = lower(&g, 0, &at, &multi).unwrap();
        let mm = p
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_nvfp4_mm");
        assert_eq!(mm.clone().count(), ns.len() - siblings);
        assert_eq!(mm.map(|s| s.also.len()).sum::<usize>(), siblings);
        if let Some(set) = live {
            let input = [rand_tensor(rng, vec![m as usize, k], 1.0, F32_FORM)];
            let a = gpu_out(lower(&g, 0, &at, &base).unwrap(), set, &ws, &input);
            assert_eq!(gpu_out(p, set, &ws, &input), a, "multi mismatch m={m}");
        }
    }
}
