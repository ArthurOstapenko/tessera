//! Metal 4 `matmul2d` dense BF16 prefill parity and lowering tests.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::Act;
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Plan, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Weights};

const RULE: &str = "tensor_mm_metal";

#[derive(Weights)]
struct Layer {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

fn port(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

fn dense_graph(k: u64, n: u64, post: u32) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let o_ty = TensorType::new([Rows, Ffn], DType::F32);
    let out = match post {
        0..=2 | 5 | 6 => {
            let [x] = m.entry(EntryKind::Forward, [port(x_ty)]);
            let prod = x.matmul(&w.w);
            match post {
                1 => prod.act(Act::Tanh),
                2 => prod.act(Act::Sigmoid),
                5 => prod.scale(0.25).act(Act::Silu),
                6 => prod.scale(0.5).act(Act::Sigmoid).scale(2.0),
                _ => prod,
            }
        }
        3 | 4 | 7 | 8 | 9 => {
            let [x, other] = m.entry(EntryKind::Forward, [port(x_ty), port(o_ty)]);
            let prod = x.matmul(&w.w);
            match post {
                3 => prod.act(Act::Sigmoid).mul(&other),
                4 => prod.act(Act::Tanh).mul(&other),
                7 => prod.act(Act::Silu).mul(&other),
                8 => other.add(&prod),
                _ => prod.mul(&other),
            }
        }
        _ => unreachable!(),
    };
    m.finish([(Role::Logits, &out)])
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

fn fill_f32(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let vals: Vec<f32> = (0..n).map(|_| draws.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

#[test]
fn tensor_mm_matches_cpu() {
    let Some(settings) = runs()
        .into_iter()
        .find(|s| Device::guess(s).platform.backend == "metal")
    else {
        return;
    };
    let probe = Device::guess(&settings);
    if !probe.platform.limits.tensor_ops {
        return;
    }
    let mut draws = Noise(0x7e50_1234);
    let cases = [
        (64usize, 128usize, 64usize, 0u32, "tmm_bf16_32x64"),
        (512, 1024, 256, 0, "tmm_bf16_64x128"),
        (512, 1024, 256, 1, "tmm_bf16_64x128"),
        (512, 1024, 256, 2, "tmm_bf16_64x128"),
        (512, 1024, 256, 3, "tmm_bf16_64x128_gate"),
        (512, 1024, 256, 4, "tmm_bf16_64x128_gate"),
        (512, 256, 256, 5, "tmm_bf16_32x64"),
        (67, 100, 72, 0, "tmm_bf16_32x64"),
        (95, 70, 80, 5, "tmm_bf16_32x64"),
        (129, 260, 136, 3, "tmm_bf16_32x64_gate"),
        (1024, 1024, 256, 0, "tmm_bf16_64x128"),
        (1024, 256, 512, 5, "tmm_bf16_32x64"),
        (64, 32, 128, 6, "tmm_bf16_32x64"),
        (512, 1024, 256, 7, "tmm_bf16_64x128_gate"),
        (512, 1024, 256, 8, "tmm_bf16_64x128_gate"),
        (129, 260, 136, 9, "tmm_bf16_32x64_gate"),
    ];
    for (m, n, k, post, want_entry) in cases {
        let g = dense_graph(k as u64, n as u64, post);
        let dev = Device::guess(&settings)
            .pinned(Pins::all(BF16_FORM))
            .with_compute(Compute::Bf16)
            .favoring(RULE);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        assert_eq!(entries(&plan), [want_entry], "{m}x{n}x{k} post={post}");

        let w_f32 = fill_f32(vec![n, k], &mut draws);
        let w_packed = BF16_FORM.pack(w_f32.floats().unwrap());
        let w_ref = Tensor::f32(vec![n, k], BF16_FORM.unpack_all(&w_packed));
        let x = fill_f32(vec![m, k], &mut draws);
        let mut ins = vec![x];
        if matches!(post, 3 | 4 | 7 | 8 | 9) {
            ins.push(fill_f32(vec![m, n], &mut draws));
        }
        let want = run(&g, &[w_ref], 0, &ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        runner
            .load_weight(0, &tessera_lower::form::Weight::Packed(BF16_FORM, w_packed))
            .unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
        let cos = cosine_f32(got, want);
        assert!(cos > 0.9999, "{m}x{n}x{k} post={post} cos={cos}");
        let max_err = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let peak = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        assert!(
            max_err <= 0.03 * peak,
            "{m}x{n}x{k} post={post} max_err={max_err} peak={peak}"
        );
    }
}
