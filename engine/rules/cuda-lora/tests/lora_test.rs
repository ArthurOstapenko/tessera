//! Planner coverage and numerical checks for CUDA LoRA.
use tessera_cuda_lora as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend::Cuda;
use tessera_graph::{Dim, DimName::Rows, GraphOverlay, apply_overlays};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, Weight, named};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, graphs::linear, max_abs_diff};

fn has(p: &Plan, name: &str) -> bool {
    p.steps.iter().any(|s| s.kernel.name() == name)
}

#[test]
fn shared_tiles() {
    let gpu = runs().into_iter().find(|s| s.gpu() == Some(Cuda));
    let dev = match &gpu {
        Some(s) if Device::guess(s).platform.mxfp8_tile().is_some() => Device::guess(s),
        _ => Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
    };
    for (m, n, k, rank) in [
        (65, 384, 512, 16),
        (257, 1152, 256, 32),
        (128, 256, 768, 128),
        (1408, 4608, 4608, 32),
    ] {
        let g = linear(&[Dim::bounded(Rows, 2048)], k as u64, n as u64);
        let op = GraphOverlay::LowRank {
            weight: 0,
            rank: rank as u32,
            scale: 1.,
        };
        let g = apply_overlays(&g, &[op]).unwrap();
        for name in ["mxfp8_tile", "mxfp8_tile_rs"] {
            let form = named(name).unwrap();
            let pins = Pins::all(BF16_FORM).pin("w", form).activations(BF16_FORM);
            let mut d = dev.clone().pinned(pins).with_compute(Compute::Bf16);
            let plan = |d: &Device| lower(&g, 0, &[(Rows, m as u64)], d).unwrap();
            let normal = plan(&d);
            d.knobs.parse("cuda_lora:projection=1").unwrap();
            d.knobs.parse("cuda_lora:expand=1").unwrap();
            let fast = plan(&d);
            let exact = plan(&d.with_compute(Compute::Exact));
            for kernel in ["cuda_lora_expand", "cuda_lora_base"] {
                assert!(has(&fast, kernel), "{kernel}");
                assert!(!has(&normal, kernel) && !has(&exact, kernel));
            }
            let Some(s) = &gpu else { continue };
            if Device::guess(s).platform.mxfp8_tile().is_none() {
                return;
            }
            let mut rng = Noise(713);
            let mut values = |len| (0..len).map(|_| rng.draw() * 0.03).collect::<Vec<_>>();
            let ws = [
                Weight::Packed(form, form.pack_shape(&[n, k], &values(n * k))),
                Weight::Packed(BF16_FORM, BF16_FORM.pack(&values(rank * k))),
                Weight::Packed(BF16_FORM, BF16_FORM.pack(&values(n * rank))),
            ];
            let x = Tensor::f32(vec![m, k], (0..m * k).map(|_| rng.draw()).collect());
            let run = |p: Plan| {
                let mut rt = open(p, s).unwrap();
                for (i, w) in ws.iter().enumerate() {
                    rt.load_weight(i as u32, w).unwrap();
                }
                rt.run(&[x.view()]).unwrap()[0].view().to_f32().unwrap()
            };
            let (want, got) = (run(normal), run(fast));
            let diff = max_abs_diff(&want, &got);
            let cos = cosine_f32(&want, &got);
            assert!(
                diff <= 0.03125 && cos > 0.99999,
                "{name} [{m},{n},{k}] diff={diff} cos={cos}"
            );
        }
    }
}
