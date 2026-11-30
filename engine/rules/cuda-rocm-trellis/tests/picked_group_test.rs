//! Lowering selection and large-bucket parity tests for CUDA `picked_trellis` grouping.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Limits, Pins, Platform, Source, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn cuda_platform() -> Platform {
    let mut plat = Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA sm_120".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    };
    plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let vals = (0..len).map(|_| rng.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

#[test]
fn picked_group_default() {
    let form = named("trellis_k3_pmcgx").unwrap();
    let g = picked_trellis([512, 10, 256, 256], true, true, 0);
    let dev = Device::default()
        .on(cuda_platform())
        .with_compute(Compute::Bf16)
        .pinned(Pins::default().pin("w", form));

    for (m, want) in [
        (1u64, vec!["ptr_k3_pmcgx_t"]),
        (3, vec!["ptr_k3_pmcgx_t"]),
        (4, vec!["ptr_group", "ptr_pf1_t"]),
        (8, vec!["ptr_group", "ptr_pf1_t"]),
        (24, vec!["ptr_group", "ptr_pf1_t"]),
    ] {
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
        assert_eq!(entries, want, "512-expert m={m}");
    }
}

#[test]
fn ptr_group_large_buckets() {
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &linear(&[tessera_graph::Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let form = named("trellis_k3_pmcgx").unwrap();
    let (k_bits, _) = trellis::parse_form(form.name()).unwrap();
    let mut rng = Noise(0x512E_A771);
    const INP: usize = 128;
    const OUT: usize = 128;
    const TOP_K: usize = 4;
    const M: usize = 16;

    // Cover multi-chunk SMEM and global scratch bucket counts.
    for count in [256usize, 512, 1023, 1024] {
        let g = picked_trellis([count, TOP_K, INP, OUT].map(|d| d as u64), true, true, 0);
        let raw_entries: Vec<u8> = (0..count * OUT * INP * k_bits as usize / 8)
            .map(|_| (rng.word() & 0xFF) as u8)
            .collect();
        let bytes = trellis::packed(INP, OUT, 1, &raw_entries);
        let su = rand_tensor(vec![count, INP], &mut rng);
        let sv = rand_tensor(vec![count, OUT], &mut rng);
        let x = rand_tensor(vec![M, INP], &mut rng);
        // Spread ids across chunks, clustered experts, and boundary buckets.
        let mut ids = Vec::with_capacity(M * TOP_K);
        for i in 0..(M * TOP_K) {
            let e = match i % 5 {
                0 => 0u32,
                1 => 255.min(count - 1) as u32,
                2 => 256.min(count - 1) as u32,
                3 => (count - 1) as u32,
                _ => ((i * 73 + 17) % count) as u32,
            };
            ids.push(e);
        }
        let ids_t = Tensor::u32(vec![M, TOP_K], ids);
        let ref_w = vec![
            Tensor::f32(vec![count, OUT, INP], form.unpack_all(&bytes)),
            su.clone(),
            sv.clone(),
        ];
        let inputs = vec![x, ids_t];
        let want = run(&g, &ref_w, 0, &inputs).unwrap();

        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Exact)
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, M as u64)], &dev).unwrap();
        assert!(
            plan.steps.iter().any(|s| matches!(
                s.kernel.source(),
                Source::Fixed {
                    entry: "ptr_group",
                    ..
                }
            )),
            "count={count} expected ptr_group"
        );
        let mut runner = open(plan, &settings).unwrap();
        runner.load_weight(0, &Weight::Packed(form, bytes)).unwrap();
        runner.load(1, su.view()).unwrap();
        runner.load(2, sv.view()).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);

        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos >= 0.9999, "count={count}: cos={cos} max_abs={diff}");
    }
}
