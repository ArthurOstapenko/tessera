//! CUDA picked trellis selection and parity tests.

use tessera_device_linear as _;
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Settings, Source, Weight, explain, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const EXPERTS: usize = 8;
const TOP_K: usize = 4;
const INP: usize = 256;
const OUT: usize = 256;

fn cuda_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(limits)
    }
}

fn rand_tensor(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let len: usize = shape.iter().product();
    let vals = (0..len).map(|_| rng.draw() * 0.5).collect();
    Tensor::f32(shape, vals)
}

fn pack_weights(fname: &str, widths: Option<&[u32]>, side: u32, rng: &mut Noise) -> Vec<u8> {
    if let Some(ws) = widths {
        let (mut buf, offsets) = trellis::alloc_mixed(INP, OUT, side, ws);
        for (&off, &k) in offsets.iter().zip(ws) {
            let end = off + INP * OUT * k as usize / 8;
            buf[off..end].fill_with(|| (rng.word() & 0xFF) as u8);
        }
        return buf;
    }
    let (k, _) = trellis::parse_form(fname).unwrap();
    let entries: Vec<u8> = (0..EXPERTS * OUT * INP * k as usize / 8)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(INP, OUT, side, &entries)
}

struct GpuEnv<'a> {
    platform: &'a Platform,
    settings: &'a Settings,
}

fn run_gpu(
    env: &GpuEnv<'_>,
    g: &tessera_graph::Graph,
    m: u64,
    packed: &Weight,
    extra_weights: &[Tensor],
    inputs: &[Tensor],
    bf16_out: bool,
) -> Tensor {
    let Weight::Packed(form, _) = packed else {
        panic!("expected packed weight");
    };
    let mut pins = Pins::default().pin("w", *form);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default().on(env.platform.clone()).pinned(pins);
    let plan = lower(g, 0, &[(Rows, m)], &dev).unwrap();
    assert!(
        plan.steps.iter().any(|s| s.rule == "picked_trellis"),
        "{} m={m} bf16={bf16_out} missed picked_trellis",
        form.name()
    );
    let mut runner = open(plan, env.settings).unwrap();
    runner.load_weight(0, packed).unwrap();
    for (idx, w) in extra_weights.iter().enumerate() {
        runner.load((idx + 1) as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap().remove(0)
}

#[test]
fn cuda_picked_trellis_selection() {
    let cuda = cuda_platform();
    let cases = [
        ("trellis_mix_pmcgx", true, true, 0u32, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, false, 1, "ptr_pmcgx_t"),
        ("trellis_mix_pmcgx", true, true, 2, "ptr_pmcgx_t"),
        ("trellis_k2_pmcgx", true, true, 0, "ptr_pmcgx_t"),
        ("trellis_k3_pmcgx", true, true, 0, "ptr_k3_pmcgx_t"),
        ("trellis_k4_pmcgx", true, true, 0, "ptr_k4_pmcgx_t"),
        ("trellis_mix_pmcgx", false, true, 0, "ptr_gen"),
        ("trellis_mix", true, true, 0, "ptr_gen"),
        ("trellis_mix_mul1", true, true, 0, "ptr_gen"),
    ];
    for (fname, turned, repeat, post, want_entry) in cases {
        let g = picked_trellis([128, 8, 2304, 1152], turned, repeat, post);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.rule == "picked_trellis")
            .unwrap_or_else(|| {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                panic!("{fname} turned={turned} post={post}: missed picked_trellis ({names:?})")
            });
        let Source::Fixed { entry, .. } = step.kernel.source() else {
            panic!("expected fixed source");
        };
        assert_eq!(entry, want_entry, "{fname} turned={turned} post={post}");
        let r = explain(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(!r.has_fallbacks(), "{fname}: {}", r.format(10));
    }
}

#[test]
fn cuda_picked_trellis_parity() {
    let Some(settings) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let probe = lower(
        &linear(&[Dim::bounded(Rows, 64)], 64, 64),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let mut rng = Noise(0xC0DA_91C3);
    let mix_w = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let cases = [
        ("trellis_k2_pmcgx", None, true, true, 0u32, 1u32, 1u64),
        ("trellis_k3_pmcgx", None, true, false, 1, 2, 4),
        ("trellis_k4_pmcgx", None, true, true, 2, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 1, 2, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 2, 1, 4),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), false, true, 0, 1, 2),
        ("trellis_mix", Some(&mix_w[..]), true, true, 0, 1, 1),
        ("trellis_mix_mul1", Some(&mix_w[..]), true, true, 0, 2, 2),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, true, 0, 1, 64),
        ("trellis_mix_pmcgx", Some(&mix_w[..]), true, false, 2, 2, 72),
    ];
    for (fname, widths, turned, repeat, post, side, m) in cases {
        let g = picked_trellis(
            [EXPERTS, TOP_K, INP, OUT].map(|d| d as u64),
            turned,
            repeat,
            post,
        );
        let form = named(fname).unwrap();
        let bytes = pack_weights(fname, widths, side, &mut rng);
        let mut ref_w = vec![Tensor::f32(
            vec![EXPERTS, OUT, INP],
            form.unpack_all(&bytes),
        )];
        let mut extra_w = Vec::new();
        if turned {
            extra_w.push(rand_tensor(vec![EXPERTS, INP], &mut rng));
            extra_w.push(rand_tensor(vec![EXPERTS, OUT], &mut rng));
        }
        if post == 1 {
            extra_w.push(rand_tensor(vec![OUT], &mut rng));
        }
        ref_w.extend(extra_w.iter().cloned());

        let ms = m as usize;
        let x_shape = match repeat {
            true => vec![ms, INP],
            false => vec![ms, TOP_K, INP],
        };
        let ids: Vec<u32> = (0..ms * TOP_K).map(|i| (i % EXPERTS) as u32).collect();
        let mut inputs = vec![
            rand_tensor(x_shape, &mut rng),
            Tensor::u32(vec![ms, TOP_K], ids),
        ];
        if post == 2 {
            inputs.push(rand_tensor(vec![ms, TOP_K, OUT], &mut rng));
        }

        let want = run(&g, &ref_w, 0, &inputs).unwrap();
        let packed = Weight::Packed(form, bytes);
        let env = GpuEnv {
            platform: &platform,
            settings: &settings,
        };
        let got = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, false);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(
            cos >= 0.9999,
            "{fname} turned={turned} post={post} side={side} m={m}: cos={cos} max_abs={diff}"
        );
        if fname == "trellis_mix_pmcgx" && post == 0 {
            let got_bf = run_gpu(&env, &g, m, &packed, &extra_w, &inputs, true);
            let want_bf = BF16_FORM.roundtrip(want[0].floats().unwrap());
            let cos_bf = cosine_f32(got_bf.floats().unwrap(), &want_bf);
            assert!(cos_bf >= 0.9999, "{fname} bf16: cos={cos_bf}");
        }
    }
}
