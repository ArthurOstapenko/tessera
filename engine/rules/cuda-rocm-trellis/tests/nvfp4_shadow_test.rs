//! Lowering dispatch and isolation tests for dense NVFP4 shadows.

use tessera_cuda_gqa256 as _;
use tessera_cuda_matmul as _;
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_lower::form::PrefillShadow;
use tessera_lower::fp4_shadow::plan_bytes;
use tessera_lower::{Arg, Compute, Device, Platform, ShadowFormat};
use tessera_rule_cases::testing::nvfp4_shadow::{check_shadow_coverage, check_shadow_parity};
use tessera_rule_cases::testing::trellis::{entries, gb10, low, pinned, set_knobs, sm120};
use tessera_testkit::graphs::turned;

fn shadow_args(plan: &tessera_lower::Plan) -> Vec<ShadowFormat> {
    plan.steps
        .iter()
        .flat_map(|s| s.launches())
        .flat_map(|l| l.args)
        .filter_map(|a| match a {
            Arg::Fp4Shadow(s) => Some(s.format),
            _ => None,
        })
        .collect()
}

fn device_for(plat: &Platform, mode: PrefillShadow) -> Device {
    let mut dev = pinned(plat, Compute::Bf16, "trellis_k4_pmul1x_f16");
    dev.pins = dev.pins.with_prefill_shadow(mode);
    dev
}

#[test]
fn dense_nvfp4_shadow_dispatch() {
    let g = turned(&[Dim::bounded(Rows, 512)]);
    for plat in [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)] {
        let off = device_for(&plat, PrefillShadow::Off);
        assert!(shadow_args(&low(&g, 256, &off)).is_empty());

        let moe = device_for(&plat, PrefillShadow::Moe);
        assert!(shadow_args(&low(&g, 256, &moe)).is_empty());

        let all = device_for(&plat, PrefillShadow::All);
        // Decode and small-row batches stay on exact trellis.
        for rows in [1u64, 16, 64] {
            let dec = low(&g, rows, &all);
            assert!(
                shadow_args(&dec).is_empty()
                    && tessera_lower::fp4_shadow::plan_reqs(&dec).is_empty(),
                "decode rows={rows} must not use NVFP4 shadow"
            );
        }
        // Prefill rows use dynamic per-row W4A4 NVFP4 shadow.
        let pf = low(&g, 256, &all);
        let ents = entries(&pf, |_| true);
        assert!(ents.contains(&"tessera_nvfp4_pack_dyn"), "{ents:?}");
        assert!(ents.contains(&"tessera_nvfp4_a4"), "{ents:?}");
        assert_eq!(shadow_args(&pf), vec![ShadowFormat::Nvfp4]);
        assert_eq!(tessera_lower::fp4_shadow::plan_reqs(&pf).len(), 1);
        let a4_launch = pf
            .steps
            .iter()
            .rfind(|s| s.rule == "trellis_nvfp4_shadow")
            .unwrap()
            .launches();
        assert_eq!(a4_launch[0].args.last().and_then(Arg::f32), Some(0.0));
        assert!(plan_bytes(&pf) > 0);

        // a4=0 selects W4A16 BF16 NVFP4 prefill.
        let mut a16 = all;
        set_knobs(&mut a16, "trellis_nvfp4_shadow", ["a4=0"]);
        let e16 = entries(&low(&g, 256, &a16), |_| true);
        assert!(e16.contains(&"tessera_nvfp4_pack_bf16"), "{e16:?}");
        assert!(e16.contains(&"tessera_nvfp4_mma"), "{e16:?}");
    }
}

#[test]
fn shadow_dense_coverage() {
    check_shadow_coverage();
}

#[test]
fn shadow_gpu_parity() {
    check_shadow_parity();
}
