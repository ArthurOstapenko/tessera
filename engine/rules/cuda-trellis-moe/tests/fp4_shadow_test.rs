//! Lowering dispatch and isolation tests for MoE FP4 shadows.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{ActDtype, PrefillShadow, named};
use tessera_lower::fp4_shadow::plan_bytes;
use tessera_lower::{Arg, Compute, Device, Platform, ShadowFormat};
use tessera_rule_cases::testing::compact_scale_pins;
use tessera_rule_cases::testing::trellis::{
    MoeSpec, entries, gb10, low, moe_graph, set_knobs, sm120,
};

const K4: &str = "trellis_k4_pmul1x_f16";

fn shadow_args(plan: &tessera_lower::Plan) -> Vec<ShadowFormat> {
    plan.steps
        .iter()
        .flat_map(|s| s.launches())
        .flat_map(|l| l.args)
        .filter_map(|a| match a {
            Arg::Fp4Shadow(spec) => Some(spec.format),
            _ => None,
        })
        .collect()
}

fn dev_for(plat: &Platform, [g, u, d]: [&str; 3], mode: PrefillShadow) -> Device {
    let mut pins = compact_scale_pins(u, true)
        .pin("w.gate", named(g).unwrap())
        .pin("w.down", named(d).unwrap())
        .with_prefill_shadow(mode);
    pins.act_dtypes.moe = ActDtype::Auto;
    Device::default()
        .on(plat.clone())
        .with_compute(Compute::Bf16)
        .pinned(pins)
}

#[test]
fn moe_shadow_dispatch() {
    let mut sp = MoeSpec::default();
    (
        sp.experts, sp.top_k, sp.hidden, sp.ffn, sp.out_dim, sp.bf16_io,
    ) = (16, 4, 2048, 512, 2048, true);
    let g = moe_graph(sp, None);
    let mix = [
        "trellis_k4p5_pmul1x_f16",
        "trellis_k2p5_pmul1x_f16",
        "trellis_mix_pmul1x_f16",
    ];
    for plat in [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)] {
        let mut off = dev_for(&plat, [K4; 3], PrefillShadow::Off);
        off.pins.act_dtypes.moe = ActDtype::Fp4;
        assert!(shadow_args(&low(&g, 512, &off)).is_empty());

        let moe = dev_for(&plat, mix, PrefillShadow::Moe);
        for dec_rows in [1u64, 16, 64] {
            assert!(shadow_args(&low(&g, dec_rows, &moe)).is_empty());
        }
        let pf = low(&g, 256, &moe);
        let ents = entries(&pf, |_| true);
        assert!(ents.contains(&"ds41_mx4_guq_bn128p"), "{ents:?}");
        assert!(ents.contains(&"ds41_mx4_dmr256p_sq"), "{ents:?}");
        assert_eq!(shadow_args(&pf), vec![ShadowFormat::Mxfp4p; 4]);
        let want = 16u64 * (2 * 512 * (2048 / 32) + 2048 * (512 / 32)) * 17;
        assert_eq!(plan_bytes(&pf), want);

        let uni = dev_for(&plat, [K4; 3], PrefillShadow::Moe);
        assert_eq!(
            shadow_args(&low(&g, 256, &uni)),
            vec![ShadowFormat::Mxfp4p; 4]
        );

        for (k, gu, dn) in [
            (
                "w4a4=1",
                "ds41_mx4_gu4_bn128p_q4",
                "ds41_mx4_dm4_256p_sq_bf16",
            ),
            ("w4a4=2", "ds41_mx4_gu4_bn128p_q8", "ds41_mx4_dmr256p_sq"),
        ] {
            let mut d = moe.clone();
            set_knobs(&mut d, "cuda_trellis_fp4_shadow", [k]);
            let e = entries(&low(&g, 256, &d), |_| true);
            assert!(e.contains(&gu) && e.contains(&dn), "{k}: {e:?}");
        }
    }
    // Qwen4 E=256 top_k=8 Int8 lowers across sm_120a and sm_121a.
    (sp.experts, sp.top_k) = (256, 8);
    let q4 = moe_graph(sp, None);
    let q4f = [
        "trellis_k2p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_mix_pmul1x_f16",
    ];
    for plat in [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)] {
        let mut dev = dev_for(&plat, q4f, PrefillShadow::Moe);
        dev.pins.act_dtypes.moe = ActDtype::Int8;
        for rows in [256u64, 1024, 4096] {
            assert_eq!(
                shadow_args(&low(&q4, rows, &dev)),
                vec![ShadowFormat::Mxfp4p; 4]
            );
        }
        assert!(shadow_args(&low(&q4, 16, &dev)).is_empty());
        let fav = dev.favoring("picked_trellis_moe_prefill");
        assert!(shadow_args(&low(&q4, 1024, &fav)).is_empty());
    }
}
