//! Plan-row knob scoping for `bf16_multi` SwiGLU and `gdn_ab`.

use tessera_rule_cases::testing::scope;
use tessera_rules as _;

use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Platform};
use tessera_testkit::graphs::{GdnAb, Swiglu, gdn_ab, swiglu};

#[test]
fn rules_knob_scope() {
    let mut lim = Limits::assumed();
    (lim.group_bytes, lim.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    let mut plat = Platform::assumed(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121a".into(), "NVIDIA GB10".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    plat.row.as_mut().unwrap().bf16_tile = Some([16, 8, 16]);
    let base = Device::default().on(plat);
    let (m, g) = (
        base.clone().pinned(Pins::all(BF16_FORM).outputs(F32_FORM)),
        base.pinned(
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(F32_FORM),
        ),
    );
    let s = Swiglu {
        k: 2048,
        n: 512,
        max_rows: 16,
        flip: false,
    };
    scope::gt(swiglu(&s), &m, "cuda_bf16_multi:warps=1", [32, 64]);
    let gab = GdnAb {
        k: 2048,
        n: 32,
        max_rows: 16,
    };
    scope::gt(gdn_ab(&gab), &g, "cuda_gdn_ab:warps=8", [256, 128]);
}
