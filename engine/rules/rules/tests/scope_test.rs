//! Plan-row knob scoping for `bf16_multi` SwiGLU and `gdn_ab`.

use tessera_rule_cases::testing::cuda::cuda_host;
use tessera_rule_cases::testing::scope;
use tessera_rules as _;

use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins};
use tessera_testkit::graphs::{GdnAb, Swiglu, gdn_ab, swiglu};

#[test]
fn rules_knob_scope() {
    let base = Device::default().on(cuda_host("sm_121a", "NVIDIA GB10", 99 * 1024, true, None));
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
