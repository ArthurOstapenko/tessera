//! Exact FP4 prefill shadow sizing and geometry validation tests.

use tessera_steps::form::named;
use tessera_steps::fp4_shadow::{estimate_bytes, out_bytes, shadow_req};
use tessera_steps::{Fp4ShadowArg, Loaded, Plan, ShadowFormat, SignSide, Slot, pack_shape};

fn slot(buf: u32, form: &'static dyn tessera_steps::form::Load, axes: &[usize]) -> Slot {
    let len: usize = axes.iter().product();
    let (dims, shape) = pack_shape(axes, len);
    Slot {
        buffer: buf,
        offset: 0,
        len,
        form,
        dims,
        shape,
    }
}

#[test]
fn qwen4_sizing() {
    let gu = out_bytes(ShadowFormat::Mxfp4p, 256, 512, 2048).unwrap() as u64;
    let dn = out_bytes(ShadowFormat::Mxfp4p, 256, 2048, 512).unwrap() as u64;
    let qkv = out_bytes(ShadowFormat::Nvfp4, 1, 8192, 2048).unwrap() as u64;
    let z = out_bytes(ShadowFormat::Nvfp4, 1, 4096, 2048).unwrap() as u64;
    let out = out_bytes(ShadowFormat::Nvfp4, 1, 2048, 4096).unwrap() as u64;
    assert_eq!(40 * (2 * gu + dn), 17_112_760_320);
    assert_eq!(40 * qkv + 30 * z + 40 * out, 707_789_240);

    let tf = named("trellis_k4_pmul1x_f16").unwrap();
    let mut plan = Plan::default();
    let mk = |w, axes| Loaded {
        weight: w,
        slot: slot(w, tf, axes),
        share: None,
        part: None,
        bytes: None,
    };
    plan.weights
        .extend([mk(0, &[256, 512, 2048]), mk(1, &[8192, 2048])]);
    assert_eq!(estimate_bytes(&plan, false), gu);
    assert_eq!(estimate_bytes(&plan, true), gu + qkv);

    let bad = Fp4ShadowArg {
        format: ShadowFormat::Nvfp4,
        weight: slot(0, tf, &[128, 64]),
        su: None,
        sv: None,
        signs: None,
        su_first: 0,
        sv_first: 0,
        sign_side: SignSide::None,
    };
    assert!(shadow_req(bad).is_none());
}
