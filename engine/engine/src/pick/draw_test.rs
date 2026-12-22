use crate::Steps;
use crate::pick::masks_logits;
use tessera_graph::Role;
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_trace::Norm;

#[test]
fn device_masks_need_mask() {
    let mut c = Config::toy(1, 16);
    c.stack.steps = Steps::Masked;
    let mut g = stepper::<Norm, Swiglu>(&c);
    assert!(masks_logits(&g, 0));
    // Logits taken before the mask would leak banned tokens.
    let out = g.entries[0]
        .outputs
        .iter_mut()
        .find(|o| o.role == Role::Logits);
    let out = out.unwrap();
    out.node = g.nodes[out.node.0 as usize].args[0];
    assert!(!masks_logits(&g, 0));
}
