use tessera_graph::{DimName, EntryKind, Role, verify};
use tessera_models::qwen35::{
    mtp_config, mtp_stepper, mtp_stepper_host_embed, mtp_tap_layer, small, stepper,
    stepper_host_embed,
};

#[test]
fn tapped_stepper_unembed() {
    let mut c = small();
    c.stack.taps = vec![mtp_tap_layer(&c)];
    for g in [stepper(&c), stepper_host_embed(&c)] {
        verify(&g).expect("tapped stepper verifies");
        assert!(
            g.dims
                .iter()
                .any(|d| d.name == DimName::named("DraftVocab"))
        );
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        let unembed = g
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Forward)
            .expect("shared unembed entry");
        assert_eq!(unembed.inputs.len(), 1);
        assert_eq!(unembed.inputs[0].role, Role::Taps);
        assert!(unembed.outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(unembed.outputs.iter().any(|o| o.role == Role::Logits));
    }
}

#[test]
fn mtp_steppers_verify() {
    let base = small();
    let cfg = mtp_config(&base);
    let dev = mtp_stepper(&cfg);
    verify(&dev).expect("device-embed mtp stepper verifies");
    assert_eq!(dev.entries[0].inputs.len(), 5);
    assert!(
        !dev.entries[0]
            .outputs
            .iter()
            .any(|o| o.role == Role::Tokens)
    );
    assert!(dev.entries[0].outputs.iter().any(|o| o.role == Role::Taps));

    let host = mtp_stepper_host_embed(&cfg);
    verify(&host).expect("host-embed mtp stepper verifies");
    assert_eq!(host.entries[0].inputs.len(), 6);
    assert_eq!(host.entries[0].inputs[5].role, Role::Ple);
    assert!(
        !host.entries[0]
            .outputs
            .iter()
            .any(|o| o.role == Role::Tokens)
    );
}
