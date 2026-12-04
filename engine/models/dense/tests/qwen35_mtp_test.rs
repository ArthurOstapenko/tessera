use tessera_graph::{DimName, EntryKind, Role, verify};
use tessera_models_dense::qwen35::{
    mtp_config, mtp_stepper, mtp_stepper_host_embed, mtp_tap_layer, small, stepper,
    stepper_host_embed,
};

#[test]
fn tapped_stepper_unembed() {
    let mut c = small();
    c.stack.taps = vec![mtp_tap_layer(&c)];
    for g in [stepper(&c), stepper_host_embed(&c)] {
        verify(&g).unwrap();
        assert!(
            g.dims
                .iter()
                .any(|d| d.name == DimName::named("DraftVocab"))
        );
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        let u = g
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Forward)
            .unwrap();
        assert_eq!(u.inputs.len(), 1);
        assert_eq!(u.inputs[0].role, Role::Taps);
        assert!(u.outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(u.outputs.iter().any(|o| o.role == Role::Logits));
    }
}

#[test]
fn mtp_steppers_verify() {
    let cfg = mtp_config(&small());
    for (g, host) in [
        (mtp_stepper(&cfg), false),
        (mtp_stepper_host_embed(&cfg), true),
    ] {
        verify(&g).unwrap();
        assert_eq!(g.entries[0].inputs.len(), if host { 6 } else { 5 });
        assert!(!g.entries[0].outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        if host {
            assert_eq!(g.entries[0].inputs[5].role, Role::Ple);
        }
    }
}
