/// Bodies built below sm_120 trap, so a wrong pick fails.
#[test]
fn old_chips_trap() {
    let rules = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for krate in ["cuda-dit", "cuda-nvfp4", "cuda-sage"] {
        let silent = tessera_codegen::guards::silent_entries_in(&rules.join(krate));
        assert!(silent.is_empty(), "{krate}: {silent:?}");
    }
}
