#[test]
fn reads_variables() {
    // SAFETY: no other test in this crate reads the environment.
    unsafe {
        std::env::set_var("TESSERA_LANES", "8");
        std::env::set_var("TESSERA_EMULATE", "cuda");
        std::env::set_var("TESSERA_BACKEND", "host");
        std::env::set_var("TESSERA_CHECK", "/shared/check");
        std::env::set_var("TESSERA_MEMORY", "24G");
        std::env::set_var("TESSERA_READS", "direct");
        std::env::set_var("TESSERA_KERNEL_CACHE", "/tmp/kcache");
        std::env::set_var("TESSERA_NVRTC", "--maxrregcount=128 -use_fast_math");
        std::env::set_var("TESSERA_DUMP_SITES", "/tmp/sites.jsonl");
        std::env::set_var("TESSERA_ATTIC", "/tmp/attic.sock");
        std::env::set_var("TESSERA_ATTIC_KEY_FILE", "/tmp/attic.key");
    }
    let s = crate::read();
    assert_eq!(s.host_lanes, 8);
    assert_eq!(s.emulate, Some(tessera_engine::Backend::Cuda));
    assert_eq!(s.gpu(), None);
    assert_eq!(s.memory, tessera_engine::Memory::Bytes(24 << 30));
    assert_eq!(s.reads, tessera_engine::Reads::Direct);
    assert_eq!(s.check, Some(std::path::PathBuf::from("/shared/check")));
    assert_eq!(
        s.kernel_cache,
        Some(std::path::PathBuf::from("/tmp/kcache"))
    );
    assert_eq!(s.nvrtc, vec!["--maxrregcount=128", "-use_fast_math"]);
    assert_eq!(
        s.dump_sites,
        Some(std::path::PathBuf::from("/tmp/sites.jsonl"))
    );
    assert_eq!(
        s.attic,
        Some(tessera_engine::Attic {
            socket: std::path::PathBuf::from("/tmp/attic.sock"),
            key_file: std::path::PathBuf::from("/tmp/attic.key"),
        })
    );
    // Knobs replace the settings until an empty list restores them.
    let set = |k: &str, v: &str| crate::knobs(&[(k.to_string(), v.to_string())]);
    assert!(set("profile", "dynamic").is_ok());
    assert!(crate::read().asks.is_some());
    assert!(set("profile", "lots").is_err());
    assert!(set("lanes", "4").is_err());
    assert!(crate::knobs(&[]).is_ok());
    assert!(crate::read().asks.is_none());
    assert_eq!(crate::read().host_lanes, 8);
}

#[test]
fn decide_stops_unbuilt_gpu() {
    use crate::decide;
    use tessera_engine::{Backend, Pick};
    let cuda = || Some(Backend::Cuda);
    let err = decide(None, || None, cuda).unwrap_err();
    assert!(err.contains("--features cuda"), "{err}");
    assert_eq!(decide(Some(Pick::Host), || None, cuda), Ok(Pick::Host));
    assert_eq!(decide(Some(Pick::Cpu), || None, cuda), Ok(Pick::Cpu));
    assert_eq!(decide(None, || None, || None), Ok(Pick::Host));
    assert_eq!(decide(None, cuda, || None), Ok(Pick::Gpu(Backend::Cuda)));
}
