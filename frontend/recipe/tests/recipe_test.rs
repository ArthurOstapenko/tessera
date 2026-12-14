use std::path::Path;
use tessera_recipe::Recipe;

#[test]
fn glm53_gb10x4_reads() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes/glm53-gb10x4");
    let recipe = Recipe::read(&dir).unwrap();
    assert_eq!(recipe.name, "glm53-gb10x4");
    assert_eq!(
        recipe.weights.hf.as_deref(),
        Some("kindlingai/glm-5.3-exlr8-k2-k3-k4@9e25c28a2e8808d8b2599d780521fd6af24e7558")
    );
    assert_eq!(
        recipe.lower.as_ref().and_then(|l| l.favor.as_deref()),
        Some("glm53_moe")
    );
    assert!(recipe.module().unwrap().join("Cargo.toml").is_file());
    let flags = recipe.flags();
    for (f, v) in [
        ("--task", Some("generate")),
        ("--manifest", Some("bit280")),
        ("--max-model-len", Some("1048576")),
        ("--slots", Some("8")),
        ("--kv-dtype", Some("fp8")),
        ("--kv-cache-tokens", Some("1048576")),
        ("--reuse-prefix", None),
        ("--moe", Some("tp")),
        ("--sums", Some("arx")),
    ] {
        let found = flags.iter().any(|(k, val)| k == f && val.as_deref() == v);
        assert!(found, "missing flag ({f:?}, {v:?})");
    }
}

#[test]
fn hy4_flash_profiles_resolve() {
    let pin = "kindlingai/Hy4-flash-exlr8-k2-k3-k4@e423a8517d2ea804d40bece8ec4929e6ff7f73b9";
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes/hy4-flash");
    let base = Recipe::read(&dir).unwrap();
    assert_eq!(base.name, "hy4-flash");
    assert_eq!(base.weights.hf.as_deref(), Some(pin));

    let host = |arch: &str, gpus: u32, vram_gib: u64, integrated: bool| tessera_recipe::Host {
        backend: "cuda".into(),
        arch: arch.into(),
        device: String::new(),
        gpus,
        vram_bytes: vram_gib << 30,
        host_bytes: 256u64 << 30,
        integrated,
    };

    for (prof, h, manifest, slots, pool, extra) in [
        (
            "pro6000",
            host("sm_120a", 1, 96, false),
            "bit350-v3",
            "4",
            "3145728",
            &[("--max-batch-rows", Some("1024"))][..],
        ),
        (
            "gb10x1",
            host("sm_121", 1, 128, true),
            "k4",
            "5",
            "5242880",
            &[][..],
        ),
        (
            "gb10x2",
            host("sm_121", 2, 128, true),
            "k4",
            "11",
            "11534336",
            &[("--moe", Some("tp")), ("--sums", Some("arx"))][..],
        ),
    ] {
        let resolved = base.resolve_profile(None, Some(&h)).unwrap();
        assert_eq!(resolved.profile.as_deref(), Some(prof));
        assert_eq!(resolved.selection, tessera_recipe::Selection::Auto);
        let recipe = resolved.recipe;
        assert_eq!(recipe.weights.hf.as_deref(), Some(pin));
        assert_eq!(
            recipe.lower.as_ref().map(|l| l.compute),
            Some(tessera_engine::Compute::Bf16)
        );
        let flags = recipe.flags();
        let mut want = vec![
            ("--task", Some("generate")),
            ("--manifest", Some(manifest)),
            ("--weight-dtype", Some("mxfp8")),
            ("--max-model-len", Some("1048576")),
            ("--slots", Some(slots)),
            ("--kv-dtype", Some("int4")),
            ("--kv-cache-tokens", Some(pool)),
            ("--mtp", Some("5")),
            ("--spec-len", Some("5")),
        ];
        want.extend_from_slice(extra);
        for (f, v) in want {
            let found = flags.iter().any(|(k, val)| k == f && val.as_deref() == v);
            assert!(found, "{prof}: missing flag ({f:?}, {v:?})");
        }
    }
}

#[test]
fn ideogram_profiles() {
    // CUDA totals of RTX 5090, GB10, RTX 4090 and H100.
    for (quant, arch, mib, integrated, want) in [
        ("-nf4", "sm_120a", 32_120, false, "blackwell"),
        ("-fp8", "sm_121", 122_572, true, "gb10"),
        ("", "sm_121", 122_572, true, "gb10"),
        ("-nf4", "sm_89", 24_217, false, "int4"),
        ("-nf4", "sm_90", 81_089, false, "base"),
    ] {
        let recipes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../command/recipe");
        let path = recipes.join(format!("ideogram-4.6-dev{quant}.toml"));
        let recipe = Recipe::parse(&std::fs::read_to_string(&path).unwrap(), &path).unwrap();
        let mut host = tessera_recipe::Host::default();
        (host.backend, host.arch, host.gpus) = ("cuda".into(), arch.into(), 1);
        (host.vram_bytes, host.integrated) = (mib << 20, integrated);
        let resolved = recipe.resolve_profile(None, Some(&host)).unwrap();
        assert_eq!(resolved.profile.as_deref(), Some(want), "{quant}");
        let magic = resolved.recipe.serve["magic_prompt_dtype"].as_str();
        assert_eq!(magic, Some("mxfp8"), "{quant}");
    }
}
