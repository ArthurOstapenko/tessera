use crate::dflash_ple::resolve_target_vocab as resolve;
use tessera_engine::dflash::TargetVocab;

#[test]
fn target_vocab_resolution() {
    let d = tessera_testkit::Scratch::new("tv-res");
    let (tgt, drf, f) = (d.join("tgt"), d.join("drf"), "t/v.safetensors");
    let put = |p: std::path::PathBuf, b: &[u8]| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b).unwrap();
        p
    };
    let base = put(tgt.join("dense/exlr8-vocab.safetensors"), b"stock-vocab");
    let over = put(drf.join(f), b"override-vocab");
    let hb = "8cdbbb887e6604579c05941332ebc06ccea9c25e1769ed663a3db2d28015ee31";
    let ho = "5e18054ddb1d27cab7a67ac326d1f29869915398aaed33f622bb960f6bef3447";
    put(
        tgt.join("hashes/dense/exlr8-vocab.safetensors.sha256"),
        hb.as_bytes(),
    );
    let mk = |file: &str, sha256: &str, base_sha256: &str| TargetVocab {
        file: file.into(),
        sha256: sha256.into(),
        base_sha256: base_sha256.into(),
    };
    assert_eq!(resolve(&tgt, &drf, &mk(f, ho, hb)).unwrap(), over);
    assert_eq!(std::fs::read(&base).unwrap(), b"stock-vocab");
    let z = "0".repeat(64);
    for (tv, w) in [
        (mk(f, ho, &z), "base"),
        (mk(f, &z, hb), "override"),
        (mk("x", ho, hb), "not found"),
    ] {
        let msg = resolve(&tgt, &drf, &tv).unwrap_err().to_string();
        assert!(msg.contains(w), "{msg}");
    }
}
