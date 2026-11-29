use crate::rtc_search::{Root, Search, expand, versions};
use std::path::Path;

fn scratch(tag: &str) -> std::path::PathBuf {
    tessera_testkit::scratch(&format!("rtc-search-{tag}-{}", std::process::id()))
}

#[test]
fn sorts_newest_first() {
    let root = scratch("ver");
    for name in [
        "cuda-12.9",
        "cuda-13.0",
        "cuda-9.2",
        "cuda",
        "cuda-x",
        "other-14.0",
    ] {
        std::fs::create_dir_all(root.join(name)).unwrap();
    }
    let found = versions(&root, "cuda-");
    std::fs::remove_dir_all(&root).unwrap();
    let names: Vec<_> = found
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(names, ["cuda-13.0", "cuda-12.9", "cuda-9.2"]);
}

#[test]
fn expands_arch_folders() {
    let dirs = expand(&["lib64", "targets/{arch}/lib"], &["a", "b"]);
    assert_eq!(dirs, ["lib64", "targets/a/lib", "targets/b/lib"]);
}

#[test]
fn pairs_builtins() {
    let dir = scratch("pair");
    std::fs::create_dir_all(&dir).unwrap();
    for name in [
        "libnvrtc.so.12",
        "libnvrtc.so.13",
        "libnvrtc-builtins.so.13.0",
        "libnvrtc-builtins.so.11.8",
    ] {
        std::fs::write(dir.join(name), "").unwrap();
    }
    let search = Search {
        noun: "CUDA toolkit",
        homes: &[],
        roots: &[Root::Fixed("/none")],
        subdirs: &["lib64"],
        library: "libnvrtc.so.",
        builtins: "libnvrtc-builtins.so.",
    };
    let pair = search.pair(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(pair.library.ends_with("libnvrtc.so.13"));
    assert!(pair.builtins.ends_with("libnvrtc-builtins.so.13.0"));
    assert!(search.pair(Path::new("/none")).is_none());
}
