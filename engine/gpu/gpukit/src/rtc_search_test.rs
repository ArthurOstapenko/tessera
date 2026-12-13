#[cfg(not(windows))]
use crate::rtc_search::{Root, Search};
use crate::rtc_search::{expand, pair_windows, versions};
use tessera_testkit::Scratch;

#[test]
fn sorts_newest_first() {
    let root = Scratch::new("rtc-search-ver");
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

#[cfg(not(windows))]
#[test]
fn pairs_builtins() {
    let dir = Scratch::new("rtc-search-pair");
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
    assert!(pair.library.ends_with("libnvrtc.so.13"));
    assert!(pair.builtins.ends_with("libnvrtc-builtins.so.13.0"));
    assert!(search.pair(std::path::Path::new("/none")).is_none());
}

#[test]
fn pairs_windows_builtins() {
    let dir = Scratch::new("rtc-search-pair-windows");
    for name in [
        "nvrtc64_120_0.dll",
        "nvrtc-builtins64_124.dll",
        "nvrtc64_130_0.dll",
        "nvrtc-builtins64_130.dll",
    ] {
        std::fs::write(dir.join(name), "").unwrap();
    }
    let pair = pair_windows(&dir, "nvrtc64_", "nvrtc-builtins64_").unwrap();
    assert!(pair.library.ends_with("nvrtc64_130_0.dll"));
    assert!(pair.builtins.ends_with("nvrtc-builtins64_130.dll"));
}
