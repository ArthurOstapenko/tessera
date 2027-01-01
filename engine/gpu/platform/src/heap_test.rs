use crate::heap::{
    HEAP_ARENAS, HEAP_MMAP_BYTES, HEAP_TRIM_BYTES, M_ARENA_MAX, M_MMAP_THRESHOLD, M_TRIM_THRESHOLD,
    heap_arenas, heap_opts,
};

#[test]
fn heap_opts_parse() {
    assert_eq!(HEAP_MMAP_BYTES, 1 << 20);
    let all = vec![
        (M_ARENA_MAX, HEAP_ARENAS),
        (M_MMAP_THRESHOLD, HEAP_MMAP_BYTES),
        (M_TRIM_THRESHOLD, HEAP_TRIM_BYTES),
    ];
    assert_eq!(heap_opts(HEAP_ARENAS, |_| None), all);
    assert_eq!(
        heap_opts(HEAP_ARENAS, |k| match k {
            "MALLOC_ARENA_MAX" => Some(" 010".into()),
            "MALLOC_MMAP_THRESHOLD_" => Some("0x".into()),
            "GLIBC_TUNABLES" => Some("ignored:glibc.malloc.trim_threshold=+".into()),
            _ => None,
        }),
        Vec::new()
    );
    assert_eq!(
        heap_opts(HEAP_ARENAS, |k| match k {
            "MALLOC_ARENA_MAX" => Some("\n8".into()),
            "GLIBC_TUNABLES" => Some("glibc.malloc.arena_max=1:".into()),
            _ => None,
        }),
        all
    );
    assert_eq!(
        heap_opts(HEAP_ARENAS, |k| {
            (k == "GLIBC_TUNABLES")
                .then(|| "glibc.malloc.arena_max=8:glibc.malloc.arena_max=0".into())
        }),
        vec![
            (M_MMAP_THRESHOLD, HEAP_MMAP_BYTES),
            (M_TRIM_THRESHOLD, HEAP_TRIM_BYTES),
        ]
    );
}

#[test]
fn heap_arenas_per_core() {
    assert_eq!(
        [1, 4, 32, 64].map(|n| heap_arenas(n, false)),
        [4, 4, 32, 64]
    );
    assert_eq!([1, 6, 20, 72].map(|n| heap_arenas(n, true)), [4, 6, 8, 8]);
    let set = |k: &str| (k == "MALLOC_ARENA_MAX").then(|| "2".into());
    assert_eq!(heap_opts(64, |_| None)[0], (M_ARENA_MAX, 64));
    assert!(heap_opts(64, set).iter().all(|o| o.0 != M_ARENA_MAX));
}
