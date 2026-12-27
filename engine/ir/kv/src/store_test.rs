use crate::store::{page_keys, shifted_page_keys};

#[test]
fn shifted_keys_causal() {
    let seed = [11, 17];
    let a = [1, 2, 3, 4, 5];
    let diff_first = [9, 2, 3, 4, 5];
    let diff_next = [1, 2, 3, 4, 9];
    assert_ne!(
        page_keys(seed, &a[..4], 4),
        page_keys(seed, &diff_first[..4], 4)
    );
    assert_ne!(
        shifted_page_keys(seed, &a, 4),
        shifted_page_keys(seed, &diff_first, 4)
    );
    assert_eq!(
        page_keys(seed, &a[..4], 4),
        page_keys(seed, &diff_next[..4], 4)
    );
    assert_ne!(
        shifted_page_keys(seed, &a, 4),
        shifted_page_keys(seed, &diff_next, 4)
    );
    assert!(shifted_page_keys(seed, &a[..4], 4).is_empty());
}

/// Saved pages and their folders are private to this user.
#[cfg(unix)]
#[test]
#[expect(
    clippy::disallowed_methods,
    reason = "a scratch store in the OS temp dir"
)]
fn saved_pages_private() {
    use crate::store::{PageKey, PageStore};
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("tessera-kv-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let mut store = PageStore::open(&root, 1 << 20).unwrap();
    store.save(PageKey([7, 9]), &[1; 64]).unwrap();
    let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let first = |p: &std::path::Path| {
        std::fs::read_dir(p)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path()
    };
    let bucket = first(&root);
    let modes = (mode(&root), mode(&bucket), mode(&first(&bucket)));
    std::fs::remove_dir_all(&root).unwrap();
    assert_eq!(modes, (0o700, 0o700, 0o600));
}
