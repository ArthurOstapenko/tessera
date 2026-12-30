use crate::store::{page_keys, shifted_page_keys};

#[test]
fn shifted_keys_causal() {
    let seed = [11, 17];
    let a = [1, 2, 3, 4, 5];
    let (diff_first, diff_next) = ([9, 2, 3, 4, 5], [1, 2, 3, 4, 9]);
    let plain = |t: &[u32]| page_keys(seed, &t[..4], 4);
    let shifted = |t: &[u32]| shifted_page_keys(seed, t, 4);
    assert_ne!(plain(&a), plain(&diff_first));
    assert_ne!(shifted(&a), shifted(&diff_first));
    assert_eq!(plain(&a), plain(&diff_next));
    assert_ne!(shifted(&a), shifted(&diff_next));
    assert!(shifted_page_keys(seed, &a[..4], 4).is_empty());
}

/// Pages and buckets are private. Reopening skips foreign folders.
#[cfg(unix)]
#[test]
#[expect(clippy::disallowed_methods, reason = "scratch dir in OS temp dir")]
fn saved_pages_private() {
    use crate::store::{PageKey, PageStore};
    use std::fs;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    use std::path::Path;
    let root = std::env::temp_dir().join(format!("tessera-kv-store-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let mut store = PageStore::open(&root, 1 << 20).unwrap();
    store.save(PageKey([7, 9]), &[1; 64]).unwrap();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let first = |p: &Path| fs::read_dir(p).unwrap().next().unwrap().unwrap().path();
    let bucket = first(&root);
    let modes = (mode(&root), mode(&bucket), mode(&first(&bucket)));
    let lost = root.join("lost+found");
    fs::DirBuilder::new().mode(0o000).create(&lost).unwrap();
    let reopened = PageStore::open(&root, 1 << 20).map(|s| s.has(PageKey([7, 9])));
    fs::remove_dir(&lost).unwrap();
    assert_eq!(reopened.map_err(|e| e.kind()), Ok(true));
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(modes, (0o700, 0o700, 0o600));
}
