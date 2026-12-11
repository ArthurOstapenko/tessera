use super::*;

#[test]
fn evicts_by_bytes() {
    let mut cache = RefCache::default();
    let key = |n| ImageKey(n, 256, "digest".into());
    let item = (vec![0.5; 2], 1, 2);
    cache.keep(key(1), &item, 16);
    cache.keep(key(2), &item, 16);
    assert_eq!(cache.get(&key(1)), Some(&item));
    cache.keep(key(3), &item, 16);
    assert!(cache.get(&key(2)).is_none());
    assert_eq!(cache.get(&key(3)), Some(&item));
    cache.keep(key(4), &item, 0);
    assert!(cache.get(&key(4)).is_none());
    assert!(cache.entries.is_empty());
}
