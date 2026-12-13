use crate::{evict_bounds, page_size};

#[test]
fn evict_bounds_spare_pages() {
    assert!(page_size() >= 4096 && page_size().is_power_of_two());
    // 64 KiB page-size eviction bounds leave shared boundary pages intact.
    assert_eq!(evict_bounds(0, 1000, 1_000_000, 65536), (0, 0));
    assert_eq!(evict_bounds(1000, 2000, 1_000_000, 65536), (65536, 65536));
    assert_eq!(
        evict_bounds(1000, 1_049_576, 2_000_000, 65536),
        (65536, 1_048_576)
    );
    assert_eq!(evict_bounds(0, 1000, 1000, 65536), (0, 1000));
    assert_eq!(
        evict_bounds(1000, 200_000, 200_000, 65536),
        (65536, 200_000)
    );
}
