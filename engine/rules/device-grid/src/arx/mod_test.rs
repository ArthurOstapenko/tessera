use super::{KERNEL, SELF_COPY};

#[test]
fn arx_kernel_flattens() {
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    let text = tessera_device::flatten(
        "arx.cu",
        KERNEL,
        &|name| (name == "self_copy.cuh").then(|| SELF_COPY.to_string()),
        &options,
    )
    .unwrap()
    .text;
    assert!(
        text.contains("copy_self_one")
            && text.contains("copy_self_rows")
            && text.contains("ranges_disjoint")
    );
    let disjoint =
        |a: u64, al: u64, b: u64, bl: u64| (a <= b && al <= b - a) || (b <= a && bl <= a - b);
    // Adjacent ranges and disjoint buffers.
    assert!(disjoint(0x1000, 0x400, 0x1400, 0x400));
    assert!(disjoint(0x1400, 0x400, 0x1000, 0x400));
    // Peer-only overlap: src aliases rank 1 slice inside dst.
    assert!(!disjoint(0x1000, 0x800, 0x1400, 0x400));
    // Partial boundary overlap and near-u64::MAX safety.
    assert!(!disjoint(0x1000, 0x401, 0x1400, 0x400));
    assert!(disjoint(u64::MAX - 0x400, 0x400, 0x1000, 0x400));
    assert!(!disjoint(u64::MAX - 0x400, 0x400, u64::MAX - 0x200, 0x200));
}
