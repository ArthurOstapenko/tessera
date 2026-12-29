use super::runtime::*;

#[test]
fn abi_sizes_match() {
    assert_eq!(size_of::<AxEngineNpuAttr>(), 36);
    assert_eq!(size_of::<AxEngineIoBuffer>(), 128);
    assert_eq!(size_of::<AxEngineIo>(), 128);
}

#[test]
fn splits_launch_ptrs() {
    let mut args = crate::launch::KernelArgs::new();
    args.device_ptr(0x10)
        .device_ptr(0x20)
        .u32(7)
        .device_ptr(0x30);
    let (ins, outs) = super::split_launch_ptrs(&args, 2, 1).unwrap();
    assert_eq!((ins, outs), (vec![0x10, 0x20], vec![0x30]));
    assert!(super::split_launch_ptrs(&args, 1, 1).is_err());
}
