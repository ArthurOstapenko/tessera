use super::runtime::*;

#[test]
fn abi_sizes_match() {
    assert_eq!(size_of::<AxEngineNpuAttr>(), 36);
    assert_eq!(size_of::<AxEngineIoBuffer>(), 128);
    assert_eq!(size_of::<AxEngineIo>(), 128);
}
