use super::runtime::*;
use super::*;
use std::{collections::HashMap, ptr::null_mut, sync::Arc};

fn stub(name: &str) -> Kernel {
    let io = vec![IoSpec {
        name: name.into(),
        bytes: 64,
        shape: vec![64],
    }];
    let m = ModelInner {
        api: None,
        handle: null_mut(),
        inputs: io.clone(),
        outputs: io,
    };
    Kernel(Arc::new(m))
}

#[test]
fn abi_and_spans() {
    const { assert!(size_of::<AxEngineNpuAttr>() == 36 && size_of::<AxEngineIo>() == 128) };
    const { assert!(size_of::<AxEngineIoBuffer>() == 128 && LIMITS.lanes == 16) };
    const { assert!(LIMITS.group_bytes == 0 && LIMITS.group_threads == 1 && LIMITS.compiler) };
    const { assert!(!LIMITS.msl_bfloat && !LIMITS.tensor_ops && !LIMITS.pdl) };
    let mut a = KernelArgs::new();
    a.device_ptr(1).device_ptr(2).device_ptr(3).u32(64);
    assert_eq!(split_launch_ptrs(&a, 2, 1).unwrap(), (vec![1, 2], vec![3]));
    assert!(split_launch_ptrs(&a, 2, 2).is_err());
    let mut t = HashMap::from([(0x1000, CmmBlock(0x8000, 256, true))]);
    let mid = resolve_cmm(&t, 0x1040, 128).unwrap();
    assert_eq!(mid, CmmBlock(0x8040, 192, true));
    assert_eq!(resolve_cmm(&t, 0x1080, 0).unwrap().0, 0x8080);
    let bad = [(0x1000, 257), (0x1080, 129), (0x1100, 0), (0, 0)];
    for (p, s) in bad {
        assert!(resolve_cmm(&t, p, s).is_err());
    }
    assert!(resolve_cmm(&t, 0x1010, usize::MAX).is_err());
    t.remove(&0x1000);
    assert!(resolve_cmm(&t, 0x1000, 0).is_err());
}

#[test]
fn replays_captured_graph() {
    let (k0, k1) = (stub("s0"), stub("s1"));
    let g = capture_graph::<Error>(|| {
        assert!(CAPTURING.with(|c| c.borrow().is_some()));
        assert!(capture_graph::<Error>(|| Ok(())).is_err());
        assert!(push_captured(&k0, &[1], &[2]) && push_captured(&k1, &[2, 3], &[4]));
        Ok(())
    })
    .unwrap();
    let got: Vec<_> =
        g.0.iter()
            .map(|s| (&*s.0.inputs()[0].name, s.1.len(), s.2[0]))
            .collect();
    assert_eq!(got, vec![("s0", 1, 2), ("s1", 2, 4)]);
    assert!(capture_graph::<Error>(|| Err(err("x"))).is_err());
    assert!(CAPTURING.with(|c| c.borrow().is_none()));
}
