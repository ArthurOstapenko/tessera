use super::runtime::*;
use super::*;
use std::{collections::HashMap, sync::Arc};

#[test]
fn ax8860_abi_graph_tokens() {
    const { assert!(size_of::<AxNpuIoMeta>() == 0x30 && size_of::<AxNpuIoInfo>() == 0x60) };
    const { assert!(size_of::<AxNpuStreamAttr>() == 2 && size_of::<AxNpuStreamId>() == 4) };
    const { assert!(size_of::<AxNpuIoBuf>() == 0x18 && size_of::<AxNpuTask>() == 0x20) };
    const { assert!(size_of::<AxNpuTaskAttr>() == 0x10 && LIMITS.lanes == 16) };
    const { assert!(LIMITS.group_bytes == 0 && LIMITS.group_threads == 1 && LIMITS.compiler) };
    const { assert!(!LIMITS.msl_bfloat && !LIMITS.tensor_ops && !LIMITS.pdl) };
    let mut a = KernelArgs::new();
    a.device_ptr(1).device_ptr(2).device_ptr(3).u32(64);
    assert_eq!(split_launch_ptrs(&a, 2, 1).unwrap(), (vec![1, 2], vec![3]));
    assert!(split_launch_ptrs(&a, 2, 2).is_err());
    let mut t = HashMap::from([(0x1000, CmmBlock(0x8000, 256, true))]);
    assert_eq!(
        resolve_cmm(&t, 0x1040, 128).unwrap(),
        CmmBlock(0x8040, 192, true)
    );
    assert_eq!(resolve_cmm(&t, 0x1080, 0).unwrap().0, 0x8080);
    for (p, s) in [(0x1000, 257), (0x1080, 129), (0x1100, 0), (0, 0)] {
        assert!(resolve_cmm(&t, p, s).is_err());
    }
    assert!(resolve_cmm(&t, 0x1010, usize::MAX).is_err());
    t.remove(&0x1000);
    assert!(resolve_cmm(&t, 0x1000, 0).is_err());
    let io = vec![IoSpec {
        name: "s0".into(),
        bytes: 64,
        shape: vec![64],
    }];
    let k0 = Kernel(Arc::new(ModelInner(None, 0, io.clone(), io, vec![])));
    let g = capture_graph::<Error>(|| {
        assert!(CAPTURING.with(|c| c.borrow().is_some()));
        assert!(capture_graph::<Error>(|| Ok(())).is_err());
        assert!(push_captured(&k0, &[1], &[2]) && push_captured(&k0, &[2, 3], &[4]));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        (g.0.len(), &*g.0[0].0.inputs()[0].name, g.0[1].2[0]),
        (2, "s0", 4)
    );
    assert!(capture_graph::<Error>(|| Err(err("x"))).is_err());
    assert!(CAPTURING.with(|c| c.borrow().is_none()));
    let tok = Arc::new(CompletionToken::new());
    let raw = Arc::into_raw(Arc::clone(&tok)).cast_mut().cast();
    unsafe { on_task_finish(1, 2, 0, 0, raw) };
    assert!(tok.wait(u64::MAX, 10).is_ok());
    tok.complete(-1);
    assert!(tok.wait(0, 10).is_err());
}
