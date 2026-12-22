//! Kernel reference caching tests.

use crate::{Kernel, KernelRef, Launch, Source, Step};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct Counted(Arc<AtomicUsize>);

impl Kernel for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }
    fn source(&self) -> Source {
        self.0.fetch_add(1, Ordering::Relaxed);
        Source::cuda("extern \"C\" __global__ void k() {}\n", "k")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

/// Entry-only calls cache without computing identity hash.
#[test]
fn entry_caches_source() {
    let calls = Arc::new(AtomicUsize::new(0));
    let k = KernelRef::new(Counted(Arc::clone(&calls)));
    let first = k.entry();
    for _ in 0..100 {
        assert_eq!(k.entry(), first);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn lanes_fit_list() {
    let list = crate::Lanes::OneOf(&[32, 64]);
    assert_eq!([16, 32, 64].map(|n| list.fits(n)), [false, true, true]);
    assert_eq!(
        [0, 64].map(|n| crate::Lanes::from(n).fits(32)),
        [true, false]
    );
}

#[test]
fn shared_memory_sums() {
    let gb10 = tessera_platform::platform::Platform::preset("cuda", "sm_121");
    let gb10 = gb10.unwrap().lower();
    let mut needs = crate::kernel::Needs::NONE;
    (needs.group_bytes, needs.dynamic_shared) = (1152, gb10.limits.dynamic_group_bytes - 1152);
    assert!(needs.fits(&gb10) && needs.mismatch(&gb10).is_none());
    needs.dynamic_shared += 1;
    assert!(!needs.fits(&gb10) && needs.mismatch(&gb10).is_some());
}
