use super::fuse_ar::{bind_args, direct_slot};
use tessera_gpukit::launch::Bound;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, Extent, Slot};

fn ptr(b: Bound<'_>) -> u64 {
    let Bound::Pointer(p) = b else {
        panic!("expected Pointer")
    };
    p
}

#[test]
fn direct_binds() {
    // Three-slot direct schedule avoids consecutive and wrap-around reuse.
    for count in [2usize, 3, 4, 5, 17, 278] {
        let sched: Vec<usize> = (0..count).map(|i| direct_slot(i, count)).collect();
        assert!(sched.windows(2).all(|w| w[0] != w[1]), "count {count}");
        assert_ne!(sched[count - 1], sched[0]);
        assert!(sched.iter().all(|&s| s < 3), "count {count}");
    }
    let other = Slot::floats(2, 64);
    let target = Slot {
        form: BF16_FORM,
        offset: 64,
        ..Slot::floats(1, 128)
    };
    let zero = Extent::Fixed(0);
    let args = [
        Arg::Buffer(other, zero),
        Arg::Buffer(target, Extent::Fixed(16)),
        Arg::Mx4Kn(other),
        Arg::Mx4Cs(other),
    ];
    let face = Some((target, 0x8000_0000));
    let scale = |s: Slot| (s.buffer as u64 + 1) * 0x1000;
    let base = |s: Slot| s.buffer as u64;
    let kn = |kind, s: Slot| match kind {
        tessera_steps::mx4_kn::Mx4Kind::Kn => (s.buffer as u64 + 1) * 0x9000,
        tessera_steps::mx4_kn::Mx4Kind::Cs => 0,
    };
    let bound = bind_args(&args, face, scale, base, kn, |_| 0).unwrap();
    let ptrs: Vec<u64> = bound.bound().map(ptr).collect();
    assert_eq!(ptrs, vec![0x3000, 0x8000_0000 + 32, 0x1_b000, 0]);
    assert!(bind_args(&[Arg::Mx4Kn(other)], None, scale, base, |_, _| 0, |_| 0).is_err());
}
