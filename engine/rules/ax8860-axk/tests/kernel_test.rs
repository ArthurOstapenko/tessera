//! Unit tests for AX8860P kept-output kernel bindings.

use tessera_ax8860_axk::{AxKernel, KeptKernel, KeptOut, fp32_flag, pick_cores};
use tessera_lower::form::{BF16_FORM, F32_FORM, U32_FORM};
use tessera_lower::{Arg, Extent, Keeping, Kernel, KernelRef, Load, Slot, Step};

fn buf(id: u32) -> Arg {
    Arg::Buffer(Slot::floats(id, 4), Extent::Fixed(0))
}

#[test]
fn kept_kernel_bindings() {
    assert_eq!(fp32_flag(F32_FORM), Some(1));
    assert_eq!(fp32_flag(BF16_FORM), Some(0));
    assert_eq!(fp32_flag(U32_FORM), None);
    assert_eq!(
        (
            pick_cores(4, 4, 4),
            pick_cores(3, 4, 4),
            pick_cores(8, 4, 1)
        ),
        (4, 1, 1)
    );

    let base = AxKernel {
        name: "test_k",
        text: "peek",
        sizes: vec![4],
        work: 4,
        reads: vec![F32_FORM, F32_FORM, F32_FORM],
        writes: vec![F32_FORM, F32_FORM],
        load: Load::default(),
    };
    let reads = vec![Slot::floats(1, 4), Slot::floats(2, 4), Slot::floats(3, 4)];
    let step = |k: KernelRef| {
        let mut s = Step::new(k, "test_k", reads.clone(), Slot::floats(10, 4));
        s.also.push(Slot::floats(11, 4));
        s
    };

    let none = KeptKernel {
        base: base.clone(),
        kept_out: KeptOut::None,
        skip_tail: 1,
        commit_text: Some("c"),
    };
    assert!(none.accepts(0, F32_FORM) && none.emits(F32_FORM) && none.emits_at(1, F32_FORM));
    assert!(none.load(4).is_some() && none.commit().is_none());
    let args = step(KernelRef::new(none)).launches()[0].args.clone();
    assert_eq!(args, vec![buf(1), buf(2), buf(10), buf(11)]);

    let single = KeptKernel {
        base: base.clone(),
        kept_out: KeptOut::Single(Keeping::Peeks),
        skip_tail: 0,
        commit_text: Some("commit"),
    };
    let twin = single.commit().unwrap();
    let p_args = step(KernelRef::new(single)).launches()[0].args.clone();
    let c_args = step(twin).launches()[0].args.clone();
    assert_eq!(p_args, vec![buf(1), buf(2), buf(3), buf(10), buf(11)]);
    assert_eq!(c_args, vec![buf(1), buf(2), buf(3), buf(10), buf(3)]);

    let mut pair_base = base;
    pair_base.writes.push(F32_FORM);
    let pair = KeptKernel {
        base: pair_base,
        kept_out: KeptOut::Pair(Keeping::Peeks),
        skip_tail: 0,
        commit_text: Some("commit"),
    };
    let pair_twin = pair.commit().unwrap();
    let pp_args = step(KernelRef::new(pair)).launches()[0].args.clone();
    let pc_args = step(pair_twin).launches()[0].args.clone();
    assert_eq!(
        pp_args,
        vec![buf(1), buf(2), buf(3), buf(10), buf(11), buf(2)]
    );
    assert_eq!(
        pc_args,
        vec![buf(1), buf(2), buf(3), buf(10), buf(3), buf(2)]
    );
}
