//! Regression tests for linear-time hazard and wave scheduling.
use tessera_steps::{hazard::*, *};
#[derive(Debug)]
struct K(u8); // 1=cross 2=stage
impl Kernel for K {
    fn name(&self) -> &'static str {
        "k"
    }
    fn source(&self) -> Source {
        Source::cuda("", "k")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn crossing(&self) -> Option<Crossing> {
        (self.0 & 1 != 0).then_some(Crossing {
            ring: Ring::Full,
            len: 64,
        })
    }
    fn staged(&self) -> Option<u32> {
        (self.0 & 2 != 0).then_some(1)
    }
}
#[test]
fn linear_hazard_and_waves() {
    let sl = |b, offset, l| Slot {
        offset,
        ..Slot::floats(b, l)
    };
    let st = |b, lane, r, w| Step {
        lane,
        ..Step::new(KernelRef::new(K(b)), "r", r, w)
    };
    let steps = [
        st(2, 1, vec![sl(0, 128, 16)], sl(0, 64, 16)),
        st(2, 2, vec![sl(0, 68, 16)], sl(0, 128, 16)),
        st(0, 0, vec![sl(0, 64, 4)], sl(2, 0, 32)),
        st(1, 3, vec![sl(2, 32, 8)], sl(2, 32, 8)),
        st(0, 1, vec![sl(2, 512, 4)], sl(2, 528, 4)),
    ];
    let r: Vec<_> = steps.iter().collect();
    let (l, wo) = ([1, 2, 0, 3, 1], [None, None, None, None, Some(3)]);
    let s0 = LaneSync::plan_with(&r, &l, &wo, false);
    let s1 = LaneSync::plan_with(&r, &l, &wo, true);
    let n0 = LaneSync::plan_with(&r, &l, &[None; 5], false);
    assert!(s0.waits.iter().map(Vec::len).eq([0, 0, 1, 1, 2]) && s1.waits[3].len() == 2);
    assert!(n0.waits[4].is_empty() && s0.joins.len() == 3 && s0.forks.len() == 2);
    assert_eq!(
        (
            earliest(&steps, &steps[3], 3, false),
            earliest(&steps, &steps[4], 4, false)
        ),
        (3, 1)
    );
    let mut wd: Vec<_> = (0..40)
        .map(|k| st(0, 0, vec![sl(1, k * 64, 4)], sl(2, k * 17 % 40 * 64, 8)))
        .collect();
    wd.extend([
        st(0, 0, vec![sl(2, 648, 4)], sl(2, 9900, 4)),
        st(0, 0, vec![sl(2, 648, 4)], sl(2, 9964, 4)),
        st(0, 0, vec![sl(1, 0, 4)], sl(2, 9800, 4)),
        st(0, 0, vec![sl(1, 0, 4)], sl(2, 9864, 4)),
    ]);
    let (wr, mut p): (Vec<_>, Plan) = (wd.iter().collect(), Plan::default());
    (p.buffers, p.kept) = (vec![1 << 16; 4], vec![(0, Slot::floats(1, 1024))]);
    let mut w = Waves::new(&p, true);
    assert!((0..40).all(|i| !w.before(&wr, i, false)) && w.before(&wr, 40, false));
    assert!(w.reset(40) && !w.before(&wr, 41, false));
    assert!(!w.before(&wr, 42, false) && w.before(&wr, 43, false));
}
