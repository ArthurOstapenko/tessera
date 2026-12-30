use crate::lanes::{Lending, Source as LaneSource};
use crate::paged_test::dl;
use crate::tiny_test::lock_ctx;
use tessera_gpukit::device::Device;
use tessera_steps::paging::TABLE;

#[test]
fn lending_edges() {
    let (_g, c) = lock_ctx();
    let (d, s) = (c.alloc(256).unwrap(), c.alloc(4096).unwrap());
    let (h, sl) = ([5; 256], [None; 4]);
    let src = |_| LaneSource {
        desc: d,
        table: TABLE,
        host: &h,
        mapped: 0x2000_0000,
        stride: 64,
        slots: &sl,
        pool: 0,
        weight: 0,
        loans: &[],
        loan_base: 0,
    };
    let mut l = Lending::default();
    assert!(l.fit(c, Some((s, 4096, 0)), src).unwrap().is_empty());
    l.fill(c, vec![(0, 1), (0, 0)], src).unwrap();
    assert!(l.loans()[0].expert == 1 && l.loans()[0].at == 4032);
    l.fill(c, vec![(0, 2)], src).unwrap();
    assert!(
        !c.state()
            .events
            .iter()
            .any(|e| e == "finish_ok" || e == "work_ok")
    );
    for x in l.land() {
        Lending::point(c, &x, src(0), s + x.at as u64).unwrap();
    }
    assert!(dl(c, d, 0) == s + 3968 - d && dl(c, d, 2) == s + 3904 - d);
    assert!(l.end(c, &[(0, 0)], src).unwrap() == [(0, 0)] && dl(c, d, 0) == 0x2000_0000 - d);
    let e2 = l.fit(c, Some((s, 4096, 3969)), src).unwrap();
    assert!(e2 == [(0, 2)] && dl(c, d, 2) == 0x2000_0080 - d);
    l.fit(c, Some((s, 4096, 0)), src).unwrap();
    l.fill(c, vec![(0, 0)], src).unwrap();
    let ev = l.fit(c, Some((s, 3072, 0)), src).unwrap();
    assert!(ev == [(0, 1), (0, 0)] && dl(c, d, 1) == 0x2000_0040 - d && l.loans().is_empty());
}
