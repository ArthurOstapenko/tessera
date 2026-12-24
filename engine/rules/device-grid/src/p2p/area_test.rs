#[test]
fn rank_consensus() {
    use super::{Error, area::agree, shm::open};
    use std::rc::Rc;
    use std::time::Duration;
    use tessera_engine_comm::{Blocking, Memory, exchange_regions};

    let links = Memory::ranks(2, &exchange_regions(2, 128));
    std::thread::scope(|scope| {
        for (rank, link) in links.into_iter().enumerate() {
            scope.spawn(move || {
                let mut boot = Blocking::new(link, 128, Duration::from_secs(5));
                let mut held = None;
                let failed = open(&mut boot, 8192, 4096, |map| {
                    if rank == 1 {
                        return Err(Error::Plan("mock register".into()));
                    }
                    let guard = Rc::new(map);
                    held = Some(Rc::downgrade(&guard));
                    Ok(guard)
                });
                if rank == 0 {
                    assert!(matches!(failed, Err(Error::Comm(_))));
                    assert!(held.unwrap().upgrade().is_none());
                } else {
                    assert!(matches!(failed, Err(Error::Plan(_))));
                }

                let area = open(&mut boot, 8192, 4096, |map| Ok(Rc::new(map))).unwrap();
                let held = Rc::downgrade(&area);
                let local = if rank == 0 {
                    drop(area);
                    Err(Error::Plan("mock compile".into()))
                } else {
                    Ok(area)
                };
                assert!(agree(&mut boot, local, "peer setup").is_err());
                assert!(held.upgrade().is_none());
            });
        }
    });
}
