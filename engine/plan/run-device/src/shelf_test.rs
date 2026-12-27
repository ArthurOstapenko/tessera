use crate::paged_test::{dl, step, wplan};
use crate::tiny_test::TinyDevice;
use std::io;
use std::sync::Arc;
use tessera_gpukit::device::Device;
use tessera_lower::{Filed, Slot, form::named};
use tessera_mem::Reads;
use tessera_run::{Error, shelf::Shelf};

/// Eight experts of 128 bytes, each filled with its number.
struct Disk;

impl Filed for Disk {
    fn bytes(&self) -> usize {
        1040
    }
    fn read(&self, _: &mut [u8], _: Reads) -> io::Result<()> {
        unreachable!("a shelf reads ranges")
    }
    fn read_at(&self, at: usize, into: &mut [u8], _: Reads) -> io::Result<()> {
        into.fill(at.saturating_sub(16).div_ceil(128) as u8);
        Ok(())
    }
}

#[test]
fn slots_follow_picks() {
    let d = TinyDevice::open().unwrap();
    let mut ids = Slot::floats(1, 4);
    (ids.offset, ids.form) = (32, named("u32").unwrap());
    let mut plan = wplan(1);
    let mut route = step(vec![], Slot::floats(1, 2));
    route.also.push(ids);
    let grouped = Slot::floats(1, 1);
    let group = step(vec![ids], grouped);
    let expert = step(vec![plan.weights[0].slot, grouped], Slot::floats(1, 2));
    plan.steps = vec![route, group, expert];
    // The table takes 256 bytes. Four slots fit.
    let need = plan.buffers.iter().sum::<usize>() as u64;
    let limit = need - 1040 + 256 + 4 * 128;
    let mut shelf = Shelf::open(&d, &plan, limit, Reads::Cached)
        .unwrap()
        .unwrap();
    let paged = shelf.rewrite(&plan).unwrap();
    let gates = shelf.gates(paged.id, &(0..3));
    assert_eq!(gates.iter().map(|g| g.step).collect::<Vec<_>>(), [0]);

    let desc = d.alloc(256).unwrap();
    let file: Arc<dyn Filed> = Arc::new(Disk);
    assert!(shelf.adopt(&d, 0, desc, &file).unwrap());
    let held = |m: usize| {
        let mut b = [0; 128];
        d.download(desc.wrapping_add(dl(&d, desc, m)), &mut b)
            .unwrap();
        b == [m as u8; 128]
    };
    // Experts 2 and 3 are the oldest.
    shelf.fill(&d, &gates[0], vec![1, 0]).unwrap();
    shelf.fill(&d, &gates[0], vec![7, 5, 7]).unwrap();
    assert!([0, 1, 5, 7].into_iter().all(held));
    let many = shelf.fill(&d, &gates[0], (0..5).collect());
    assert!(matches!(many, Err(Error::Streaming { .. })));
    shelf.fill(&d, &gates[0], (1..5).collect()).unwrap();
    assert!((1..5).all(held));
    // Id 8, past the last expert, is the router's mark.
    shelf.fill(&d, &gates[0], vec![6, 8]).unwrap();
    assert!(held(6));
}
