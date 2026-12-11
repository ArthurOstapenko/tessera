use crate::ideogram::vae::{Half, Held, Lru};
use std::cell::Cell;

struct Sized(u64);

impl Held for Sized {
    fn held_bytes(&self) -> u64 {
        self.0
    }
}

#[test]
fn lru_keeps_budget() {
    let (mut lru, opened, fails) = (Lru::default(), Cell::new(0), Cell::new(0));
    let mut get = |half, cells: usize, budget| {
        let open = || {
            opened.set(opened.get() + 1);
            if fails.get() > 0 {
                fails.set(fails.get() - 1);
                return Err("no room".into());
            }
            Ok(Sized(4 * cells as u64))
        };
        lru.get((half, 1, cells), budget, open).unwrap();
        (opened.get(), lru.bytes())
    };
    let (dec, enc) = (Half::Decoder, Half::Encoder);
    // One budget for both halves, room made before each open.
    let seen = [
        get(dec, 1, 10),
        get(dec, 1, 10),
        get(enc, 1, 10),
        get(dec, 1, 10),
        get(dec, 2, 10),
    ];
    assert_eq!(seen, [(1, 4), (1, 4), (2, 4), (3, 8), (4, 8)]);
    // A failed open clears the cache and tries once more.
    fails.set(1);
    assert_eq!(get(dec, 3, 100), (6, 12));
}
