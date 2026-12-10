use crate::ideogram::vae::{Held, Lru};

struct Sized(u64);

impl Held for Sized {
    fn held_bytes(&self) -> u64 {
        self.0
    }
}

#[test]
fn lru_keeps_budget() {
    let (mut lru, mut opened) = (Lru::default(), 0);
    let mut get = |side: usize, bytes: u64| {
        let open = || {
            opened += 1;
            Ok(Sized(bytes))
        };
        lru.get((side, side), 10, open).unwrap();
        (opened, lru.bytes())
    };
    // Evicts least recently used first, never the model in use.
    let seen = [
        get(1, 4),
        get(2, 4),
        get(1, 4),
        get(3, 4),
        get(1, 4),
        get(2, 4),
        get(5, 20),
    ];
    assert_eq!(
        seen,
        [(1, 4), (2, 8), (2, 8), (3, 8), (3, 8), (4, 8), (5, 20)]
    );
}
