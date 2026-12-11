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
    let (mut lru, opened, fails) = (Lru::default(), Cell::new(0), Cell::new(Vec::new()));
    let mut get = |half, cells: usize, budget| {
        let open = || {
            opened.set(opened.get() + 1);
            let mut left: Vec<&str> = fails.take();
            let failed = left.pop();
            fails.set(left);
            match failed {
                Some(why) => Err(why.into()),
                None => Ok(Sized(100 + 4 * cells as u64)),
            }
        };
        let got = lru.get((half, 1, cells), budget, open).map(|_| ());
        (got.is_ok(), opened.get(), lru.bytes())
    };
    let (dec, enc) = (Half::Decoder, Half::Encoder);
    // Unseen halves empty the cache. Two sizes fit a line.
    let seen = [
        get(dec, 1, 300),
        get(dec, 1, 300),
        get(enc, 1, 300),
        get(dec, 3, 300),
        get(dec, 1, 300),
        get(dec, 10, 300),
    ];
    let want = [
        (true, 1, 104),
        (true, 1, 104),
        (true, 2, 104),
        (true, 3, 112),
        (true, 4, 216),
        (true, 5, 244),
    ];
    assert_eq!(seen, want);
    // Allocation failures empty the cache and retry. Others fail.
    fails.set(vec!["cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"]);
    assert_eq!(get(dec, 5, 1000), (true, 7, 120));
    fails.set(vec!["bad knob"]);
    assert_eq!(get(dec, 6, 1000), (false, 8, 120));
    lru.remove((dec, 1, 5));
    assert_eq!(lru.bytes(), 0);
}

#[test]
fn user_knobs_win() {
    let mut user = tessera_engine::Knobs::default();
    user.set("cuda_group_norm:enable", 0).unwrap();
    let knobs = crate::ideogram::fused_knobs(&user).unwrap();
    assert_eq!(knobs.get("cuda_swiglu_mxfp8", "enable"), Some(1));
    assert_eq!(knobs.get("cuda_group_norm", "enable"), Some(0));
    let ws = "cuda_mm_mxfp8_ws";
    user.set("cuda_mm_mxfp8_ws:group_square", 4).unwrap();
    let (early, _) = crate::ideogram::step_knobs(&user, false).unwrap();
    for (rows, chip, dual) in [
        (4160, "sm_121", Some(8)),
        (16448, "sm_121", None),
        (4160, "sm_120", None),
    ] {
        let target = tessera_engine::Target { rows, chip };
        assert_eq!(early.at(ws, "group_dual", &target), dual);
        assert_eq!(early.at(ws, "group_square", &target), Some(4));
    }
    // Redundant or opposing user knobs win on every step.
    user.set("flash_sage_d256:enable", 1).unwrap();
    for v in [0, 1] {
        user.set("cuda_mm_mxfp8_ws:attn_out", v).unwrap();
        let (early, late) = crate::ideogram::step_knobs(&user, v == 1).unwrap();
        for k in [&early, &early.then(&late)] {
            assert_eq!(k.get("cuda_mm_mxfp8_ws", "attn_out"), Some(v as usize));
        }
        assert_eq!(early.then(&late).get("flash_sage_d256", "fp8_pv"), Some(0));
    }
}
