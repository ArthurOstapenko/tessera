use crate::ideogram::vae::{Budget, Half, Held, Lru};
use std::cell::Cell;

pub(super) struct Sized(pub(super) u64);

impl Held for Sized {
    fn held_bytes(&self) -> u64 {
        self.0
    }
}

#[test]
fn lru_keeps_budget() {
    let mut lru = Lru::<Sized, Sized>::new(true);
    let (opened, packed, fails) = (Cell::new(0), Cell::new(0), Cell::new(Vec::new()));
    let mut get = |half, cells: usize, budget| {
        let open = |slot: &mut Option<Sized>| {
            opened.set(opened.get() + 1);
            slot.get_or_insert_with(|| {
                packed.set(packed.get() + 1);
                Sized(10)
            });
            let mut left: Vec<&str> = fails.take();
            let failed = left.pop();
            fails.set(left);
            match failed {
                Some(why) => Err(why.into()),
                None => Ok(Sized(100 + 4 * cells as u64)),
            }
        };
        let got = lru.get((half, 1, cells), Budget::Shared(budget), open);
        let got = got.map(|_| ());
        (
            got.is_ok(),
            opened.get(),
            packed.get(),
            lru.bytes(),
            lru.packed_bytes(),
        )
    };
    let (dec, enc) = (Half::Decoder, Half::Encoder);
    // Both halves stay warm across grid changes.
    let seen = [
        get(dec, 1, 300),
        get(enc, 1, 300),
        get(dec, 1, 300),
        get(dec, 3, 600),
        get(dec, 1, 300),
        get(dec, 10, 300),
    ];
    let want = [
        (true, 1, 1, 104, 10),
        (true, 2, 2, 208, 20),
        (true, 2, 2, 208, 20),
        (true, 3, 2, 320, 20),
        (true, 3, 2, 216, 20),
        (true, 4, 2, 244, 20),
    ];
    assert_eq!(seen, want);
    // Allocation failures empty the cache and retry. Others fail.
    fails.set(vec!["cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"]);
    assert_eq!(get(dec, 5, 1000), (true, 6, 2, 120, 10));
    fails.set(vec!["bad knob"]);
    assert_eq!(get(enc, 6, 1000), (false, 7, 3, 120, 10));
    lru.remove((dec, 1, 5));
    assert_eq!(lru.bytes(), 0);
    assert_eq!(lru.packed_bytes(), 0);
}

#[test]
fn weight_budget() {
    let mut lru = Lru::<Sized, Sized>::new(false);
    let key = (Half::Decoder, 4, 5);
    let open = |p: &mut Option<Sized>| {
        *p = Some(Sized(20));
        Ok(Sized(100))
    };
    let budget = lru.budget((Some(105), 5), (40, 20));
    lru.get(key, budget, open).unwrap();
    assert_eq!((lru.bytes(), lru.packed_bytes()), (100, 20));
    let shared = lru.budget((None, 5), (10, 15));
    assert_eq!(shared, Budget::Shared(115));
    lru.get(key, shared, open).unwrap();
    assert_eq!((lru.bytes(), lru.packed_bytes()), (100, 0));
    lru.get((Half::Encoder, 1, 1), budget, open).unwrap();
    lru.clear_half(Half::Encoder);
    assert_eq!((lru.bytes(), lru.packed_bytes()), (0, 0));
    let shared = Lru::<Sized, Sized>::new(true);
    assert_eq!(shared.budget((Some(105), 5), (40, 20)), Budget::Shared(20));
}

#[test]
fn grid_weights() {
    use tessera_engine::vae::{Config, PatchOrder, encode_program, program};
    let mut c = Config {
        grid: [64, 64],
        widths: vec![512, 512, 256, 128],
        layers: 2,
        depth: 3,
        bn_eps: 1e-4,
        order: PatchOrder::SpatialFirst,
        max_seqs: 1,
    };
    for build in [program, encode_program] {
        let weights = build(&c).weights;
        c.grid = [96, 48];
        assert_eq!(build(&c).weights, weights);
        c.grid = [64, 64];
    }
}

#[test]
fn user_knobs_win() {
    let mut user = tessera_engine::Knobs::default();
    user.set("cuda_group_norm:enable", 0).unwrap();
    let knobs = crate::ideogram::fused_knobs(&user).unwrap();
    assert_eq!(knobs.get("cuda_swiglu_mxfp8", "enable"), Some(1));
    assert_eq!(knobs.get("cuda_group_norm", "enable"), Some(0));
    assert_eq!(knobs.get("rope", "reduce"), Some(0));
    user.set("rope:reduce", 1).unwrap();
    let knobs = crate::ideogram::fused_knobs(&user).unwrap();
    assert_eq!(knobs.get("rope", "reduce"), Some(1));
    let ws = "cuda_mm_mxfp8_ws";
    user.set("cuda_mm_mxfp8_ws:group_square", 4).unwrap();
    user.set("cuda_lora:projection", 2).unwrap();
    let (early, _) = crate::ideogram::step_knobs(&user, false).unwrap();
    for (rows, chip, dual) in [
        (4160, "sm_121", Some(8)),
        (16448, "sm_121", None),
        (4160, "sm_120", None),
    ] {
        let target = tessera_engine::Target { rows, chip };
        assert_eq!(early.at("cuda_lora", "projection", &target), Some(2));
        let expand = early.at("cuda_lora", "expand", &target);
        assert_eq!(expand, (chip == "sm_121").then_some(1));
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
    // The policy note names what each chip's plans lower to.
    let (late, fp8_pv) = ("BF16, late INT8 QK / BF16 PV (5/12)", "INT8 QK / FP8 PV");
    for (backend, arch, want) in [
        ("cuda", "sm_121", [fp8_pv, late, late]),
        ("cuda", "sm_120", [fp8_pv, "BF16", late]),
        ("cuda", "sm_90", ["INT8 QK / BF16 PV", "BF16", late]),
        ("metal", "apple9", ["BF16"; 3]),
    ] {
        let platform = tessera_engine::Platform::preset(backend, arch).unwrap();
        let p = |fp8, given| super::attention_policy(&Default::default(), fp8, given, &platform);
        let got = [p(true, None), p(false, None), p(false, Some(5))];
        assert_eq!(got.map(Result::unwrap), want, "{arch}");
    }
}
