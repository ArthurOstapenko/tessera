use super::BatchCore;
use tessera_engine::testing::{host_settings, open_engine};
use tessera_graph::{Mask, Op};
use tessera_lower::{Knobs, Recipe};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn prefill_respects_target_ring() {
    for ring in [false, true] {
        let mut g = stepper::<Norm, Swiglu>(&Config::toy(2, 512));
        for node in &mut g.nodes {
            if ring && let Op::Attend(a) = &mut node.op {
                a.mask = Mask::Back(31);
            }
        }
        let mut recipe = Recipe::default();
        recipe.shape.set("kv:ring_chunk", 64).unwrap();
        let (w, settings) = (weights(&g, &mut Noise(3)), host_settings());
        let mut engine = open_engine(&g, &w, 512, &recipe, &settings);
        let mut core = BatchCore::new(&mut engine, 2, 512, false);
        assert_eq!(core.target.exact_tail_slack() != usize::MAX, ring);
        for chunk in [32, 64, 256] {
            core.prefill_chunk = chunk;
            for rows in [None, Some(16), Some(128)] {
                core.prefill_rows = rows;
                let want = if ring { chunk.min(64) } else { chunk };
                assert_eq!(core.prefill_cap(false), want);
                assert_eq!(core.prefill_cap(true), rows.map_or(want, |r| r.min(want)));
            }
        }
        for cap in [256, 64] {
            let mut knobs = Knobs::default();
            knobs.set("kv:ring_chunk", cap).unwrap();
            knobs.set("batch:rows", 256).unwrap();
            core.apply_knobs(&knobs, None);
            let cap = (cap as usize).min(core.target.exact_tail_slack());
            assert_eq!(core.prefill_cap(false), if ring { cap } else { 256 });
        }
    }
}
