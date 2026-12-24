//! Fused ROCm DFlash bridge and refine lowering rule.

use crate::kit::{
    ENTRIES, check_bounds, eff_smem, eff_threads, rocm_launches, rocm_load, tc_entry, wmma_eligible,
};
use tessera_composites::dflash_bridge::{BridgeCore, match_bridge};
use tessera_device::{ROCM_LACKS, cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{Draft, GUESS, Kernel, Lanes, Needs, Source, T, Tree, load_key, plan_target};

tessera_device::device_module!(
    rocm_bridge_text = Rocm(
        "rocm_dflash_bridge.kernel",
        include_str!("dflash_bridge.cu");
        lanes = Lanes::OneOf(&[32, 64])
    )
);

tessera_lower::knob_table! {
    kernel "rocm_dflash_bridge" as BridgeTune;
    warps = 4, knob 1..=8;
    rn_warps, knob 1..=32, unset;
    waves_per_eu, knob 1..=16, unset;
    dot_tc = 1, knob 0..=1;
    min_m = 8, knob 4..=32;
    min_n = 8, knob 4..=64;
    min_out = 1536, knob 128..=8192;
    i4_min_m = 8, knob 4..=32;
    i4_min_ctas = 8, knob 4..=256;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = ENTRIES[self.core.kind as usize],
    sizes = [self.core.dims[0], self.core.dims[1], self.core.dims[2], self.core.dims[3]],
    work = self.core.work_elems(),
    guess = GUESS * if self.core.tc { 0.05 } else { 0.1 },
    order = Order::PerConfig,
    accepts = self.core.accepts(input, form, true),
    emits = self.core.emits(form),
    needs = rdb_needs(self),
    source = rdb_source(self),
    launches = rocm_launches(&self.core, step, self.lanes, self.warps, self.rn_warps),
    load = rocm_load(&self.core, self.lanes, self.warps, self.rn_warps),
    load_key = load_key((
        self.core.load_key(false, self.warps, self.rn_warps),
        self.lanes,
        self.waves_per_eu,
    )),
)]
struct RocmBridge {
    core: BridgeCore,
    lanes: usize,
    warps: usize,
    rn_warps: Option<usize>,
    waves_per_eu: Option<usize>,
}

fn rdb_needs(k: &RocmBridge) -> Needs {
    let sm = eff_smem(&k.core, k.lanes, k.warps, k.rn_warps);
    let th = eff_threads(&k.core, k.lanes, k.warps, k.rn_warps);
    Needs {
        lanes: Lanes::Exactly(k.lanes),
        group_bytes: sm,
        group_threads: th,
        compiler: true,
        lacks: ROCM_LACKS,
        tile: k.core.tc,
        ..Needs::default()
    }
}

fn rdb_source(k: &RocmBridge) -> Source {
    let entry = if k.core.tc {
        tc_entry(k.core.kind)
    } else {
        ENTRIES[k.core.kind as usize]
    };
    let cap = 1024 / k.lanes;
    let w = k.warps.min(cap);
    let rn_w = k.rn_warps.filter(|&v| v > 0).unwrap_or(w).min(cap);
    let defs = [
        Some(("RDB_WAVES", w)),
        Some(("RDB_RN_WAVES", rn_w)),
        k.waves_per_eu.map(|v| ("RDB_WAVES_PER_EU", v)),
    ];
    Source::rocm(
        cuda_prefixed(rocm_bridge_text(k.lanes), defs.into_iter().flatten()),
        entry,
    )
}

fn check_bridge(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let lanes = tree.lanes;
    if lanes != 32 && lanes != 64 {
        return None;
    }
    let matched = match_bridge(tree, at, true)?;
    let target = plan_target(tree, matched.rows_hint);
    let tune = BridgeTune::at(&tree.knobs, target);
    let (warps, rn_warps, waves_per_eu) = (tune.warps(), tune.rn_warps(), tune.waves_per_eu());
    let core = BridgeCore::from_matched(&matched, false);
    if !check_bounds(&core, &matched, lanes, warps, rn_warps) {
        return None;
    }
    let k = RocmBridge {
        core,
        lanes,
        warps,
        rn_warps,
        waves_per_eu,
    };
    let tc_cfg = [
        tune.dot_tc(),
        tune.min_m(),
        tune.min_n(),
        tune.min_out(),
        tune.i4_min_m(),
        tune.i4_min_ctas(),
    ];
    if wmma_eligible(&core, &tree.chip, lanes, tc_cfg) {
        let tc_core = BridgeCore { tc: true, ..core };
        if check_bounds(&tc_core, &matched, lanes, warps, rn_warps) {
            let k_tc = RocmBridge { core: tc_core, ..k };
            return Some(Ok(vec![
                Draft::new(k_tc, matched.reads.clone(), matched.out_len).choice(0),
                Draft::new(k, matched.reads, matched.out_len).choice(1),
            ]));
        }
    }
    Some(Ok(vec![Draft::new(k, matched.reads, matched.out_len)]))
}

rocm_rule!("rocm_dflash_bridge", check = check_bridge);
