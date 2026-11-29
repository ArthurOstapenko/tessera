use super::fuse_ar::slot_dead_after;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{KernelRef, Output, Plan, Slot, Step};
use tessera_mem::DType;

fn step(reads: Vec<Slot>, write: Slot, also: Vec<Slot>) -> Step {
    Step {
        kernel: KernelRef::new(AllReduce {
            len: write.len,
            wire: DType::F32,
        }),
        rule: "test",
        site: None,
        reads,
        write,
        also,
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

#[test]
fn slot_dead_partial_overwrite() {
    let ar_out = Slot::floats(0, 6144);
    let resid = Slot::floats(1, 6144);
    let small = Slot::floats(0, 2048);
    // In-place overwrite kills `ar_out` immediately.
    let plan = Plan {
        steps: vec![
            step(vec![ar_out, resid], ar_out, vec![resid]),
            step(vec![ar_out], Slot::floats(2, 6144), vec![]),
        ],
        outputs: vec![Output {
            slot: ar_out,
            shape: vec![6144],
        }],
        ..Plan::default()
    };
    assert!(slot_dead_after(&plan, 0, ar_out));

    // Partial scratch reuse before read keeps `ar_out` dead.
    let reused = Plan {
        steps: vec![
            step(vec![ar_out, resid], Slot::floats(2, 6144), vec![resid]),
            step(vec![Slot::floats(2, 6144)], small, vec![]),
            step(vec![small], Slot::floats(3, 2048), vec![]),
        ],
        ..Plan::default()
    };
    assert!(slot_dead_after(&reused, 0, ar_out));

    // Reading an un-overwritten tail byte keeps `ar_out` live.
    let tail = Slot {
        offset: 2048 * 4,
        len: 4096,
        ..ar_out
    };
    let still_live = Plan {
        steps: vec![
            step(vec![ar_out, resid], Slot::floats(2, 6144), vec![resid]),
            step(vec![Slot::floats(2, 6144)], small, vec![]),
            step(vec![tail], Slot::floats(3, 4096), vec![]),
        ],
        ..Plan::default()
    };
    assert!(!slot_dead_after(&still_live, 0, ar_out));
}
