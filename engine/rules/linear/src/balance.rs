//! Deterministic 1D chain balancer for overlapping EP windows.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Select};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree};

tessera_lower::knob_table! {
    kernel "balance_ids" as Tune;
    // Row ceiling for unique-expert decode weighting.
    decode_rows = 72, knob 0..=4096;
}

/// Balances active expert picks across overlapping EP windows.
#[kernel]
fn balance_ids(
    ids: Buf<U32>,
    mut out: BufMut<U32>,
    total: u32,
    count_rows: u32,
    count: u32,
    rank: u32,
    #[build] experts: u32,
    #[build] ranks: u32,
    #[build] threads: u32,
) {
    let l = lid();
    let mut weight = atomic_shared(experts);
    let mut keep = shared::<u32>(experts);
    let mut fixed = shared::<u32>(ranks);
    let mut ov = shared::<u32>(ranks);
    let mut quota = shared::<u32>(ranks);

    for e in (l..experts).by(threads) {
        weight[e] = 0u32;
        keep[e] = 0u32;
    }
    barrier();

    for i in (l..total).by(threads) {
        let e = ids[i as u64];
        if e < experts {
            weight.add(e, 1u32);
        }
    }
    barrier();

    if count_rows == 0u32 {
        for e in (l..experts).by(threads) {
            if weight[e] > 0u32 {
                weight[e] = 1u32;
            }
        }
        barrier();
    }

    if l == 0u32 {
        let span = experts - count;
        let denom = ranks - 1u32;
        let mut lo = 0u32;
        let mut hi = 0u32;
        for r in 0..ranks {
            let f_lo = if r == 0u32 {
                0u32
            } else {
                (r - 1u32) * span / denom + count
            };
            let f_hi = if r + 1u32 == ranks {
                experts
            } else {
                (r + 1u32) * span / denom
            };
            let mut fsum = 0u32;
            for e in f_lo..f_hi {
                fsum += weight[e];
            }
            fixed[r] = fsum;
            if fsum > lo {
                lo = fsum;
            }
            hi += fsum;
            if r + 1u32 < ranks {
                let o_lo = (r + 1u32) * span / denom;
                let o_hi = r * span / denom + count;
                let mut osum = 0u32;
                for e in o_lo..o_hi {
                    osum += weight[e];
                }
                ov[r] = osum;
                hi += osum;
            }
        }

        for _it in 0..32u32 {
            if lo < hi {
                let mid = lo + (hi - lo) / 2u32;
                let mut carry = 0u32;
                let mut ok = 1u32;
                for r in 0..ranks {
                    let base = fixed[r] + carry;
                    if base > mid {
                        ok = 0u32;
                    } else if r + 1u32 < ranks {
                        let room = mid - base;
                        let o = ov[r];
                        let take = if o < room { o } else { room };
                        carry = o - take;
                    }
                }
                if ok != 0u32 {
                    hi = mid;
                } else {
                    lo = mid + 1u32;
                }
            }
        }

        let cap = lo;
        let mut carry = 0u32;
        for r in 0..denom {
            let base = fixed[r] + carry;
            let room = if cap > base { cap - base } else { 0u32 };
            let o = ov[r];
            let take = if o < room { o } else { room };
            quota[r] = take;
            carry = o - take;
        }

        let my_lo = if rank == 0u32 {
            0u32
        } else {
            (rank - 1u32) * span / denom + count
        };
        let my_hi = if rank + 1u32 == ranks {
            experts
        } else {
            (rank + 1u32) * span / denom
        };
        for e in my_lo..my_hi {
            keep[e] = 1u32;
        }
        for r in 0..denom {
            let o_lo = (r + 1u32) * span / denom;
            let o_hi = r * span / denom + count;
            let q = quota[r];
            let mut used = 0u32;
            for e in o_lo..o_hi {
                let w = weight[e];
                if w > 0u32 {
                    if used + w / 2u32 < q {
                        used += w;
                        if r == rank {
                            keep[e] = 1u32;
                        }
                    } else if r + 1u32 == rank {
                        keep[e] = 1u32;
                    }
                }
            }
        }
    }
    barrier();

    for i in (l..total).by(threads) {
        let e = ids[i as u64];
        out[i as u64] = if e < experts && keep[e] != 0u32 {
            e
        } else {
            0xFFFF_FFFFu32
        };
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "balance_ids",
    source = bal_source,
    launches = bal_launches,
    accepts = bal_accepts,
    emits = bal_emits,
    work = self.total + self.experts,
    needs = bal_needs(self),
    load = bal_load,
)]
struct BalanceIds {
    total: usize,
    count_rows: usize,
    count: usize,
    rank: usize,
    experts: usize,
    ranks: usize,
    threads: u32,
}

fn bal_accepts(_: &BalanceIds, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn bal_emits(_: &BalanceIds, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn bal_source(k: &BalanceIds) -> Source {
    let body = balance_ids_ir(k.experts as u32, k.ranks as u32, k.threads);
    Source::named(
        body,
        format!(
            "plan_balance_ids_e{}_r{}_t{}",
            k.experts, k.ranks, k.threads
        ),
    )
}

fn bal_launches(k: &BalanceIds, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: 1,
        down: 1,
        threads: k.threads as usize,
    };
    vec![Launch::plain(
        step,
        &[k.total, k.count_rows, k.count, k.rank],
        shape,
    )]
}

fn bal_needs(k: &BalanceIds) -> Needs {
    Needs {
        group_bytes: (2 * k.experts + 3 * k.ranks) * 4,
        group_threads: k.threads as usize,
        ..Needs::default()
    }
}

fn bal_load(k: &BalanceIds, _: usize) -> Option<Load> {
    let bytes = (k.total * 4) as f64;
    Some(Load {
        threads: k.threads as usize,
        group: k.threads as usize,
        trips: (k.total.div_ceil(k.threads as usize) + k.experts).max(1) as f64,
        reads: vec![bytes],
        written: bytes,
        flight: 4.0,
        group_bytes: ((2 * k.experts + 3 * k.ranks) * 4) as f64,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Select(Select::Balance { experts, extra })) = node.term else {
        return None;
    };
    let experts = experts as usize;
    let (ranks, rank, count) = tree.overlap_info(experts, extra)?;
    let ids = node.args[0];
    let total = tree.elements(ids);
    let k = *node.shape.last().unwrap_or(&1);
    let rows = total / k.max(1);
    let target = crate::plan_target(tree, rows);
    let decode_rows = Tune::at(&tree.knobs, target).decode_rows();
    let threads = 256u32;
    let kern = BalanceIds {
        total,
        count_rows: usize::from(rows > decode_rows),
        count,
        rank,
        experts,
        ranks,
        threads,
    };
    Some(vec![Draft::new(kern, [ids], total)])
}

tessera_lower::rule!("balance_ids", propose);
