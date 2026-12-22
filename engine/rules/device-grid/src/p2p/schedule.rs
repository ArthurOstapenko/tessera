//! Schedule choice for P2P transfers.

use super::LARGE_GRID;

/// Schedule choice for P2P transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// Fan-out, butterfly, or halving-doubling by payload size.
    #[default]
    Auto,
    /// Every rank writes all peers at once.
    Fanout,
    /// One peer per round: XOR for power-of-two ranks, shift otherwise.
    Rounds,
    /// Recursive doubling for power-of-two ranks, rounds otherwise.
    Butterfly,
    /// Reduce-scatter and all-gather for three or more ranks, fan-out otherwise.
    Scatter,
}

/// Picks `(sched_code, grid_blocks)` from payload and wire bytes.
pub(crate) const fn pick(
    bytes: usize,
    scatter_bytes: usize,
    ranks: u32,
    schedule: Schedule,
    cross: [usize; 2],
) -> (u32, u32) {
    let large = bytes >= cross[0];
    let huge = scatter_bytes >= cross[1];
    let pow2 = ranks.is_power_of_two();
    let sched = match schedule {
        Schedule::Fanout => 0,
        Schedule::Rounds => {
            if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Butterfly => {
            if ranks >= 4 && pow2 {
                2
            } else if ranks > 2 {
                1
            } else {
                0
            }
        }
        Schedule::Scatter => {
            if ranks >= 3 {
                3
            } else {
                0
            }
        }
        Schedule::Auto => {
            if ranks >= 3 && (huge || (!pow2 && scatter_bytes >= cross[1] / 4)) {
                3
            } else if large && ranks >= 4 && pow2 {
                2
            } else if large && ranks > 2 {
                1
            } else {
                0
            }
        }
    };
    let grid = if large { LARGE_GRID } else { 1 };
    (sched, grid)
}
