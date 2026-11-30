//! Trip costs, r64 split picks and GEMV helpers.

use tessera_linear::io::pick_divisor;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Launch, Load, Ops, Shape, Step};

/// One thread's trip. Bf16 widens with one integer op.
pub(crate) fn trip(float: usize, int: usize, loads: usize, bytes: usize) -> Ops {
    Ops {
        float: float as f64,
        int: int as f64,
        loads: loads as f64,
        width: bytes as f64 / loads as f64,
        fresh: 1.0,
        ..Ops::default()
    }
}

pub(crate) use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
pub(crate) use tessera_device::io_defs;

pub(crate) fn r64_ks(m: usize, n: usize, chunks: usize) -> usize {
    let base = n.div_ceil(64) * m.div_ceil(64);
    if chunks < 4 || base >= 96 {
        return 1;
    }
    let cap = if base >= 32 { 4 } else { 8 }.min(chunks / 2);
    let want = 96usize.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

pub(crate) fn gemv_load_for(
    form: &dyn Stored,
    [n, k]: [usize; 2],
    [groups, group]: [usize; 2],
    trips: f64,
    trip: Ops,
    [x_elem, y_elem]: [usize; 2],
) -> Option<Load> {
    Some(Load {
        threads: groups * group,
        group,
        trips,
        trip,
        reads: vec![form.bytes(n * k) as f64, (x_elem * k) as f64],
        written: (y_elem * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

pub(crate) fn gemv_launch(
    shape: Shape,
    n: usize,
    k: usize,
    act: Option<(u32, f32, f32)>,
    step: &Step,
) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(n),
        Arg::count(k),
    ];
    if let Some((mode, a, b)) = act {
        args.extend([Arg::value(&mode), Arg::value(&a), Arg::value(&b)]);
    }
    vec![Launch { args, shape }]
}
