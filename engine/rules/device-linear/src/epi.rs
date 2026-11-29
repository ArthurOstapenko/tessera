//! Shared epilogue matching, split-K divisor, matmul site, and GEMV helpers.

use super::{Backend, THREADS, needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Launch, Load, Needs, Ops, Shape, Step};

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

pub(crate) fn cuda_needs(group_bytes: usize) -> Needs {
    needs(Backend::Cuda, group_bytes, THREADS)
}

pub(crate) use tessera_device::io_defs;

pub(crate) fn rocm_needs(group_bytes: usize, group_threads: usize, tile: bool) -> Needs {
    Needs {
        tile,
        ..needs(Backend::Rocm, group_bytes, group_threads)
    }
}

pub(crate) fn x_accepts(x_bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if x_bf16 { "bf16" } else { "f32" }
}

pub(crate) fn weight_io_accepts(
    input: usize,
    x_bf16: bool,
    o_bf16: bool,
    expected: &dyn Stored,
    form: &dyn Stored,
) -> bool {
    match input {
        0 => x_accepts(x_bf16, form),
        1 => form.name() == expected.name(),
        2 => x_accepts(o_bf16, form),
        _ => form.name() == "f32",
    }
}

pub(crate) fn weight_x_accepts(
    input: usize,
    x_bf16: bool,
    expected: &dyn Stored,
    form: &dyn Stored,
) -> bool {
    weight_io_accepts(input, x_bf16, false, expected, form)
}

pub(crate) fn pick_divisor(chunks: usize, want: usize, cap: usize) -> usize {
    for d in want..=cap {
        if chunks.is_multiple_of(d) {
            return d;
        }
    }
    for d in (1..want).rev() {
        if chunks.is_multiple_of(d) {
            return d;
        }
    }
    1
}

pub(crate) fn r64_ks(m: usize, n: usize, chunks: usize) -> usize {
    let base = n.div_ceil(64) * m.div_ceil(64);
    if chunks < 4 || base >= 96 {
        return 1;
    }
    let cap = if base >= 32 { 4 } else { 8 }.min(chunks / 2);
    let want = 96usize.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

pub(crate) fn has_other(mode: u32) -> bool {
    matches!(mode & 15, 1..=4 | 6..=8)
}

pub(crate) fn has_bias2(mode: u32) -> bool {
    (mode & 15) == 8
}

pub(crate) fn is_bias_bf16(mode: u32) -> bool {
    (mode & 16) != 0
}

pub(crate) fn rocm_o_bf16(mode: u32) -> bool {
    matches!(mode & 15, 2 | 6 | 7) && is_bias_bf16(mode)
}

pub(crate) fn epi_args(
    step: &Step,
    other_at: usize,
    mode: u32,
    active: bool,
    rot_out: bool,
) -> (Arg, Arg) {
    let has_o = active && has_other(mode);
    let other = if has_o {
        step.read(other_at)
    } else {
        step.read(0)
    };
    let bias = if active && (has_bias2(mode) || rot_out) {
        step.read(other_at + usize::from(has_o))
    } else {
        step.read(0)
    };
    (other, bias)
}

pub(crate) fn epi_accepts(
    mode: u32,
    input: usize,
    other_at: usize,
    o_bf16: bool,
    form: &dyn Stored,
) -> bool {
    if has_other(mode) && input == other_at {
        return x_accepts(o_bf16, form);
    }
    if has_bias2(mode) && input == other_at + 1 {
        return x_accepts(is_bias_bf16(mode), form);
    }
    form.name() == "f32"
}

pub(crate) fn push_epi_reads(reads: &mut Vec<f64>, mode: u32, o_bf16: bool, m: usize, n: usize) {
    let base = mode & 15;
    let o_elem = if o_bf16 { 2 } else { 4 };
    if matches!(base, 1 | 3 | 4 | 8) {
        reads.push((o_elem * m * n) as f64);
    }
    if matches!(base, 2 | 6 | 7) {
        reads.push((o_elem * n) as f64);
    }
    if base == 8 {
        let b_elem = if is_bias_bf16(mode) { 2 } else { 4 };
        reads.push((b_elem * n) as f64);
    }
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
