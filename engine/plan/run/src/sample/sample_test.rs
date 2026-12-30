//! Metal's integer draw targets match the host's F64 steps.

use super::source;
use tessera_gpukit::backend::Backend;

/// `sample_round` in `sample.metal`, step by step.
fn round(hi: u64, lo: u64) -> (u64, i32) {
    let bits = match hi {
        0 => 64 - lo.leading_zeros() as i32,
        _ => 128 - hi.leading_zeros() as i32,
    };
    let drop = (bits - 53).max(0);
    if drop == 0 {
        return (lo, 0);
    }
    let kept = (hi << (64 - drop)) | (lo >> drop);
    let rest = (lo << (64 - drop)) | (kept & 1);
    (kept + u64::from(rest > 1 << 63), drop)
}

/// `sample_part` in `sample.metal`, step by step.
fn part(x: f32, total: u64, up: bool) -> u64 {
    let u = x.to_bits();
    if u as i32 <= 0 {
        return 0;
    }
    let (t, drop) = round(0, total);
    let m = u64::from((u & 0x7f_ffff) | 0x80_0000);
    let (lo, hi) = m.carrying_mul(t << drop, 0);
    let (q, drop) = round(hi, lo);
    let rise = drop + (u >> 23) as i32 - 150;
    if rise >= 0 {
        return q << rise;
    }
    let (whole, rest) = match rise > -64 {
        true => (q >> -rise, q << (64 + rise)),
        false => (0, q),
    };
    whole + u64::from(up && rest != 0)
}

/// Compares the goal and the need with their F64 forms.
fn check(x: f32, total: u64) {
    let wide = f64::from(x) * total as f64;
    let goal = part(x, total, false).min(total - total.min(1));
    let host = (wide.floor() as u64).min(total.saturating_sub(1));
    assert_eq!(goal, host, "goal of {x:e} and {total}");
    let need = part(x, total, true);
    assert_eq!(need, wide.ceil() as u64, "need of {x:e} and {total}");
}

#[test]
fn targets_match_f64() {
    // These lines are the steps above.
    let kernel = source(Backend::Metal);
    for step in [
        "ulong kept = (hi << ulong(64 - drop)) | (lo >> ulong(drop));",
        "ulong rest = (lo << ulong(64 - drop)) | (kept & 1ul);",
        "ulong q = sample_round(mulhi(m, t), m * t, drop);",
        "int rise = drop + int(u >> 23u) - 150;",
    ] {
        assert!(kernel.contains(step), "`{step}` changed: update this twin");
    }
    // Subnormals, their neighbours, and the last unit.
    let bits = [1, 0x7f_ffff, 0x80_0000, 0x80_0001, 0x3f7f_ffff].map(f32::from_bits);
    let plain = [0.0, -0.0, -0.5, 3e-6, 0.1, 0.5, 0.625, 0.75, 0.95, 1.0];
    // Powers of two, their neighbours, and ties past 53 bits.
    let near = |b: u32| {
        let (p, half) = (1u64 << b, 1u64 << b >> 53);
        [p - 1, p, p + 1, p + half, p + 3 * half]
    };
    for total in (0..63).flat_map(near).chain([(1 << 63) - 1]) {
        bits.iter().chain(&plain).for_each(|&x| check(x, total));
    }
    let mut state = 1u64;
    let mut next = || {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        state ^ (state >> 32)
    };
    for _ in 0..200_000 {
        let total = next() >> (1 + next() % 63);
        // A unit's steps, any F32 through one, and ties.
        check((next() >> 40) as f32 / 16_777_216.0, total);
        check(f32::from_bits((next() % 0x3f80_0001) as u32), total);
        check(0.75, total);
    }
}
