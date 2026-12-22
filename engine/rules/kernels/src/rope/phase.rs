//! Rotary angles from positions, reduced mod 2pi or not.

use tessera_codegen::prelude::*;

/// Cody-Waite phase of `pos * turn` mod 2pi, `pos` under 2^24.
#[kernel]
fn rope_phase(pos: u32, turn: f32) -> f32 {
    let pf = pos as f32;
    let ph = f32::from_bits(pf.to_bits() & 0xffff_f000);
    let th = f32::from_bits(turn.to_bits() & 0xffff_f000);
    let p_hi = pf * turn;
    let p_lo = (((ph * th - p_hi) + ph * (turn - th)) + (pf - ph) * th) + (pf - ph) * (turn - th);
    let k = ((p_hi * 0.159_154_94_f32 + 0.5f32) as u32) as f32;
    let kh = f32::from_bits(k.to_bits() & 0xffff_f000);
    let r = (p_hi - kh * 6.283_203_125_f32) - (k - kh) * 6.283_203_125_f32 + p_lo;
    (r + kh * 1.781_433_8e-5_f32) + (k - kh) * 1.781_433_8e-5_f32 + k * 3.482_206_5e-9_f32
}

/// `pair`'s angle at `pos`: mod 2pi, else the f32 product.
#[kernel]
pub(super) fn rope_angle(pos: u32, pair: u32, width: u32, theta: f32, reduce: bool) -> f32 {
    let turn = 1.0f32 / pow(theta, (2 * pair) as f32 / width as f32);
    let product = pos as f32 * turn;
    if reduce {
        rope_phase(pos, turn)
    } else {
        product
    }
}
