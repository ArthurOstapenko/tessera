//! FLUX.2 and FLUX.3 host times, positions and pipeline settings.

use crate::flux2::{AXES, LATENT, TIME};
use tessera_models_core::keys::Keys;

/// Cosines then sines of `1000 * t`, matching diffusers.
pub fn sinusoids(t: f32) -> Vec<f32> {
    let half = TIME as usize / 2;
    let at = |i: usize| t * 1000.0 * (-(10_000f32).ln() * i as f32 / half as f32).exp();
    let cos = (0..half).map(|i| at(i).cos());
    cos.chain((0..half).map(|i| at(i).sin())).collect()
}

/// FLUX.2 positions by axis: text, grid, then sparse refs.
pub fn positions_refs(text: usize, [h, w]: [usize; 2], refs: &[[u32; AXES]]) -> [Vec<u32>; AXES] {
    let mut ids: [Vec<u32>; AXES] = Default::default();
    let total = text + h * w + refs.len();
    for axis in &mut ids {
        axis.reserve(total);
    }
    for l in 0..text {
        ids[0].push(0);
        ids[1].push(0);
        ids[2].push(0);
        ids[3].push(l as u32);
    }
    for y in 0..h {
        for x in 0..w {
            ids[0].push(0);
            ids[1].push(y as u32);
            ids[2].push(x as u32);
            ids[3].push(0);
        }
    }
    for &r in refs {
        for (axis, v) in ids.iter_mut().zip(r) {
            axis.push(v);
        }
    }
    ids
}

/// FLUX.2 positions by axis: text by index, then the grid.
pub fn positions(text: usize, grid: [usize; 2]) -> [Vec<u32>; AXES] {
    positions_refs(text, grid, &[])
}

/// Active reference tokens, RoPE coords, and per-token attention weights.
pub struct PackedRef {
    pub latents: Vec<f32>,
    pub coords: Vec<[u32; AXES]>,
    pub weights: Vec<f32>,
}

/// Spatial placement and strength of a reference grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefLayout {
    /// Top-left `(y, x)` token offset on the target canvas.
    pub origin: [u32; 2],
    /// Optional `(y, x, h, w)` token crop inside the reference.
    pub crop: Option<[usize; 4]>,
    /// Integer `(y, x)` RoPE coordinate stride.
    pub stride: [u32; 2],
    /// Attention weight in `[0, 1]` applied via logit bias.
    pub strength: f32,
}

impl Default for RefLayout {
    fn default() -> Self {
        Self {
            origin: [0, 0],
            crop: None,
            stride: [1, 1],
            strength: 1.0,
        }
    }
}

/// Average normalized alpha per `patch x patch` token block.
pub fn patch_alpha(rgba: &[u8], [h, w]: [usize; 2], patch: usize) -> Vec<f32> {
    let (gh, gw) = (h / patch, w / patch);
    let mut out = vec![0.0f32; gh * gw];
    let inv = 1.0 / (patch * patch) as f32 / 255.0;
    for ty in 0..gh {
        for tx in 0..gw {
            let mut sum = 0u32;
            for dy in 0..patch {
                let row = (ty * patch + dy) * w + tx * patch;
                for dx in 0..patch {
                    sum += rgba[(row + dx) * 4 + 3] as u32;
                }
            }
            out[ty * gw + tx] = sum as f32 * inv;
        }
    }
    out
}

/// Compacts reference tokens, omitting patches with alpha below `eps`.
pub fn pack_ref(
    latent: &[f32],
    [gh, gw]: [usize; 2],
    t_offset: u32,
    layout: RefLayout,
    alpha: Option<&[f32]>,
    eps: f32,
) -> PackedRef {
    let ch = LATENT as usize;
    let (y0, x0, y1, x1) = match layout.crop {
        Some([cy, cx, ch_r, cw_r]) => (
            cy.min(gh),
            cx.min(gw),
            cy.saturating_add(ch_r).min(gh),
            cx.saturating_add(cw_r).min(gw),
        ),
        None => (0, 0, gh, gw),
    };
    let (sy, sx) = (layout.stride[0].max(1), layout.stride[1].max(1));
    let strength = layout.strength.clamp(0.0, 1.0);
    let mut latents = Vec::new();
    let mut coords = Vec::new();
    let mut weights = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let pos = y * gw + x;
            let eff = strength * alpha.map_or(1.0, |a| a[pos].clamp(0.0, 1.0));
            if eff < eps {
                continue;
            }
            latents.extend_from_slice(&latent[pos * ch..(pos + 1) * ch]);
            let ry = layout.origin[0] + (y - y0) as u32 * sy;
            let rx = layout.origin[1] + (x - x0) as u32 * sx;
            coords.push([t_offset, ry, rx, 0]);
            weights.push(eff);
        }
    }
    PackedRef {
        latents,
        coords,
        weights,
    }
}

/// Per-key attention logit bias: `0` for text/image, `ln(w)` for refs.
pub fn slot_bias(text: usize, rows: usize, ref_weights: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; text + rows + ref_weights.len()];
    let base = text + rows;
    for (i, &w) in ref_weights.iter().enumerate() {
        out[base + i] = w.clamp(1e-6, 1.0).ln();
    }
    out
}

/// Truncates `sigmas` to start at the first step `<= start_t`.
pub fn truncate_sigmas(sigmas: &[f32], start_t: f32) -> Vec<f32> {
    let t = start_t.clamp(0.0, 1.0);
    if t >= 1.0 || sigmas.is_empty() {
        return sigmas.to_vec();
    }
    let idx = sigmas
        .iter()
        .position(|&s| s <= t)
        .unwrap_or(sigmas.len() - 1);
    sigmas[idx..].to_vec()
}

/// Blends `source` into `noise` at Rectified Flow time `sigma`.
pub fn blend_noise(noise: &mut [f32], source: &[f32], sigma: f32, alpha: Option<&[f32]>) {
    let ch = LATENT as usize;
    let keep = 1.0 - sigma.clamp(0.0, 1.0);
    let tokens = noise.len() / ch;
    for pos in 0..tokens {
        let w_keep = keep * alpha.map_or(1.0, |a| a[pos].clamp(0.0, 1.0));
        let w_noise = 1.0 - w_keep;
        let base = pos * ch;
        for c in 0..ch {
            noise[base + c] = w_keep * source[base + c] + w_noise * noise[base + c];
        }
    }
}

/// Scales FLUX.3's image row positions.
const IMAGE_SCALE: f32 = 0.5;

/// Each row's FLUX.3 `(t, h, w, l)` positions.
pub fn positions_3(text: usize, [h, w]: [usize; 2]) -> Vec<[f32; AXES]> {
    let text = (0..text).map(|l| [0.0, 0.0, 0.0, l as f32]);
    let grid = (0..h).flat_map(move |y| {
        (0..w).map(move |x| [0.0, y as f32 * IMAGE_SCALE, x as f32 * IMAGE_SCALE, 0.0])
    });
    text.chain(grid).collect()
}

/// Diffusers' fitted shift for `tokens` rows over `steps`.
fn mu(tokens: usize, steps: usize) -> f64 {
    let (a1, b1, a2, b2) = (8.738_095_24e-5, 1.898_333_33, 0.000_169_27, 0.456_666_66);
    let n = tokens as f64;
    if n > 4300.0 {
        return a2 * n + b2;
    }
    let (m200, m10) = (a2 * n + b2, a1 * n + b1);
    let a = (m200 - m10) / 190.0;
    a * steps as f64 + (m200 - 200.0 * a)
}

/// Times from 1 to 0, shifted toward noise by `shift`.
pub fn shifted(shift: f64, steps: usize) -> Vec<f32> {
    let mut out: Vec<f32> = (0..steps)
        .map(|i| 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / (steps - 1).max(1) as f64)
        .map(|s| (shift / (shift + (1.0 / s - 1.0))) as f32)
        .collect();
    out.push(0.0);
    out
}

/// Times for `tokens` rows, by diffusers' fitted shift.
pub fn sigmas(tokens: usize, steps: usize) -> Vec<f32> {
    shifted(mu(tokens, steps).exp(), steps)
}

/// Which FLUX generation the transformer is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Two,
    Three,
}

impl Kind {
    /// The generation of a diffusers transformer class.
    pub fn of(class: &str) -> Self {
        match class {
            "Flux3Transformer2DModel" => Kind::Three,
            _ => Kind::Two,
        }
    }
}

/// The recipe's `[config.pipeline]` table.
#[derive(Clone)]
pub struct Pipeline {
    pub kind: Kind,
    /// The text model's layers the transformer reads.
    pub layers: Vec<u64>,
    /// Text rows each prompt pads to, at most.
    pub rows: usize,
    pub steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG).
    pub guidance: f32,
    /// FLUX.3's constant time shift.
    pub shift: f64,
    /// FLUX.3 prompts pad to a multiple of this.
    pub multiple: usize,
}

impl Pipeline {
    /// The table for `kind`, with defaults for a `distilled` model.
    pub fn read(k: &mut Keys, kind: Kind, distilled: bool) -> Self {
        let distilled = kind == Kind::Three || distilled;
        let steps = match (kind, distilled) {
            (Kind::Three, _) => 16,
            (_, true) => 4,
            _ => 50,
        };
        let (layers, rows) = match kind {
            Kind::Two => (vec![9, 18, 27], 512),
            Kind::Three => ((1..=8).map(|i| 4 * i).collect(), 1024),
        };
        let p = Pipeline {
            kind,
            layers: k.or(&["text_layers"], layers),
            rows: k.or(&["text_rows"], rows),
            steps: k.or(&["steps"], steps),
            guidance: k.or(&["guidance"], if distilled { 1.0 } else { 4.0 }),
            shift: k.or(&["shift"], 6.93),
            multiple: k.or(&["text_multiple"], 80),
        };
        let positive = [
            ("text_rows", p.rows > 0),
            ("steps", p.steps > 0),
            ("text_multiple", p.multiple > 0),
            ("shift", p.shift > 0.0),
        ];
        for (key, fits) in positive {
            if !fits {
                k.misfit(key, "must be positive");
            }
        }
        if kind == Kind::Three && p.guidance != 1.0 {
            k.misfit("guidance", "FLUX.3 runs without guidance");
        }
        p
    }
}
