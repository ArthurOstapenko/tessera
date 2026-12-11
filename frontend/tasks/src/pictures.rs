//! Transformer latents to pictures, through FLUX.2's VAE.

use crate::Error;
use crate::api::Image;
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::family::vae::decoder;
use tessera_engine::form::BF16_FORM;
use tessera_engine::vae::{TAPS, TOKEN, upsample_ids};
use tessera_engine::{
    Compute, Input, Model, PathSeg, Pins, Recipe, Resident, Settings, Tensor, Weight,
};

pub struct Pictures {
    model: Model,
    /// Transformer tokens a side.
    side: usize,
    /// 3x3 neighbour index tables for each level, fed once.
    neighbours: Vec<Resident>,
    /// Pixels a side of the final decoded image.
    out_side: Option<usize>,
}

fn edge_pixel(slot: &mut [u32; 9], r: isize, c: isize, side: isize, pad: u32) {
    let mut k = 0;
    for dr in -1..=1 {
        let rr = r + dr;
        let row_ok = (0..side).contains(&rr);
        let row_base = rr * side;
        for dc in -1..=1 {
            let cc = c + dc;
            slot[k] = if row_ok && (0..side).contains(&cc) {
                (row_base + cc) as u32
            } else {
                pad
            };
            k += 1;
        }
    }
}

/// Each pixel's 3x3 neighbours, row-major. Past the edge reads zero.
pub(crate) fn neighbours(side: usize) -> Vec<u32> {
    let total = side * side;
    if total == 0 {
        return Vec::new();
    }
    let pad = total as u32;
    let mut ids = vec![0u32; total * TAPS as usize];
    let slots = ids.as_chunks_mut::<9>().0;
    let s_isize = side as isize;
    if side < 3 {
        for r in 0..side {
            for c in 0..side {
                edge_pixel(
                    &mut slots[r * side + c],
                    r as isize,
                    c as isize,
                    s_isize,
                    pad,
                );
            }
        }
        return ids;
    }
    for c in 0..side {
        edge_pixel(&mut slots[c], 0, c as isize, s_isize, pad);
        let last = (side - 1) * side + c;
        edge_pixel(&mut slots[last], s_isize - 1, c as isize, s_isize, pad);
    }
    let s_u32 = side as u32;
    for r in 1..side - 1 {
        let row_slots = &mut slots[r * side..(r + 1) * side];
        edge_pixel(&mut row_slots[0], r as isize, 0, s_isize, pad);
        edge_pixel(
            &mut row_slots[side - 1],
            r as isize,
            s_isize - 1,
            s_isize,
            pad,
        );
        let mid_base = (r as u32) * s_u32;
        let prev_base = mid_base - s_u32;
        let next_base = mid_base + s_u32;
        for (idx, slot) in row_slots[1..side - 1].iter_mut().enumerate() {
            let c = (idx + 1) as u32;
            let p = prev_base + c;
            let m = mid_base + c;
            let n = next_base + c;
            *slot = [p - 1, p, p + 1, m - 1, m, m + 1, n - 1, n, n + 1];
        }
    }
    ids
}

#[inline]
fn to_byte(v: f32) -> u8 {
    ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Converts packed `[-1, 1]` RGB floats into opaque RGBA bytes.
pub(crate) fn rgb_to_rgba(px: &[f32]) -> Vec<u8> {
    let pixels = px.len() / 3;
    let mut rgba = vec![0u8; pixels * 4];
    let (dst4, dst_rem) = rgba.as_chunks_mut::<16>();
    let (src4, src_rem) = px.as_chunks::<12>();
    for (d, s) in dst4.iter_mut().zip(src4) {
        *d = [
            to_byte(s[0]),
            to_byte(s[1]),
            to_byte(s[2]),
            255,
            to_byte(s[3]),
            to_byte(s[4]),
            to_byte(s[5]),
            255,
            to_byte(s[6]),
            to_byte(s[7]),
            to_byte(s[8]),
            255,
            to_byte(s[9]),
            to_byte(s[10]),
            to_byte(s[11]),
            255,
        ];
    }
    for (d, s) in dst_rem
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src_rem.as_chunks::<3>().0)
    {
        *d = [to_byte(s[0]), to_byte(s[1]), to_byte(s[2]), 255];
    }
    rgba
}

impl Pictures {
    /// The VAE in `dir`, sized for one launch.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        [side, seqs]: [usize; 2],
        config: &Overrides,
    ) -> Result<Self, Error> {
        let mut d = decoder(dir, [side as u64, seqs as u64], config)?;
        let mut pins = Pins::default().activations(BF16_FORM);
        for (meta, weight) in d.graph.weights.iter().zip(&mut d.weights) {
            if meta.ty.shape.0.len() >= 2
                && let Weight::Floats(tensor) = weight
            {
                let name = PathSeg::dotted(&meta.path);
                let packed = BF16_FORM.pack(tensor.floats()?);
                *weight = Weight::Packed(BF16_FORM, packed);
                pins = pins.pin(&name, BF16_FORM);
            }
        }
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            ..Recipe::default()
        };
        let mut model = Model::open(d.graph, &recipe, settings)?;
        model.load(&d.weights)?;
        let mut tables = Vec::with_capacity(d.sides.len() * 2 - 1);
        for &s in &d.sides {
            let s = s as usize;
            let ids = Tensor::u32(vec![s * s, TAPS as usize], neighbours(s));
            tables.push(Resident::new(ids));
        }
        for &s in &d.sides[..d.sides.len() - 1] {
            let s = s as usize;
            let o = 2 * s;
            let ids = Tensor::u32(vec![o * o, TAPS as usize], upsample_ids([s, s]));
            tables.push(Resident::new(ids));
        }
        let out_side = d.sides.last().map(|&s| s as usize);
        Ok(Self {
            model,
            side,
            neighbours: tables,
            out_side,
        })
    }

    /// One picture per block of `side^2` tokens.
    pub fn decode(&mut self, tokens: &[f32]) -> Result<Vec<Image>, Error> {
        let rows = self.side * self.side;
        let n = tokens.len() / (rows * TOKEN as usize);
        let latents = Tensor::f32(vec![n, rows, TOKEN as usize], tokens.to_vec());
        let mut inputs = Vec::with_capacity(1 + self.neighbours.len());
        inputs.push(Input::Host(&latents));
        inputs.extend(self.neighbours.iter().map(Input::Resident));
        let rgb = self.model.run_inputs(&inputs)?[0].floats()?.to_vec();
        let side = self.out_side.ok_or("a decoder with no levels")?;
        let picture = |px: &[f32]| Image {
            width: side,
            height: side,
            rgba: rgb_to_rgba(px),
        };
        Ok(rgb.chunks(side * side * 3).map(picture).collect())
    }
}
