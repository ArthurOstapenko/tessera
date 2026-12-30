//! Per-row activation steering, after a complete writer.

use crate::{AHEAD, WIDE, io_name, per_lane_row, per_row, stage_rule};
use tessera_codegen::prelude::*;
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, f32_or_bf16};
use tessera_lower::{Kernel, Needs, T, Tree, sites};

tessera_lower::knob_table! {
    kernel "lane_steer";
    ahead = AHEAD as usize, knob 1..=16;
}

#[kernel]
fn steer<const WIDE: u32>(
    #[form(storage)] x: Buf<Dyn>,
    controls: Buf<U32>,
    dirs: Buf<F32>,
    params: Buf<F32>,
    #[form(storage)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    profiles: u32,
    #[build] lanes: u32,
    #[build] vector: bool,
    #[build] ahead: u32,
    #[build] storage: &'static dyn Stored,
) {
    let row = gid() / lanes;
    if row >= rows {
        return;
    }
    let at = row as u64 * width as u64;
    let control = row as u64 * 2u64;
    let slot = controls[control];
    let param = slot as u64 * 2u64;
    let mut eff = 0.0f32;
    if slot < profiles {
        eff = f32::from_bits(controls[control + 1u64]) * params[param];
    }
    if eff == 0.0f32 {
        if vector {
            for i in (lane() * WIDE..width).by(lanes * WIDE) {
                let v = x.load4(at + i as u64);
                out.store4(at + i as u64, v);
            }
        } else {
            for i in 0..width {
                out[at + i as u64] = x[at + i as u64];
            }
        }
        return;
    }
    let base = slot as u64 * width as u64;
    let mode = params[param + 1u64];
    let mut a = 1.0f32;
    let mut b = eff;
    if mode == 0.0f32 {
        let mut dot = 0.0f32;
        if vector {
            for i in (lane() * WIDE..width).by(lanes * WIDE).unroll(ahead) {
                let y = x.load4(at + i as u64);
                let d = dirs.load4(base + i as u64);
                dot += (y.x * d.x + y.y * d.y) + (y.z * d.z + y.w * d.w);
            }
            dot = sum32(dot);
        } else {
            for i in 0..width {
                dot += x[at + i as u64] * dirs[base + i as u64];
            }
        }
        b = -eff * dot;
    } else if mode == 2.0f32 {
        let mut dot = 0.0f32;
        let mut y2 = 0.0f32;
        if vector {
            for i in (lane() * WIDE..width).by(lanes * WIDE).unroll(ahead) {
                let y = x.load4(at + i as u64);
                let d = dirs.load4(base + i as u64);
                dot += (y.x * d.x + y.y * d.y) + (y.z * d.z + y.w * d.w);
                y2 += (y.x * y.x + y.y * y.y) + (y.z * y.z + y.w * y.w);
            }
            dot = sum32(dot);
            y2 = sum32(y2);
        } else {
            for i in 0..width {
                let y = x[at + i as u64];
                dot += y * dirs[base + i as u64];
                y2 += y * y;
            }
        }
        let r2 = y2 - dot * dot;
        if y2 > 0.0f32 && r2 > 1.0e-12f32 * y2 {
            let theta = eff * (dot * rsqrt(y2));
            let cs = cos(theta);
            let sn = sin(theta);
            let inv_r = rsqrt(r2);
            a = cs + (dot * inv_r) * sn;
            b = -(y2 * inv_r) * sn;
        } else {
            b = 0.0f32;
        }
    }
    if vector {
        for i in (lane() * WIDE..width).by(lanes * WIDE).unroll(ahead) {
            let y = x.load4(at + i as u64);
            let d = dirs.load4(base + i as u64);
            let v = F32x4::new(
                a * y.x + b * d.x,
                a * y.y + b * d.y,
                a * y.z + b * d.z,
                a * y.w + b * d.w,
            );
            out.store4(at + i as u64, v);
        }
    } else {
        for i in 0..width {
            out[at + i as u64] = a * x[at + i as u64] + b * dirs[base + i as u64];
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    steer::<WIDE>(1, false, 1, self.storage),
    threads = self.rows,
    accepts = if input == 0 { form.name() == self.storage.name() } else { !form.narrow() },
    emits = form.name() == self.storage.name(),
    entry = io_name(self.name(), self.storage, self.storage),
    load = Some(per_row(self.rows, self.width, body.trip(), table_bytes(self.rows, self.width))),
    load_key = tessera_lower::load_key((self.rows, self.width, self.profiles, self.storage.name())),
)]
struct Steer {
    rows: usize,
    width: usize,
    profiles: usize,
    storage: &'static dyn Stored,
}

fn table_bytes(rows: usize, width: usize) -> f64 {
    (8.0 * width as f64 + 16.0) * rows as f64
}

fn scalar(tree: &Tree, at: T, site: &sites::Stage) -> Option<Steer> {
    if site.stage != Stage::Steer {
        return None;
    }
    Some(Steer {
        rows: site.len.checked_div(site.width)?,
        width: site.width,
        profiles: tree.node(tree.node(at).args[2]).shape[0],
        storage: f32_or_bf16(
            tree.node(site.x).form.name() == "bf16" && tree.node(at).form.name() == "bf16",
        ),
    })
}

stage_rule!("steer", tree: scalar);

mod lanes {
    use super::*;

    #[derive(Clone, Copy, Debug, Kernel)]
    #[launch(
        steer::<WIDE>(self.lanes as u32, true, self.ahead, self.storage),
        name = "lane_steer",
        threads = self.rows * self.lanes,
        work = self.rows * self.width,
        needs = Needs::lanes(self.lanes),
        order = Order::PerConfig,
        accepts = if input == 0 { form.name() == self.storage.name() } else { !form.narrow() },
        emits = form.name() == self.storage.name(),
        entry = io_name(self.name(), self.storage, self.storage),
        load = Some(per_lane_row(self.rows, self.width, self.lanes, body.trip(), table_bytes(self.rows, self.width))),
        load_key = tessera_lower::load_key((self.rows, self.width, self.profiles, self.lanes, self.ahead, self.storage.name())),
        unproven,
    )]
    struct LaneSteer {
        rows: usize,
        width: usize,
        profiles: usize,
        lanes: usize,
        ahead: u32,
        storage: &'static dyn Stored,
    }

    fn vector(tree: &Tree, at: T, site: &sites::Stage) -> Option<LaneSteer> {
        let Steer {
            rows,
            width,
            profiles,
            storage,
        } = scalar(tree, at, site)?;
        if !width.is_multiple_of(WIDE as usize) {
            return None;
        }
        let tune = Tune::at(&tree.knobs, crate::plan_target(tree, rows));
        Some(LaneSteer {
            rows,
            width,
            profiles,
            storage,
            lanes: tree.lanes,
            ahead: tune.ahead() as u32,
        })
    }

    stage_rule!("lane_steer", tree: vector);
}
