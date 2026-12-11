//! Throwaway steps at load warm first requests.

use super::{Denoise, Ideogram46, Mods};
use crate::ideogram::magic::MagicEngine;
use crate::ideogram::request::caption_ids;
use crate::ideogram::schedule::{LogitNormalSchedule, PIXELS_PER_OUTPUT_TOKEN};
use crate::ideogram::step::{
    StepConds, compute_adaln_mods, pack_step_meta, project_cond, run_step,
};
use tessera_engine::Tensor;
use tessera_engine::ideogram46::IN_CHANNELS;
use tessera_tasks::Error;

impl Ideogram46 {
    /// Plans and decodes the largest size, then runs the default.
    pub(super) fn warm(&mut self) -> Result<(), Error> {
        // Offload drops models per request. Hooks would see the step.
        if self.offload || self.hook.is_some() {
            return Ok(());
        }
        let (side, most) = (self.opts.largest.min(1024), self.opts.largest);
        let (hidden, layers, late) = (self.hidden, self.layers, self.late_steps() > 0);
        let ids = caption_ids(&self.rules.tokenizer, &[("", false, false)])?.remove(0);
        let (features, _) = self.encode_text_pair(&ids, None)?;
        let none = "ideogram: no transformer to warm";
        let cond_m = self.cond_model.as_mut().ok_or(none)?;
        let (bucket, pad, cond_h, img_ind) =
            project_cond(cond_m, &features, ids.len(), &[], 0, hidden)?;
        let (mu, std, alpha) = (self.opts.mu, self.opts.std, self.opts.alpha);
        let sched = LogitNormalSchedule::for_resolution(side, side, mu, std, alpha);
        let adaln_m = self.adaln_model.as_mut().ok_or(none)?;
        let mods = compute_adaln_mods(adaln_m, &[sched.at(0, 1)], hidden, layers)?.remove(0);
        let step_m = self.step_model.as_mut().ok_or(none)?;
        let zeros = |grid: usize| vec![0.0f32; grid * grid * IN_CHANNELS as usize];
        // Late plan first, the largest size first: scratch only grows.
        if most > side {
            let grid = most / PIXELS_PER_OUTPUT_TOKEN;
            let (pos, bounds) = pack_step_meta(pad, ids.len(), &[], bucket, grid, grid);
            let z = Tensor::f32(vec![grid * grid, IN_CHANNELS as usize], zeros(grid));
            // Inputs in `run_step` order.
            let ins = [
                cond_h.clone(),
                z,
                img_ind.clone(),
                mods.clone(),
                pos,
                bounds,
            ];
            for at in [1, 0].into_iter().filter(|&at| late || at == 0) {
                step_m.use_variant(at);
                step_m.plan_for(&ins)?;
            }
        }
        let grid = side / PIXELS_PER_OUTPUT_TOKEN;
        let meta = pack_step_meta(pad, ids.len(), &[], bucket, grid, grid);
        let cond = StepConds::new(cond_h, img_ind, meta);
        if late {
            step_m.use_variant(1);
            run_step(step_m, &cond, &zeros(grid), grid * grid, &mods)?;
        }
        // The largest decoder first: the default one stays newest.
        if most > side {
            let grid = most / PIXELS_PER_OUTPUT_TOKEN;
            self.vae_decoder(grid, grid)?.decode(&zeros(grid))?;
        }
        let d = Denoise {
            cond,
            uncond: None,
            sched,
            steps: 1,
            guidance: 1.0,
            seed: 0,
            grid: (grid, grid),
        };
        let z = self.denoise(&d, &mut Mods::default(), 0)?;
        self.vae_decoder(grid, grid)?.decode(&z)?;
        if let Some(MagicEngine::Local(magic)) = &self.magic {
            magic.warm()?;
        }
        Ok(())
    }
}
