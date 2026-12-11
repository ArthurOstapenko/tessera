//! One throwaway default-size step at load warms first requests.

use super::{Denoise, Ideogram46, Mods};
use crate::ideogram::magic::MagicEngine;
use crate::ideogram::request::caption_ids;
use crate::ideogram::schedule::{LogitNormalSchedule, PIXELS_PER_OUTPUT_TOKEN};
use crate::ideogram::step::{StepConds, pack_step_meta, project_cond};
use tessera_tasks::Error;

impl Ideogram46 {
    /// Opens the default size's decoder and captures its step graphs.
    pub(super) fn warm(&mut self) -> Result<(), Error> {
        // Offload drops models per request. Hooks would see the step.
        if self.offload || self.hook.is_some() {
            return Ok(());
        }
        let side = self.opts.largest.min(1024);
        let grid = side / PIXELS_PER_OUTPUT_TOKEN;
        let ids = caption_ids(&self.rules.tokenizer, &[("", false, false)])?.remove(0);
        let (features, _) = self.encode_text_pair(&ids, None)?;
        let cond_m = self
            .cond_model
            .as_mut()
            .ok_or("ideogram: no transformer to warm")?;
        let (bucket, pad, cond_h, img_ind) =
            project_cond(cond_m, &features, ids.len(), &[], 0, self.hidden)?;
        let meta = pack_step_meta(pad, ids.len(), &[], bucket, grid, grid);
        let (mu, std, alpha) = (self.opts.mu, self.opts.std, self.opts.alpha);
        let d = Denoise {
            cond: StepConds::new(cond_h, img_ind, meta),
            uncond: None,
            sched: LogitNormalSchedule::for_resolution(side, side, mu, std, alpha),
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
