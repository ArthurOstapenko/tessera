//! Throwaway steps at load warm first requests.

use super::{Denoise, Ideogram46};
use crate::ideogram::magic::MagicEngine;
use crate::ideogram::magic::mode::plan_local;
use crate::ideogram::queue::units;
use crate::ideogram::request::caption_ids;
use crate::ideogram::schedule::{LogitNormalSchedule, PIXELS_PER_OUTPUT_TOKEN};
use crate::ideogram::step::{COND_BUCKET, StepConds, compute_adaln_mods, pack_step_meta, run_step};
use crate::ideogram::vae::{Half, Key};
use std::sync::Arc;
use std::time::Instant;
use tessera_engine::ideogram46::IN_CHANNELS;
use tessera_engine::progress::Progress;
use tessera_engine::{DimName, Engine, Graph, Input, Model, Tensor};
use tessera_tasks::Error;

/// Plans shape-only inputs at the graph's upper bounds.
pub(in crate::ideogram) fn plan_max(model: &mut Model, graph: &Graph) -> Result<(), Error> {
    Ok(model.plan_for(&shaped(graph, &[])?)?)
}

/// Shape-only inputs at `sizes`, other axes at their bounds.
pub(super) fn shaped(graph: &Graph, sizes: &[(DimName, u64)]) -> Result<Vec<Tensor>, Error> {
    let bound = |name| match sizes.iter().find(|(d, _)| *d == name) {
        Some(&(_, n)) => Some(n),
        None => graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.size.max()),
    };
    let mut inputs = Vec::new();
    for port in &graph.entries[0].inputs {
        let mut shape = Vec::new();
        for axis in &port.ty.shape.0 {
            let n = axis
                .value(&graph.dims, &bound)
                .ok_or("unresolved Ideogram input dimension")?;
            shape.push(n as usize);
        }
        inputs.push(Tensor::from_bytes(shape, port.ty.dtype, &[]));
    }
    Ok(inputs)
}

pub(super) fn integrators(
    max_rows: u64,
    settings: &tessera_engine::Settings,
    plan: bool,
) -> Result<[Model; 3], Error> {
    let [scale, add] = tessera_engine::ideogram46::euler_program(max_rows);
    let recipe = tessera_engine::Recipe {
        pins: tessera_engine::Pins::default().activations(tessera_engine::form::F32_FORM),
        ..Default::default()
    };
    let open = |graph: &Graph| -> Result<Model, Error> {
        let mut model = Model::open(graph.clone(), &recipe, settings)?;
        if plan {
            plan_max(&mut model, graph)?;
        }
        Ok(model)
    };
    Ok([open(&scale)?, open(&add)?, open(&add)?])
}

pub(super) struct Probes {
    _magic: Option<(Engine, Model)>,
    stages: Vec<Model>,
}

impl Ideogram46 {
    /// Keep resident runners together when measuring peak memory.
    pub(super) fn plan_stages(&self, progress: &Progress) -> Result<Box<Probes>, Error> {
        let magic = match &self.rules.local {
            Some(context) => Some(crate::ideogram::magic::local::plan(
                &self.dir,
                &self.opts,
                &self.overrides.under("text_encoder"),
                &self.settings,
                progress,
                context.clone(),
            )?),
            None => None,
        };
        let mut probes = Box::new(Probes {
            _magic: magic.filter(|_| !self.offload || self.keep_magic),
            stages: Vec::new(),
        });
        let mut keep = |model| {
            if !self.offload {
                probes.stages.push(model);
            }
        };
        let mut text = self.open_text_encoder(progress)?;
        plan_max(&mut text, &self.weights.text.graph)?;
        keep(text);
        let (mut cond, mut adaln, mut step, _, _) = self.open_transformer(progress)?;
        let dit = &self.weights.dit;
        plan_max(&mut cond, &dit.cond.graph)?;
        plan_max(&mut adaln, &dit.adaln.graph)?;
        for variant in 0..=usize::from(self.late > 0) {
            step.use_variant(variant);
            plan_max(&mut step, &dit.step.graph)?;
        }
        if self.opts.device_euler && self.hook.is_none() {
            for model in integrators(self.rules.max_img as u64, &self.settings, true)? {
                keep(model);
            }
        }
        for model in [cond, adaln, step] {
            keep(model);
        }
        for key in self.vae_most() {
            keep(self.plan_vae(self.vae_graph(key)?)?);
        }
        Ok(probes)
    }

    /// Plans local Magic Prompt beside the stages and their scratch.
    pub(super) fn plan_beside(&mut self, memory: u64, progress: &Progress) -> Result<(), Error> {
        let sizing = tessera_engine::sizer::sizing();
        drop(self.plan_stages(&Progress::default())?);
        let headroom = sizing.sized().scratch + memory / super::VAE_MARGIN;
        let budget = (memory, false, &self.weights.stages[..], headroom);
        let (dir, opts, overrides) = (&self.dir, &self.opts, &self.overrides);
        match plan_local(dir, budget, opts, overrides, progress)? {
            Some((_, context)) => self.rules.local = Some(Arc::new(context)),
            None => self.rules.disable_magic(super::MAGIC_FAILED),
        }
        Ok(())
    }

    /// The largest reference encoder and output decoder.
    pub(super) fn vae_most(&self) -> [Key; 2] {
        use super::{AE_SCALE_FACTOR, MAX_REF_TOKENS};
        use crate::ideogram::schedule::{PIXELS_PER_REF_TOKEN, snap_reference_size};
        let limit = MAX_REF_TOKENS.isqrt() * PIXELS_PER_REF_TOKEN;
        let side = snap_reference_size(limit, limit).0 / AE_SCALE_FACTOR;
        let grid = self.opts.largest / PIXELS_PER_OUTPUT_TOKEN;
        [(Half::Encoder, side, side), (Half::Decoder, grid, grid)]
    }

    pub(super) fn vae_graph(&self, (half, h, w): Key) -> Result<Graph, Error> {
        use tessera_engine::vae::{Config, PatchOrder, encode_program, program};
        const FILE: &str = "vae/config.json";
        let grid = [h as u64, w as u64];
        let config = self
            .overrides
            .read(FILE, Some(&self.dir.join(FILE)), |k| match half {
                Half::Encoder => Config::read_encode(k, grid, 1),
                Half::Decoder => Config::read_with(k, grid, PatchOrder::SpatialFirst, 1),
            })?;
        Ok(match half {
            Half::Encoder => encode_program(&config),
            Half::Decoder => program(&config),
        })
    }

    /// A VAE model for `graph` without its weights.
    pub(super) fn plan_vae(&self, graph: Graph) -> Result<Model, Error> {
        use tessera_engine::form::BF16_FORM;
        use tessera_engine::{Compute, PathSeg, Pins, Recipe};
        let mut pins = Pins::default().activations(BF16_FORM);
        for w in &graph.weights {
            if w.ty.shape.0.len() >= 2 {
                pins = pins.pin(&PathSeg::dotted(&w.path), BF16_FORM);
            }
        }
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            barred: crate::ideogram::barred(),
            ..Recipe::default()
        };
        Ok(Model::open(graph, &recipe, &self.settings)?)
    }

    /// Logs which requests `--device-euler` integrates on the device.
    pub(super) fn note_euler(&self, progress: &Progress) {
        let note = match (self.opts.device_euler, &self.opts.script) {
            (false, _) => return,
            (true, Some(_)) => "--device-euler is off: --script steps on the host",
            (true, None) => {
                "--device-euler runs guidance 0 or 1 with 2 or more steps; others step on the host"
            }
        };
        progress.note(note);
    }

    /// Plans and decodes the largest size, then runs the default.
    pub(super) fn warm(&mut self) -> Result<(), Error> {
        // Offload drops models per request. Hooks would see the step.
        if self.offload || self.hook.is_some() {
            return Ok(());
        }
        let (side, most) = (self.opts.largest.min(1024), self.opts.largest);
        let (hidden, layers, late) = (self.hidden, self.layers, self.late > 0);
        let ids = caption_ids(&self.rules.tokenizer, &[("", false, false)])?.remove(0);
        let (bucket, pad, cond_h, img_ind) = self.condition(&ids, (Vec::new(), 0))?;
        let none = "ideogram: no transformer to warm";
        let (mu, std, alpha) = (self.opts.mu, self.opts.std, self.opts.alpha);
        let sched = LogitNormalSchedule::for_resolution(side, side, mu, std, alpha);
        let adaln_m = self.adaln_model.as_mut().ok_or(none)?;
        let at = [sched.at(0, 1)];
        let mods = compute_adaln_mods(adaln_m, &at, hidden, layers, &self.opts.shape)?.remove(0);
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
            let z = Tensor::f32(vec![grid * grid, IN_CHANNELS as usize], zeros(grid));
            run_step(step_m, &cond, &z, Input::Host(&mods), None, false)?;
        }
        // The largest decoder first: the default one stays newest.
        if most > side {
            let grid = most / PIXELS_PER_OUTPUT_TOKEN;
            self.vae_decode((grid, grid), &zeros(grid))?;
        }
        let d = Denoise {
            cond: cond.into(),
            uncond: None,
            sched,
            steps: if self.opts.device_euler { 2 } else { 1 },
            guidance: 1.0,
            seed: 0,
            work: 0.,
            grid: (grid, grid),
            partial: None,
        };
        let started = Instant::now();
        let z = self.denoise(&d, 0, None, None)?;
        let rows = grid * grid + ids.len().next_multiple_of(COND_BUCKET);
        let work = units(rows, d.steps, 1);
        self.queue.warmed(started.elapsed(), work);
        self.vae_decode((grid, grid), z.floats()?)?;
        if let Some(MagicEngine::Local(magic)) = self.magic.get().as_deref() {
            magic.warm()?;
        }
        Ok(())
    }
}
