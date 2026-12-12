//! Isolated DiT variants, switched only between jobs.

use super::*;
use serde_json::{Value, json};
use std::mem::swap;
use tessera_bundle::family::ideogram46::Transformer;
use tessera_overlay::adapters::{Archive, Command, Dynamic, Policy, Receipt, Selection};

pub(super) struct Branches {
    step: Dynamic,
    time: Option<Dynamic>,
}

impl Branches {
    fn compatible(&self, other: &Self) -> bool {
        self.step.compatible(&other.step)
            && match (&self.time, &other.time) {
                (None, None) => true,
                (Some(a), Some(b)) => a.compatible(b),
                _ => false,
            }
    }

    fn bytes(&self) -> u64 {
        self.step
            .bytes()
            .saturating_add(self.time.as_ref().map_or(0, Dynamic::bytes))
    }

    fn prepared(&self) -> u64 {
        self.step
            .prepared_bytes()
            .saturating_add(self.time.as_ref().map_or(0, Dynamic::prepared_bytes))
    }
}

/// Parked weights and models for one selection.
#[derive(Default)]
pub(super) struct Variant {
    merged: Option<Transformer>,
    dynamic: Option<Branches>,
    disk_key: Option<(String, Selection)>,
    setup: Duration,
    uses: u32,
    cond: Option<Model>,
    adaln: Option<Model>,
    step: Option<Model>,
    text: sample::TextCache,
    mods: Mods,
}

impl Variant {
    fn swap(&mut self, p: &mut Ideogram46) {
        if self.merged.is_some()
            || self.dynamic.as_ref().is_some_and(|d| d.time.is_some())
            || p.dynamic.as_ref().is_some_and(|d| d.time.is_some())
        {
            swap(&mut self.adaln, &mut p.adaln_model);
            swap(&mut self.mods, &mut p.mods);
        }
        if let Some(t) = &mut self.merged {
            swap(t, &mut p.weights.dit);
            swap(&mut self.cond, &mut p.cond_model);
            swap(&mut self.text, &mut p.text_cache);
        }
        swap(&mut self.dynamic, &mut p.dynamic);
        swap(&mut self.disk_key, &mut p.disk_key);
        swap(&mut self.step, &mut p.step_model);
    }

    fn bytes(&self) -> u64 {
        [&self.cond, &self.adaln, &self.step]
            .into_iter()
            .flatten()
            .map(Model::held_bytes)
            .sum()
    }
}

fn invalid(e: Error) -> Error {
    InvalidRequest(format!("invalid DiT adapter: {e}")).into()
}

fn limited(msg: &str) -> Error {
    Refused::new(429, "rate_limit_exceeded", msg).into()
}

impl Ideogram46 {
    pub(super) fn open_adaln(&self, progress: &Progress, dry: bool) -> Result<Model, Error> {
        let stage = &self.weights.dit.adaln;
        let factors = self.dynamic.as_ref().and_then(|d| d.time.as_ref());
        let (graph, pins) = match factors {
            Some(d) => d.graph(&stage.graph)?,
            None => (stage.graph.clone(), stage.pins.clone()),
        };
        let recipe = Recipe {
            pins: pins.native_activations().site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: self.opts.shape.clone(),
            ..Recipe::default()
        };
        let mut model = Model::open(graph, &recipe, &self.settings)?.bucketed(&[STEP_ROWS]);
        if !dry {
            let count = stage.graph.weights.len() as u32;
            stage
                .weights
                .each_counted(progress, count, |_| None, |at, w| model.load_one(at, w))?;
            if let Some(d) = factors {
                d.load(&mut model)?;
            }
        }
        Ok(model)
    }

    pub(super) fn open_step(&self, progress: &Progress, dry: bool) -> Result<Model, Error> {
        let stage = &self.weights.dit.step;
        let (graph, pins) = match &self.dynamic {
            Some(d) => d.step.graph(&stage.graph)?,
            None => (stage.graph.clone(), stage.pins.clone()),
        };
        let (early, late) = crate::ideogram::step_knobs(&self.opts.shape, self.opts.fp8_attention)?;
        let recipe = Recipe {
            pins: pins.native_activations().site(Site::Residual, BF16_FORM),
            compute: Compute::Bf16,
            shape: early,
            ..Recipe::default()
        };
        let mut model = Model::open(graph, &recipe, &self.settings)?;
        if self.late_steps() > 0 {
            model.add_variant(&late);
        }
        if !dry {
            let count = stage.graph.weights.len() as u32;
            let disk = match (&self.opts.adapters.disk, &self.disk_key) {
                (Some(root), Some((key, _))) => Some(Archive::new(
                    root,
                    self.opts.adapters.disk_bytes,
                    &self.dir.join("transformer"),
                    key,
                    &stage.graph,
                    &stage.pins,
                )?),
                _ => None,
            };
            if let Some(archive) = &disk
                && archive.restore(&mut model)?
            {
                self.disk_hit.set(true);
                return Ok(model);
            }
            let mut writer = match &disk {
                Some(archive) => archive.writer()?,
                None => None,
            };
            stage.weights.each_counted(
                progress,
                count,
                |_| None,
                |at, w| {
                    let held = if writer.is_some() {
                        w.held(Default::default())?
                    } else {
                        None
                    };
                    let value = held.as_ref().unwrap_or(w);
                    model.load_one(at, value)?;
                    if let Some(save) = &mut writer {
                        save.push(at, value)?;
                    }
                    Ok::<_, Error>(())
                },
            )?;
            if let Some(save) = writer {
                if let Some((_, selection)) = &self.disk_key {
                    selection.check().map_err(invalid)?;
                }
                save.finish()?;
            }
            if let Some(d) = &self.dynamic {
                d.step.load(&mut model)?;
            }
        }
        Ok(model)
    }

    fn room(&self) -> u64 {
        let host = sizer::host_headroom().saturating_sub(self.host_reserve);
        match sizer::free(&self.settings) {
            Some(device) => host.min(device.saturating_sub(self.vae_reserve)),
            None => host,
        }
    }

    fn variant(&mut self, s: &Selection, mode: Policy) -> Result<(Variant, bool), Error> {
        let mut v = Variant::default();
        if mode != Policy::Merged
            && let Some(previous) = self
                .variants
                .take(|r, _| r.mode == mode && r.loras == s.choices)
        {
            if previous.step.is_some() {
                return Ok((previous, true));
            }
            v = previous;
        }
        if mode == Policy::Dynamic {
            let factors = match v.dynamic.take() {
                Some(saved) => saved,
                None => {
                    let (step, time) = self.weights.branches(&s.specs).map_err(invalid)?;
                    let convert = |d: Dynamic| if self.opts.adapters.bf16 { d.bf16() } else { d };
                    let mut d = Branches {
                        step: convert(step),
                        time: time.map(convert),
                    };
                    let size = d.bytes();
                    let bound = self.weights.stages[0].saturating_add(size.saturating_mul(2));
                    if !self.offload && bound <= self.variants.limit && bound <= self.room() {
                        d.step.prepare().map_err(invalid)?;
                        if let Some(time) = &mut d.time {
                            time.prepare().map_err(invalid)?;
                        }
                    }
                    d
                }
            };
            let previous = self.variants.remove(|_, v| {
                v.step.is_some() && v.dynamic.as_ref().is_some_and(|d| d.compatible(&factors))
            });
            if let Some((receipt, mut parked)) = previous {
                let mut step = parked.step.take().expect("resident denoiser");
                let mut adaln = parked.adaln.take();
                let held = parked.dynamic.as_ref().map_or(0, Branches::prepared);
                if held > 0 {
                    let saved = parked.setup.saturating_mul(parked.uses);
                    self.variants.keep(receipt, held, saved, parked);
                }
                factors.step.load(&mut step)?;
                if let Some(time) = &factors.time {
                    time.load(adaln.as_mut().ok_or("missing AdaLN model")?)?;
                }
                v.adaln = adaln;
                v.step = Some(step);
            }
            v.dynamic = Some(factors);
        } else {
            let mut specs = self.opts.loras.clone();
            specs.extend_from_slice(&s.specs);
            v.merged = Some(
                self.weights
                    .merged(&self.dir, &self.overrides, &specs)
                    .map_err(invalid)?,
            );
            if mode == Policy::Cached && self.opts.adapters.disk.is_some() {
                let key = s.storage_key(&self.opts.loras)?;
                v.disk_key = Some((format!("ideogram46/{key}/{:?}", self.overrides), s.clone()));
            }
        }
        Ok((v, false))
    }

    fn mode(&self, selection: &Selection) -> Policy {
        match selection.policy {
            Policy::Auto if matches!(self.weights.dit_dtype.as_str(), "fp8" | "fp8_tile") => {
                Policy::Dynamic
            }
            Policy::Auto
                if self.variants.limit >= self.weights.stages[0]
                    || self.opts.adapters.disk.is_some() =>
            {
                Policy::Cached
            }
            Policy::Auto => Policy::Merged,
            explicit => explicit,
        }
    }

    pub(super) fn adapt<T>(
        &mut self,
        s: &Selection,
        warm: bool,
        run: impl FnOnce(&mut Self) -> Result<T, Error>,
    ) -> Result<(T, Receipt), Error> {
        s.check().map_err(invalid)?;
        let mode = self.mode(s);
        if warm && (mode == Policy::Merged || self.offload || self.variants.limit == 0) {
            return Err(InvalidRequest(
                "preloading needs a resident dynamic or cached model".into(),
            )
            .into());
        }
        let started = Instant::now();
        self.variants.refresh(&s.choices);
        let (mut slot, hit) = self.variant(s, mode)?;
        let estimate =
            self.weights.stages[0].saturating_add(slot.dynamic.as_ref().map_or(0, Branches::bytes));
        if slot.step.is_none() && !self.offload {
            let total = self.room().saturating_add(self.variants.held());
            self.variants.trim(total.saturating_sub(estimate));
            if estimate > self.room() {
                self.vae.clear();
                if estimate > self.room() {
                    return Err(limited("insufficient memory for a second DiT"));
                }
            }
        }
        self.wanted()?;
        let reused = !hit && slot.step.is_some();
        let factor_hit = !hit && slot.uses > 0;
        self.disk_hit.set(false);
        let mut setup = Duration::ZERO;
        slot.swap(self);
        let result = (|| {
            if !self.offload && self.step_model.is_none() {
                if self.dynamic.is_some() {
                    if self.adaln_model.is_none() {
                        self.adaln_model = Some(self.open_adaln(&Progress::default(), false)?);
                    }
                    self.step_model = Some(self.open_step(&Progress::default(), false)?);
                } else {
                    self.open_dit()?;
                }
            }
            s.check().map_err(invalid)?;
            self.wanted()?;
            setup = started.elapsed();
            run(self)
        })();
        if self.offload {
            self.drop_dit();
            self.vae.clear();
        }
        slot.swap(self);
        let out = result?;
        s.check().map_err(invalid)?;
        let mut receipt = s.receipt(mode, hit);
        receipt.reused_graph = reused;
        receipt.factor_hit = factor_hit;
        if mode == Policy::Dynamic {
            receipt.factor_dtype = Some(if self.opts.adapters.bf16 {
                "bf16"
            } else {
                "f32"
            });
        }
        receipt.disk_hit = self.disk_hit.replace(false);
        if !self.offload && mode != Policy::Merged {
            slot.text = Default::default();
            slot.mods = Default::default();
            let bytes = slot
                .bytes()
                .max(estimate)
                .saturating_add(slot.dynamic.as_ref().map_or(0, Branches::prepared));
            if !hit && !factor_hit {
                slot.setup = setup;
            }
            slot.uses = slot.uses.saturating_add(1);
            let saved = slot.setup.saturating_mul(slot.uses);
            let held = self.variants.keep(receipt.clone(), bytes, saved, slot);
            if !held && warm {
                return Err(limited("variant exceeds the resident LoRA cache budget"));
            }
        }
        Ok((out, receipt))
    }

    /// Manage loaded variants. Unloading preserves the catalog files.
    pub fn manage(&mut self, cmd: Command) -> Result<Value, Error> {
        let catalog = self.rules.catalog.clone().ok_or_else(|| {
            InvalidRequest("configure --image-lora-dir to select adapters".into())
        })?;
        match cmd {
            Command::List => {}
            Command::Unload { name } => self.variants.evict(Some(&name)),
            Command::Clear => self.variants.evict(None),
            Command::Load { loras, lora_mode } => {
                let s = catalog.select(&loras, lora_mode).map_err(invalid)?;
                if s.specs.is_empty() {
                    return Err(InvalidRequest("load needs a nonzero adapter".into()).into());
                }
                let (_, info) = self.adapt(&s, true, |_| Ok(()))?;
                return Ok(json!({"loaded": info}));
            }
        }
        let resident: Vec<_> = self
            .variants
            .list()
            .map(|(r, b, v)| {
                json!({"mode":r.mode,"loras":r.loras,"bytes":b,"factor_dtype":r.factor_dtype,
                "model_loaded":v.step.is_some(),"uses":v.uses,"setup_ms":v.setup.as_secs_f64()*1000.})
            })
            .collect();
        Ok(json!({"available":catalog.names()?, "resident":resident,
            "limit_bytes":self.variants.limit,"held_bytes":self.variants.held()}))
    }
}
