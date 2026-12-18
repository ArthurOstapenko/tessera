//! Isolated DiT variants, switched only between jobs.

use super::*;
use crate::ideogram::queue::{gib, never_fits};
use serde_json::{Value, json};
use std::mem::swap;
use std::sync::{Mutex, MutexGuard, PoisonError};
use tessera_bundle::family::ideogram46::Transformer;
use tessera_overlay::adapters::{
    Archive, Catalog, Choice, Command, Dynamic, Policy, Pool, Receipt, Selection,
};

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
    api::Refused(format!("invalid DiT adapter: {e}"), "loras").into()
}

fn limited(msg: &str, ahead: Duration) -> Error {
    Refused::new(429, "rate_limit_exceeded", msg)
        .after(ahead)
        .into()
}

/// Fails before the load when `--image-lora-disk` is unusable.
pub(super) fn probe_disk(opts: &IdeogramOptions) -> Result<(), Error> {
    match &opts.adapters.disk {
        Some(root) if !tessera_engine::check::active() && !sizer::counting() => {
            let at = root.display();
            Ok(Archive::probe(root).map_err(|e| format!("--image-lora-disk {at}: {e}"))?)
        }
        _ => Ok(()),
    }
}

fn catalog(rules: &Rules) -> Result<&Catalog, Error> {
    let why = "configure --image-lora-dir to select adapters";
    let missing = || api::Refused(why.into(), "loras");
    Ok(rules.catalog.as_ref().ok_or_else(missing)?)
}

/// Variant facts the HTTP side reads without the worker.
#[derive(Default)]
pub(super) struct Board(Mutex<Shown>);

#[derive(Default)]
struct Shown {
    /// Selections with a resident model, by mode.
    loaded: Vec<(Policy, Vec<Choice>)>,
    /// List rows of the resident variants.
    rows: Vec<Value>,
    held: u64,
    limit: u64,
    /// Second DiT bytes: a whole one, then a dynamic step.
    dit: [u64; 2],
    /// Most bytes a second DiT can get, if needed.
    room: Option<u64>,
    auto: Policy,
    /// The `auto` mode for adapters dynamic LoRA cannot run.
    whole: Policy,
    /// Whether a second DiT takes host memory.
    host: bool,
}

impl Board {
    fn shown(&self) -> MutexGuard<'_, Shown> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn room(&self) -> Option<u64> {
        self.shown().room
    }

    /// Sets the cost of a second DiT and its room.
    pub(super) fn plan(&self, room: u64, dit: [u64; 2], [auto, whole]: [Policy; 2], host: bool) {
        let mut shown = self.shown();
        (shown.room, shown.dit, shown.host) = (Some(room), dit, host);
        (shown.auto, shown.whole) = (auto, whole);
    }

    pub(super) fn post(&self, pool: &Pool<Variant>) {
        let mut shown = self.shown();
        (shown.loaded, shown.rows) = Default::default();
        for (r, bytes, v) in pool.list() {
            if v.step.is_some() {
                shown.loaded.push((r.mode, r.loras.clone()));
            }
            let setup = v.setup.as_secs_f64() * 1000.;
            shown
                .rows
                .push(json!({"mode": r.mode, "loras": r.loras, "bytes": bytes,
                "factor_dtype": r.factor_dtype, "model_loaded": v.step.is_some(),
                "uses": v.uses, "setup_ms": setup}));
        }
        (shown.held, shown.limit) = (pool.held(), pool.limit);
    }

    /// The catalog and the resident variants the worker last posted.
    pub(super) fn listing(&self, catalog: &Catalog) -> Result<Value, Error> {
        let available = catalog.names()?;
        let shown = self.shown();
        Ok(json!({"available": available, "resident": shown.rows,
            "limit_bytes": shown.limit, "held_bytes": shown.held}))
    }

    /// Extra host bytes for a cold selection, or an error.
    pub(super) fn cold(&self, s: &Selection) -> Result<u64, Error> {
        let shown = self.shown();
        let Some(room) = shown.room else {
            return Ok(0);
        };
        let mode = s.mode(shown.auto, shown.whole);
        if shown
            .loaded
            .iter()
            .any(|(m, c)| *m == mode && *c == s.choices)
        {
            return Ok(0);
        }
        let need = shown.dit[usize::from(mode == Policy::Dynamic)];
        if need > room {
            let dynamic = shown.dit[1] <= room && s.needs_merge.is_none();
            return Err(too_big(need, room, dynamic));
        }
        Ok(if shown.host { need } else { 0 })
    }
}

/// The 400 for a variant above the LoRA cache budget.
fn over_budget(bytes: u64, limit: u64) -> Error {
    let (bytes, limit) = (gib(bytes), gib(limit));
    never_fits(format!(
        "the LoRA variant needs {bytes}, above the {limit} LoRA cache budget"
    ))
}

/// The 400 for a second DiT that can never fit.
fn too_big(need: u64, room: u64, dynamic: bool) -> Error {
    let (need, room) = (gib(need), gib(room));
    let hint = if dynamic {
        ": lora_mode dynamic needs less"
    } else {
        ""
    };
    never_fits(format!(
        "this LoRA needs a second DiT of {need} beside the resident one, \
         but the device has at most {room}{hint}"
    ))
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
            barred: crate::ideogram::barred(),
            ..Recipe::default()
        };
        let mut model = Model::open(graph, &recipe, &self.settings)?;
        if self.late > 0 {
            model.add_variant(&late);
        }
        if !dry {
            let count = stage.graph.weights.len() as u32;
            // The snapshot is optional: its errors only cost load time.
            let skip =
                |e: Error| progress.note(&format!("WARNING: LoRA disk snapshot skipped: {e}"));
            let disk = match (&self.opts.adapters.disk, &self.disk_key) {
                (Some(root), Some((key, _))) => {
                    let model_dir = self.dir.join("transformer");
                    let limit = self.opts.adapters.disk_bytes;
                    Archive::new(root, limit, &model_dir, key, &stage.graph, &stage.pins)
                        .map_err(skip)
                        .ok()
                }
                _ => None,
            };
            if let Some(archive) = &disk
                && let Ok(true) = archive.restore(&mut model).map_err(skip)
            {
                self.disk_hit.set(true);
                return Ok(model);
            }
            let mut writer = disk
                .as_ref()
                .and_then(|a| a.writer().map_err(skip).ok().flatten());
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
                    if let Some(save) = &mut writer
                        && let Err(e) = save.push(at, value)
                    {
                        skip(e);
                        writer = None;
                    }
                    Ok::<_, Error>(())
                },
            )?;
            if let Some(save) = writer {
                if let Some((_, selection)) = &self.disk_key {
                    selection.check().map_err(invalid)?;
                }
                if let Err(e) = save.finish() {
                    skip(e);
                }
            }
            if let Some(d) = &self.dynamic {
                d.step.load(&mut model)?;
            }
        }
        Ok(model)
    }

    fn room(&self) -> u64 {
        let host = self.job_room();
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
                    } else {
                        d.step.verify().map_err(invalid)?;
                        if let Some(time) = &d.time {
                            time.verify().map_err(invalid)?;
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
            let merged = self
                .weights
                .merged(&self.dir, &self.overrides, &specs)
                .map_err(invalid)?;
            if let Some(note) = &merged.note {
                Progress::default().note(note);
            }
            v.merged = Some(merged);
            if mode == Policy::Cached && self.opts.adapters.disk.is_some() {
                match s.storage_key(&self.opts.loras) {
                    Ok(key) => {
                        let key = format!("ideogram46/{key}/{:?}", self.overrides);
                        v.disk_key = Some((key, s.clone()));
                    }
                    Err(e) => {
                        let why = format!("WARNING: LoRA disk snapshot skipped: {e}");
                        Progress::default().note(&why);
                    }
                }
            }
        }
        Ok((v, false))
    }

    /// The mode `auto` picks. Dynamic keeps FP8 codes, needs less.
    fn auto(&self, room: Option<u64>) -> Policy {
        let fp8 = matches!(self.weights.dit_dtype.as_str(), "fp8" | "fp8_tile");
        if fp8 || room.is_some_and(|room| self.weights.stages[0] > room) {
            Policy::Dynamic
        } else {
            self.whole()
        }
    }

    /// Cached when the pool can hold a whole DiT.
    fn whole(&self) -> Policy {
        let whole = self.weights.stages[0];
        if self.variants.limit >= whole || self.opts.adapters.disk.is_some() {
            Policy::Cached
        } else {
            Policy::Merged
        }
    }

    fn mode(&self, selection: &Selection) -> Policy {
        selection.mode(self.auto(self.board.room()), self.whole())
    }

    /// Bytes of the second DiT that `mode` opens.
    fn second(&self, mode: Policy, time: bool) -> u64 {
        let [_, adaln, step] = self.weights.dit_stages;
        match mode {
            Policy::Dynamic => step.saturating_add(if time { adaln } else { 0 }),
            _ => self.weights.stages[0],
        }
    }

    /// Checks at load that a second DiT can fit.
    pub(super) fn check_adapters(&self, progress: &Progress) -> Result<(), Error> {
        if let Some(catalog) = &self.rules.catalog {
            let skipped = catalog.misnamed()?;
            if !skipped.is_empty() {
                let rule = tessera_overlay::adapters::NAME_RULE;
                let names = skipped.join(", ");
                progress.note(&format!(
                    "--image-lora-dir skips names not of {rule}: {names}"
                ));
            }
        }
        let dry = tessera_engine::check::active() || sizer::counting();
        if self.rules.catalog.is_none() || self.offload || dry {
            return Ok(());
        }
        let room = self.room().saturating_add(self.vae.bytes());
        let [whole, step] = [self.weights.stages[0], self.weights.dit_stages[2]];
        let (free, need) = (gib(room), gib(step));
        if step > room {
            return Err(format!(
                "--image-lora-dir: LoRA needs a second DiT of {need} beside the \
                 resident one, but this device has {free} free"
            )
            .into());
        }
        if whole > room {
            let need = gib(whole);
            progress.note(&format!(
                "LoRA modes merged and cached need a second DiT of {need}, \
                 but this device has {free} free: only dynamic runs"
            ));
        }
        let auto = self.auto(Some(room));
        if auto == Policy::Dynamic && self.variants.limit < step {
            let limit = gib(self.variants.limit);
            progress.note(&format!(
                "LoRA variants are not kept: the {limit} cache budget is below \
                 one variant of {need}; raise --image-lora-cache-mib"
            ));
        }
        let modes = [auto, self.whole()];
        self.board.plan(room, [whole, step], modes, self.unified());
        Ok(())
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
            let why = "preloading needs a resident dynamic or cached model";
            return Err(api::Refused(why.into(), "loras").into());
        }
        let started = Instant::now();
        self.variants.refresh(&s.choices);
        let (mut slot, hit) = self.variant(s, mode)?;
        let factors = slot.dynamic.as_ref();
        let time = factors.is_some_and(|d| d.time.is_some());
        let estimate = (self.second(mode, time)).saturating_add(factors.map_or(0, Branches::bytes));
        let mut receipt = s.receipt(mode, hit);
        receipt.reused_graph = !hit && slot.step.is_some();
        receipt.factor_hit = !hit && slot.uses > 0;
        if mode == Policy::Dynamic {
            receipt.factor_dtype = Some(if self.opts.adapters.bf16 {
                "bf16"
            } else {
                "f32"
            });
        }
        self.disk_hit.set(false);
        let mut setup = None;
        let result = (|| {
            let limit = self.variants.limit;
            if warm && estimate > limit {
                return Err(over_budget(estimate, limit));
            }
            if slot.step.is_none() && !self.offload {
                self.fit(s, mode, estimate, time)?;
            }
            self.wanted()?;
            slot.swap(self);
            let ran = (|| {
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
                setup = Some(started.elapsed());
                s.check().map_err(invalid)?;
                self.wanted()?;
                run(self)
            })();
            if self.offload {
                self.drop_dit();
                self.vae.clear();
            }
            slot.swap(self);
            ran
        })();
        receipt.disk_hit = self.disk_hit.replace(false);
        // Adapter files that changed during the run are not cached.
        let current = s.check();
        let mut kept = None;
        // A loaded variant stays valid when its job fails.
        if !self.offload && mode != Policy::Merged && slot.step.is_some() && current.is_ok() {
            slot.text = Default::default();
            slot.mods = Default::default();
            let prepared = slot.dynamic.as_ref().map_or(0, Branches::prepared);
            let bytes = slot.bytes().max(estimate).saturating_add(prepared);
            if let Some(setup) = setup
                && !receipt.cache_hit
                && !receipt.factor_hit
            {
                slot.setup = setup;
            }
            slot.uses = slot.uses.saturating_add(1);
            let saved = slot.setup.saturating_mul(slot.uses);
            kept = Some((
                self.variants.keep(receipt.clone(), bytes, saved, slot),
                bytes,
            ));
        }
        let out = result?;
        if warm {
            current.map_err(invalid)?;
            if let Some((false, bytes)) = kept {
                return Err(over_budget(bytes, self.variants.limit));
            }
        }
        Ok((out, receipt))
    }

    /// Frees room for the second DiT of a cold variant.
    fn fit(&mut self, s: &Selection, mode: Policy, estimate: u64, time: bool) -> Result<(), Error> {
        if let Some(most) = self.board.room()
            && estimate > most
        {
            let dynamic = mode != Policy::Dynamic
                && s.needs_merge.is_none()
                && self.second(Policy::Dynamic, time) <= most;
            return Err(too_big(estimate, most, dynamic));
        }
        let total = self.room().saturating_add(self.variants.held());
        self.variants.trim(total.saturating_sub(estimate));
        if estimate > self.room() {
            self.vae.clear();
            if estimate > self.room() {
                let ahead = self.queue.ahead();
                return Err(limited("insufficient memory for a second DiT", ahead));
            }
        }
        Ok(())
    }

    /// Shows admission which variants are resident.
    pub(super) fn post(&self) {
        self.board.post(&self.variants);
    }

    /// Manage loaded variants. Unloading preserves the catalog files.
    pub fn manage(&mut self, cmd: Command) -> Result<Value, Error> {
        let catalog = catalog(&self.rules)?.clone();
        match cmd {
            Command::List => {}
            Command::Unload { name } => self.variants.evict(Some(&name)),
            Command::Clear => self.variants.evict(None),
            Command::Load { loras, lora_mode } => {
                let s = catalog.select(&loras, lora_mode).map_err(invalid)?;
                if s.specs.is_empty() {
                    let why = "load needs a nonzero adapter";
                    return Err(api::Refused(why.into(), "loras").into());
                }
                let (_, info) = self.adapt(&s, true, |_| Ok(()))?;
                return Ok(json!({"loaded": info}));
            }
        }
        self.post();
        self.board.listing(&catalog)
    }
}

impl Ideogram46Worker {
    /// Lists without the worker, and queues other commands as jobs.
    pub(crate) fn command(&self, cmd: Command) -> Result<Value, Error> {
        let catalog = catalog(&self.rules)?;
        let mut work = Work::default();
        match &cmd {
            Command::List => return self.board.listing(catalog),
            Command::Load { loras, lora_mode } => {
                let s = catalog.select(loras, *lora_mode).map_err(invalid)?;
                if !s.specs.is_empty() {
                    work.bytes.worker = self.board.cold(&s)?;
                }
            }
            Command::Unload { .. } | Command::Clear => {}
        }
        let client = Peer::current();
        crate::ideogram::wanted(client.as_ref())?;
        let ticket = self.queue.admit(work)?;
        let waited = Duration::ZERO;
        let queued = Queued {
            job: cmd,
            ticket,
            client,
            waited,
        };
        queued.run(&self.worker, |p, cmd, client, _| {
            p.client = client;
            let done = p.manage(cmd);
            p.client = None;
            done
        })
    }
}

/// Sampler defaults for requests that render with a LoRA.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Defaults {
    pub steps: Option<usize>,
    pub guidance: Option<f32>,
    pub snapback: Option<bool>,
}

impl Defaults {
    /// Ideogram's values for LoRAs from its training recipe.
    pub const RECOMMENDED: Self = Self {
        steps: Some(48),
        guidance: Some(3.),
        snapback: Some(false),
    };

    /// Whether `loras` or the `startup` overlays change the DiT.
    pub fn renders(loras: &[Choice], startup: &[tessera_overlay::OverlaySpec]) -> bool {
        loras.iter().any(Choice::active) || startup.iter().any(|s| s.scale != 0.)
    }

    /// Parses `off`, or items applied in order.
    pub fn parse(text: &str) -> Result<Option<Self>, String> {
        if text == "off" {
            return Ok(None);
        }
        let mut out = Self::default();
        for item in text.split(',').map(str::trim) {
            let bad = |why: &str| format!("--image-lora-defaults `{item}`: {why}");
            match item.split_once('=') {
                None if item == "recommended" => out = Self::RECOMMENDED,
                Some(("steps", n)) => match n.parse::<usize>() {
                    Ok(n) if n > 0 => out.steps = Some(n),
                    _ => return Err(bad("expected a positive step count")),
                },
                Some(("guidance", g)) => match g.parse::<f32>() {
                    Ok(g) if g.is_finite() => out.guidance = Some(g),
                    _ => return Err(bad("expected a finite guidance")),
                },
                Some(("snapback", "on")) => out.snapback = Some(true),
                Some(("snapback", "off")) => out.snapback = Some(false),
                _ => {
                    let want = "expected recommended, steps=N, guidance=G or snapback=on|off";
                    return Err(bad(want));
                }
            }
        }
        Ok(Some(out))
    }
}

/// Without `--image-lora-cache-mib`, variants take device memory over this.
pub(crate) const CACHE_SHARE: u64 = 4;

/// Optional local catalog and byte budgets for loaded variants.
#[derive(Clone, Debug, Default)]
pub struct Options {
    pub directory: Option<PathBuf>,
    pub resident: Option<u64>,
    pub bf16: bool,
    pub disk: Option<PathBuf>,
    pub disk_bytes: u64,
    /// Sampler defaults for requests that render with a LoRA.
    pub defaults: Option<Defaults>,
}

impl Options {
    pub fn configure<'a>(&mut self, given: impl Fn(&str) -> Option<&'a str>) -> Result<(), String> {
        let mib = |key| {
            given(key)
                .map(|s| {
                    s.parse::<u64>()
                        .ok()
                        .and_then(|n| n.checked_mul(1 << 20))
                        .ok_or_else(|| format!("{key} needs a MiB count"))
                })
                .transpose()
        };
        self.directory = given("--image-lora-dir").map(PathBuf::from);
        self.bf16 = match given("--image-lora-dtype") {
            Some("bf16") => true,
            Some("f32") | None => false,
            Some(_) => return Err("--image-lora-dtype needs bf16 or f32".into()),
        };
        self.resident = mib("--image-lora-cache-mib")?;
        self.disk = given("--image-lora-disk").map(PathBuf::from);
        let defaults = given("--image-lora-defaults").map(Defaults::parse);
        self.defaults = defaults.transpose()?.flatten();
        self.disk_bytes = mib("--image-lora-disk-mib")?.unwrap_or(0);
        if self.disk.is_some() != (self.disk_bytes > 0) {
            return Err("use --image-lora-disk with a positive --image-lora-disk-mib".into());
        }
        if self.directory.is_none()
            && (self.disk.is_some()
                || self.resident.is_some()
                || given("--image-lora-dtype").is_some())
        {
            return Err("LoRA caching needs --image-lora-dir".into());
        }
        Ok(())
    }
}
