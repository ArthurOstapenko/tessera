//! Device memory for a job's plans on a discrete card.

use super::warm::{integrators, shaped};
use super::*;
use crate::ideogram::queue::{gib, never_fits};
use crate::ideogram::schedule::{MAX_IMAGE_PIXELS, MIN_IMAGE_SIDE, PIXELS_PER_REF_TOKEN};
use crate::ideogram::step::{COND_BUCKET, text_rows};
use std::cmp::Reverse;
use tessera_engine::ideogram46::{COND_ROWS, IMG_ROWS, euler_program};
use tessera_engine::{DimName, RunError, is_alloc_oom};

#[cfg(test)]
mod room_test;

const TEXT: usize = 0;
const COND: usize = 1;
const ADALN: usize = 2;
const STEP: usize = 3;
/// The first of three integrators.
const EULER: usize = 4;

/// Launch dimensions of each stage.
const DIMS: [&[DimName]; 7] = [
    &[DimName::Rows],
    &[TEXT_ROWS, REF_ROWS],
    &[STEP_ROWS],
    &[COND_ROWS, IMG_ROWS],
    &[IMG_ROWS],
    &[IMG_ROWS],
    &[IMG_ROWS],
];

/// Each launch a job makes, and its VAE models.
#[derive(Debug)]
pub(crate) struct Rows {
    /// Stage, plan variant and its two row counts.
    launches: Vec<(usize, usize, [u64; 2])>,
    vae: Vec<Key>,
}

impl Rows {
    /// Launches for captions of `(text, refs)` tokens at `size`.
    fn new(
        conds: &[(usize, usize)],
        (w, h): (usize, usize),
        steps: usize,
        [early, late, euler]: [bool; 3],
    ) -> Self {
        let p = PIXELS_PER_OUTPUT_TOKEN;
        let img = ((w / p) * (h / p)) as u64;
        let mut launches = vec![(ADALN, 0, [steps.min(STEP_MOST) as u64, 0])];
        if euler {
            launches.extend((EULER..DIMS.len()).map(|s| (s, 0, [img, 0])));
        }
        for &(text, refs) in conds {
            launches.push((TEXT, 0, [text_rows(text) as u64, 0]));
            launches.push((COND, 0, [text as u64, refs.max(1) as u64]));
            let cond = (text + refs).next_multiple_of(COND_BUCKET) as u64;
            for variant in (0..2).filter(|&v| [early, late][v]) {
                launches.push((STEP, variant, [cond, img]));
            }
        }
        // Largest rows first: stages reserve launches in this order.
        launches.sort_unstable_by_key(|&(s, v, [a, b])| (s, Reverse(a + b), v, [a, b]));
        launches.dedup();
        let vae = vec![(Half::Decoder, h / p, w / p)];
        Self { launches, vae }
    }

    /// The launches of `plan`, with each caption's text tokens.
    pub(crate) fn of(plan: &Plan, texts: &[usize], late: usize, euler: bool) -> Self {
        let negative = plan.negative_ids.as_ref().map(|ids| (ids.len(), 0));
        let guided = plan.guidance != 0.0;
        let (mut conds, mut encoders) = (Vec::new(), Vec::new());
        for (&text, grids) in texts.iter().zip(&plan.grids).filter(|_| guided) {
            let mut refs = 0;
            for &(x, y) in grids {
                refs += x * y / PIXELS_PER_REF_TOKEN.pow(2);
                encoders.push((Half::Encoder, y / AE_SCALE_FACTOR, x / AE_SCALE_FACTOR));
            }
            conds.push((text, refs));
        }
        conds.extend(negative);
        // As `denoise` picks each step's plan.
        let (early, steps) = (TURBO_STEPS.saturating_sub(late), plan.steps);
        let late = early < TURBO_STEPS && (steps - 1) * TURBO_STEPS >= early * steps;
        let euler = euler && !(negative.is_some() && guided) && steps > 1;
        let mut rows = Self::new(&conds, plan.size, steps, [early > 0, late, euler]);
        rows.vae.extend(encoders);
        rows
    }

    /// A largest-text request whose largest reference is square.
    fn sample(refs: usize, side: usize) -> Self {
        let conds = [(MAX_TEXT_TOKENS, refs)];
        let mut rows = Self::new(&conds, (side, side), STEP_MOST, [true, false, false]);
        // Square tokens per side, rounded up, as latent cells.
        let one = refs.min(MAX_IMAGE_PIXELS / PIXELS_PER_REF_TOKEN.pow(2));
        let tokens = one.isqrt() + usize::from(one.isqrt().pow(2) < one);
        let cells = tokens * PIXELS_PER_REF_TOKEN / AE_SCALE_FACTOR;
        if refs > 0 {
            rows.vae.push((Half::Encoder, cells, cells));
        }
        rows
    }
}

/// The most AdaLN steps in one launch.
const STEP_MOST: usize = ADALN_CHUNK_STEPS as usize;

/// One stage's bytes at the corners of two row counts.
#[derive(Clone, Copy, Debug, Default)]
struct Fit {
    lo: [u64; 2],
    hi: [u64; 2],
    /// Bytes at each of `corners`.
    bytes: [u64; 4],
    /// Bytes held at load, then old scratch freed growing.
    held: [u64; 2],
}

/// Low corner, high first rows, high second rows, high corner.
fn corners([lo, hi]: [[u64; 2]; 2]) -> [[u64; 2]; 4] {
    [lo, [hi[0], lo[1]], [lo[0], hi[1]], hi]
}

/// Bytes of `model` at the corners of `ends`, variants together.
fn fit_stage(
    model: &mut Model,
    ends: [[u64; 2]; 2],
    variants: usize,
    inputs: &[Vec<Tensor>],
) -> Result<Fit, Error> {
    let [lo, hi] = ends;
    let held = [model.held_bytes(), 0];
    let mut fit = Fit {
        lo,
        hi,
        held,
        ..Fit::default()
    };
    for (at, inputs) in fit.bytes.iter_mut().zip(inputs) {
        let each: Vec<_> = (0..=variants).map(|v| (v, inputs.as_slice())).collect();
        let [bytes, old] = model.bind_bytes(&each)?;
        (*at, fit.held[1]) = (bytes, fit.held[1].max(old));
    }
    Ok(fit)
}

impl Fit {
    /// Corner interpolation plus `slack`, at least the held bytes.
    fn at(&self, rows: [u64; 2], slack: u64) -> u64 {
        let t = |i: usize| {
            let (lo, hi) = (self.lo[i], self.hi[i].max(self.lo[i]));
            (rows[i].clamp(lo, hi) - lo) as f64 / (hi - lo).max(1) as f64
        };
        let lerp = |a: u64, b: u64, t: f64| a as f64 + (b as f64 - a as f64) * t;
        let [low, first, second, high] = self.bytes;
        let near = lerp(low, first, t(0));
        let far = lerp(second, high, t(0));
        let bytes = (near + (far - near) * t(1)).ceil() as u64;
        match bytes > self.held[0] {
            true => bytes + slack,
            false => self.held[0],
        }
    }
}

/// Rows at the power-of-two buckets of the plan cache.
fn bucketed(stage: usize, [a, b]: [u64; 2]) -> [u64; 2] {
    let up = |n: u64, most: usize| n.next_power_of_two().min(most as u64);
    match stage {
        COND => [up(a, MAX_TEXT_TOKENS), up(b, MAX_REF_TOKENS)],
        ADALN => [up(a, STEP_MOST), b],
        _ => [a, b],
    }
}

/// Upper bounds of a job's device bytes, measured at load.
#[derive(Clone, Debug, Default)]
pub(crate) struct Device {
    /// Usable bytes for stages, VAE models and their growth.
    usable: u64,
    /// Device allocations take host memory.
    unified: bool,
    stages: Vec<Fit>,
    /// Decoder, then encoder.
    vae: [Fit; 2],
    /// Rounding the control and scratch arenas may add.
    slack: u64,
}

impl Device {
    /// Predicted device bytes of the stages and VAE at peak.
    pub(crate) fn need(&self, rows: &Rows) -> u64 {
        // Slots grow with rows: the most rows bound every launch.
        let mut rows_of = vec![None; self.stages.len()];
        for &(s, _, at) in &rows.launches {
            let [a, b] = bucketed(s, at);
            let most: &mut [u64; 2] = rows_of[s].get_or_insert([a, b]);
            *most = [most[0].max(a), most[1].max(b)];
        }
        let mut most: Vec<u64> = self.stages.iter().map(|f| f.held[0]).collect();
        for (s, at) in rows_of.into_iter().enumerate() {
            if let Some(at) = at {
                most[s] = most[s].max(self.stages[s].at(at, self.slack));
            }
        }
        let mut old = 0;
        for (fit, &bytes) in self.stages.iter().zip(&most) {
            if bytes > fit.held[0] {
                old = old.max(fit.held[1]);
            }
        }
        let vae = rows.vae.iter().map(|&k| self.model(k)).max();
        most.iter().sum::<u64>() + old.max(vae.unwrap_or(0))
    }

    /// Predicted bytes of the VAE model for `key`.
    fn model(&self, (half, h, w): Key) -> u64 {
        self.vae[half as usize].at([(h * w) as u64, 0], self.slack)
    }

    /// Refuses `rows` past usable bytes. Else unified host growth.
    pub(crate) fn admit(&self, rows: &Rows) -> Result<u64, Error> {
        let need = self.need(rows);
        if need > self.usable {
            return Err(too_big(need, self.usable));
        }
        let held: u64 = self.stages.iter().map(|f| f.held[0]).sum();
        Ok(if self.unified { need - held } else { 0 })
    }

    /// The largest request that fits, as one line.
    fn line(&self, largest: usize) -> String {
        let fits = |refs, side| self.need(&Rows::sample(refs, side)) <= self.usable;
        let usable = gib(self.usable);
        let text = format!("{MAX_TEXT_TOKENS} text tokens");
        if fits(0, largest) {
            let refs = most(MAX_REF_TOKENS, |r| fits(r, largest));
            return format!(
                "ideogram-4.6 fits {largest}x{largest} images with {text} and up to {refs} \
                 reference tokens ({usable} of device memory usable)"
            );
        }
        let p = PIXELS_PER_OUTPUT_TOKEN;
        let side = most(largest / p, |s| fits(0, s * p)) * p;
        format!(
            "ideogram-4.6 does not fit {largest}x{largest} images with {text}, \
             {side}x{side} fits ({usable} of device memory usable)"
        )
    }
}

/// The largest `n` up to `top` that `fits`, else zero.
fn most(top: usize, fits: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0, top + 1);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        match fits(mid) {
            true => lo = mid,
            false => hi = mid,
        }
    }
    lo
}

fn too_big(need: u64, usable: u64) -> Error {
    let (need, usable) = (gib(need), gib(usable));
    never_fits(format!(
        "the request needs {need} of device memory, but at most {usable} is usable"
    ))
}

/// Whether `e` is a device allocation the check let through.
fn escaped(e: &Error) -> bool {
    let budget = matches!(
        e.downcast_ref::<tessera_engine::Error>(),
        Some(tessera_engine::Error::Run(RunError::OverBudget { .. }))
    );
    budget || is_alloc_oom(e)
}

/// The 400 past `usable`, else a 429 to retry.
fn refuse(short: u64, total: u64, usable: u64, ahead: Duration) -> Error {
    if total > usable {
        return too_big(total, usable);
    }
    let msg = format!(
        "insufficient device memory for this image: {} short",
        gib(short)
    );
    Refused::new(429, "rate_limit_exceeded", msg)
        .after(ahead)
        .into()
}

/// A step that frees memory, given the bytes still short.
type Free<S> = fn(&mut S, u64) -> Result<(), Error>;

/// Frees memory in `steps` order while `room` reads a shortfall.
fn settle<S>(
    s: &mut S,
    room: impl Fn(&mut S) -> Result<[u64; 2], Error>,
    steps: [Free<S>; 3],
    (usable, ahead): (u64, Duration),
) -> Result<(), Error> {
    let [mut short, mut total] = room(s)?;
    for step in steps {
        if short == 0 {
            return Ok(());
        }
        step(s, short)?;
        [short, total] = room(s)?;
    }
    match short {
        0 => Ok(()),
        short => Err(refuse(short, total, usable, ahead)),
    }
}

/// A stage's bytes now, after its launches, most old scratch.
#[derive(Default)]
struct Measured {
    held: u64,
    after: u64,
    old: u64,
    /// Each launch's plan variant and shape-only inputs.
    launches: Vec<(usize, Vec<Tensor>)>,
}

impl Ideogram46 {
    fn stage(&mut self, s: usize) -> Option<&mut Model> {
        match s {
            TEXT => self.text_encoder.as_mut(),
            COND => self.cond_model.as_mut(),
            ADALN => self.adaln_model.as_mut(),
            STEP => self.step_model.as_mut(),
            _ => self.integration.as_mut().map(|m| &mut m[s - EULER]),
        }
    }

    /// Shape-only inputs of stage `s` at `rows`.
    fn inputs(&self, s: usize, rows: [u64; 2]) -> Result<Vec<Tensor>, Error> {
        let dit = &self.weights.dit;
        let euler = || euler_program(self.rules.max_img as u64);
        let sizes: Vec<_> = DIMS[s].iter().copied().zip(rows).collect();
        match s {
            TEXT => shaped(&self.weights.text.graph, &sizes),
            COND => shaped(&dit.cond.graph, &sizes),
            ADALN => shaped(&dit.adaln.graph, &sizes),
            STEP => shaped(&dit.step.graph, &sizes),
            EULER => shaped(&euler()[0], &sizes),
            _ => shaped(&euler()[1], &sizes),
        }
    }

    /// Opens the device Euler models, as `denoise` would.
    fn open_euler(&mut self) -> Result<(), Error> {
        if self.integration.is_none() {
            let max = self.rules.max_img as u64;
            self.integration = Some(integrators(max, &self.settings, false)?);
        }
        Ok(())
    }

    /// Each stage's bytes now and after all its launches.
    fn measure(&mut self, rows: &Rows) -> Result<Vec<Measured>, Error> {
        if rows.launches.iter().any(|l| l.0 >= EULER) {
            self.open_euler()?;
        }
        let mut all = Vec::with_capacity(DIMS.len());
        for s in 0..DIMS.len() {
            let mut launches = Vec::new();
            for &(_, variant, at) in rows.launches.iter().filter(|l| l.0 == s) {
                launches.push((variant, self.inputs(s, at)?));
            }
            let Some(model) = self.stage(s).filter(|_| !launches.is_empty()) else {
                all.push(Measured::default());
                continue;
            };
            let each: Vec<_> = launches.iter().map(|(v, i)| (*v, i.as_slice())).collect();
            let (held, [after, old]) = (model.held_bytes(), model.bind_bytes(&each)?);
            all.push(Measured {
                held,
                after: after.max(held),
                old,
                launches,
            });
        }
        Ok(all)
    }

    /// Bytes the job is short of, then its footprint.
    fn shortfall(&mut self, rows: &Rows, device: &Device) -> Result<[u64; 2], Error> {
        let (mut after, mut grow, mut old) = (0, 0, 0);
        for m in self.measure(rows)? {
            (after, grow) = (after + m.after, grow + m.after - m.held);
            if m.after > m.held {
                old = old.max(m.old);
            }
        }
        let vae = |all: bool| {
            let keys = rows.vae.iter().filter(|&&k| all || !self.vae.cached(k));
            keys.map(|&k| device.model(k)).max().unwrap_or(0)
        };
        let (need, free) = (grow + old.max(vae(false)), self.free());
        self.planned = Some([need, free]);
        Ok([need.saturating_sub(free), after + old.max(vae(true))])
    }

    /// Bytes a job may still take, on device or host.
    fn free(&self) -> u64 {
        match sizer::free(&self.settings).filter(|_| !self.vae.shared()) {
            Some(device) => device.saturating_sub(self.vae_reserve),
            None => self.job_room(),
        }
    }

    /// Host bytes the running job may take beside queued jobs.
    pub(super) fn job_room(&self) -> u64 {
        let kept = self.host_reserve.saturating_add(self.queue.held());
        sizer::host_headroom().saturating_sub(kept)
    }

    /// Tells admission what the caches, variants and scratch hold.
    pub(super) fn publish(&mut self) {
        let cached = self.evictable().saturating_add(self.grown());
        self.queue.cache(cached);
        self.post();
    }

    /// Bytes of unified stage scratch grown since load.
    fn grown(&mut self) -> u64 {
        let Some(device) = self.rules.device.clone().filter(|d| d.unified) else {
            return 0;
        };
        let mut grown = 0u64;
        for (s, fit) in device.stages.iter().enumerate() {
            if let Some(model) = self.stage(s) {
                grown = grown.saturating_add(model.held_bytes().saturating_sub(fit.held[0]));
            }
        }
        grown
    }

    /// Frees every stage's scratch. Plans rebind at their own size.
    fn drop_stages(&mut self) -> Result<(), Error> {
        for s in 0..DIMS.len() {
            if let Some(model) = self.stage(s) {
                model.drop_scratch()?;
            }
        }
        Ok(())
    }

    /// Grows stage plans for the job, else refuses it.
    pub(super) fn fit_device(&mut self, plan: &Plan, ids: &[Vec<u32>]) -> Result<(), Error> {
        let Some(device) = self.rules.device.clone() else {
            return Ok(());
        };
        let texts: Vec<usize> = ids.iter().map(Vec::len).collect();
        let euler = self.opts.device_euler && self.hook.is_none();
        let rows = Rows::of(plan, &texts, self.late, euler);
        let steps: [Free<Self>; 3] = [
            |p, short| {
                p.vae.shed(short, true);
                Ok(())
            },
            |p, short| {
                p.variants.trim(p.variants.held().saturating_sub(short));
                Ok(())
            },
            |p, _| p.drop_stages(),
        ];
        let limits = (device.usable, self.queue.ahead());
        // Relief sheds this job's VAE models last.
        self.vae.touch(&rows.vae);
        settle(self, |p| p.shortfall(&rows, &device), steps, limits)?;
        // Grow the stages now: VAE models open later.
        for (s, m) in self.measure(&rows)?.into_iter().enumerate() {
            let Some(model) = self.stage(s).filter(|_| m.after > m.held) else {
                continue;
            };
            for (variant, inputs) in &m.launches {
                model.use_variant(*variant);
                model.plan_for(inputs)?;
            }
            model.use_variant(0);
        }
        Ok(())
    }

    /// Measures stage bytes at load and notes the largest request.
    pub(super) fn size_device(&mut self, progress: &Progress) -> Result<(), Error> {
        if self.offload || sizer::counting() {
            return Ok(());
        }
        let (stages, vae) = self.stage_fits()?;
        let held: u64 = stages.iter().map(|f| f.held[0]).sum();
        let device = Device {
            usable: self.free() + self.vae.bytes() + held,
            unified: self.unified(),
            stages,
            vae,
            slack: 2 * sizer::SCRATCH_ROUNDING as u64,
        };
        progress.note(&device.line(self.opts.largest));
        self.rules.device = Some(Arc::new(device));
        Ok(())
    }

    /// Each stage's and VAE model's corner fits.
    fn stage_fits(&mut self) -> Result<(Vec<Fit>, [Fit; 2]), Error> {
        let (img, cond) = (self.rules.max_img as u64, MAX_TEXT_TOKENS + MAX_REF_TOKENS);
        let side = MIN_IMAGE_SIDE / PIXELS_PER_OUTPUT_TOKEN;
        let small = img.min((side * side) as u64);
        let (text, refs) = (MAX_TEXT_TOKENS as u64, MAX_REF_TOKENS as u64);
        let cond = cond.next_multiple_of(COND_BUCKET) as u64;
        let euler = [[small, 0], [img, 0]];
        let ends = [
            [[text_rows(1) as u64, 0], [text, 0]],
            [[1, 1], [text, refs]],
            [[1, 0], [STEP_MOST as u64, 0]],
            [[COND_BUCKET as u64, small], [cond, img]],
            euler,
            euler,
            euler,
        ];
        if self.opts.device_euler && self.hook.is_none() {
            self.open_euler()?;
        }
        let mut stages = Vec::with_capacity(ends.len());
        for (s, ends) in ends.into_iter().enumerate() {
            let at = corners(ends).map(|at| self.inputs(s, at));
            let inputs = at.into_iter().collect::<Result<Vec<_>, _>>()?;
            let variants = usize::from(s == STEP && self.late > 0);
            stages.push(match self.stage(s) {
                Some(model) => fit_stage(model, ends, variants, &inputs)?,
                None => Fit::default(),
            });
        }
        let [encoder, decoder] = self.vae_most();
        let mut vae = [Fit::default(); 2];
        let least = [PIXELS_PER_OUTPUT_TOKEN, AE_SCALE_FACTOR].map(|p| MIN_IMAGE_SIDE / p);
        for (half, lo, hi) in [
            (Half::Decoder, least[0], decoder.1),
            (Half::Encoder, least[1], encoder.1),
        ] {
            let fit = &mut vae[half as usize];
            (fit.lo, fit.hi) = ([(lo * lo) as u64, 0], [(hi * hi) as u64, 0]);
            let mut bytes = [0; 2];
            for (at, side) in bytes.iter_mut().zip([lo, hi]) {
                let graph = self.vae_graph((half, side, side))?;
                let inputs = shaped(&graph, &[])?;
                // Counting runners lower the model without allocating.
                let _sizing = sizer::sizing();
                let mut model = self.plan_vae(graph)?;
                *at = model.bind_bytes(&[(0, &inputs[..])])?[0];
            }
            fit.bytes = [bytes[0], bytes[1], bytes[0], bytes[1]];
        }
        Ok((stages, vae))
    }

    /// Maps a device allocation failure to a 429, loudly.
    pub(super) fn spent(&mut self, e: Error) -> Error {
        if !escaped(&e) {
            return e;
        }
        let planned = match self.planned.take() {
            Some([need, free]) => format!("planned to grow {} with {} free", gib(need), gib(free)),
            None => "before its device check".into(),
        };
        let note = format!("WARNING: an image job ran out of device memory, {planned}: {e}");
        Progress::default().note(&note);
        self.vae.clear();
        self.variants.trim(0);
        (self.text_cache, self.encoded_refs) = Default::default();
        if let Err(kept) = self.drop_stages() {
            Progress::default().note(&format!("WARNING: stage scratch stays: {kept}"));
        }
        let msg = "insufficient device memory for this image";
        Refused::new(429, "rate_limit_exceeded", msg)
            .after(self.queue.ahead())
            .into()
    }
}
