//! Image and latent sampling from the same denoiser.

use super::*;
use crate::ideogram::Extras;
use crate::ideogram::request::model_plan;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_engine::codec::resize_bicubic;

/// Shape of the packed model latents, checked before allocating.
fn latent_shape(plan: &Plan, req: &ImageRequest) -> Result<[usize; 3], Error> {
    let batch = (req.batch.len() + 1)
        .checked_mul(req.n.max(1))
        .ok_or("too many samples")?;
    let p = PIXELS_PER_OUTPUT_TOKEN;
    let rows = (plan.size.0 / p) * (plan.size.1 / p);
    let channels = IN_CHANNELS as usize;
    let bytes = batch.checked_mul(rows * channels * size_of::<f32>());
    if bytes.is_none_or(|b| b > isize::MAX as usize) {
        let why = "latent batch exceeds the address space";
        return Err(api::Refused(why.into(), "n").into());
    }
    Ok([batch, rows, channels])
}

/// The guidance and LoRA scales `plan` samples with.
fn in_effect(plan: &Plan) -> String {
    let mut values = format!("`guidance` {}", plan.guidance);
    if let Some(selection) = &plan.selection {
        let scales: Vec<String> = (selection.choices.iter())
            .map(|c| format!("{} {}", c.name, c.scale))
            .collect();
        values.push_str(&format!(" and LoRA scales {}", scales.join(", ")));
    }
    values
}

fn checked_latents(t: &Tensor, shape: [usize; 3]) -> Result<&[f32], Error> {
    let len = shape.into_iter().try_fold(1usize, usize::checked_mul);
    if shape[0] == 0
        || t.shape != shape
        || t.view().shape() != shape
        || len != Some(t.len())
        || !t.filled()
        || t.floats().is_err()
    {
        let why = format!("expected F32 latents with shape {shape:?}");
        return Err(api::Refused(why, "latents").into());
    }
    let values = t.floats()?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(api::Refused("latents must be finite".into(), "latents").into());
    }
    Ok(values)
}

/// One picture, and what the answer says about it.
#[derive(Clone)]
pub(super) struct Drawn {
    image: Image,
    render: RenderInfo,
    /// The caption the model read, when Magic Prompt wrote one.
    caption: Option<String>,
    /// The text-to-image brief the caption came from.
    brief: Option<String>,
}

impl From<Drawn> for Painted {
    fn from(drawn: Drawn) -> Self {
        let mut info = serde_json::Map::new();
        info.insert("seed".into(), drawn.render.seed.into());
        info.insert("render".into(), serde_json::json!(drawn.render));
        if let Some(caption) = drawn.caption {
            info.insert("revised_prompt".into(), caption.into());
        }
        if let Some(brief) = drawn.brief {
            info.insert("brief".into(), brief.into());
        }
        let image = drawn.image;
        Self { image, info }
    }
}

impl Ideogram46 {
    /// Generates pictures using optional packed F32 noise [batch, rows, 128].
    pub fn generate_images(
        &mut self,
        req: &ImageRequest,
        initial: Option<&Tensor>,
    ) -> Result<Vec<Painted>, Error> {
        let (mut job, _) = self.sample_inputs(req, initial, true)?;
        self.run_job(
            &mut job,
            initial.map(Tensor::floats).transpose()?,
            None,
            None,
        )
    }

    /// Final F32 latents [batch, rows, 128], in prompt order.
    pub fn generate_latents(
        &mut self,
        req: &ImageRequest,
        initial: Option<&Tensor>,
    ) -> Result<Tensor, Error> {
        let (mut job, shape) = self.sample_inputs(req, initial, false)?;
        let mut out = Vec::new();
        out.try_reserve_exact(shape.iter().product())?;
        self.run_job(
            &mut job,
            initial.map(Tensor::floats).transpose()?,
            Some(&mut out),
            None,
        )?;
        Ok(Tensor::f32(shape.to_vec(), out))
    }

    /// Decodes packed F32 latents before resizing or Snapback.
    pub fn decode_latents(
        &mut self,
        latents: &Tensor,
        size: (usize, usize),
    ) -> Result<Vec<Image>, Error> {
        let off = Extras {
            magic_prompt: Some(false),
            ..Default::default()
        };
        let req = ImageRequest {
            size: Some(size),
            extras: off.into_extras(None)?,
            ..Default::default()
        };
        let plan = model_plan(&req, &self.rules, true)?;
        let p = PIXELS_PER_OUTPUT_TOKEN;
        let grid = (plan.size.1 / p, plan.size.0 / p);
        let rows = grid.0 * grid.1;
        let channels = IN_CHANNELS as usize;
        let Some(&n) = latents.shape.first() else {
            let why = format!("expected F32 latents with shape [n, {rows}, {channels}]");
            return Err(api::Refused(why, "latents").into());
        };
        let values = checked_latents(latents, [n, rows, channels])?;
        let decoded = self.decode_batch(values, grid, n);
        if self.offload {
            self.vae.clear_half(Half::Decoder);
        }
        decoded
    }

    fn decode_batch(&mut self, values: &[f32], grid: Grid, n: usize) -> Result<Vec<Image>, Error> {
        let mut images = Vec::new();
        images.try_reserve_exact(n)?;
        for z in values.chunks_exact(values.len() / n) {
            let rgb = self.vae_decode(grid, z)?;
            crate::ideogram::safety::screen_image(
                &self.opts.hive,
                ("output image", "output"),
                &rgb,
            )?;
            images.push(crate::ideogram::step::rgb_image_to_rgba(&rgb));
        }
        Ok(images)
    }

    fn sample_inputs(
        &self,
        req: &ImageRequest,
        initial: Option<&Tensor>,
        render: bool,
    ) -> Result<(Job, [usize; 3]), Error> {
        let mut plan = model_plan(req, &self.rules, render)?;
        if !render {
            plan.restores.fill(false);
        }
        let shape = latent_shape(&plan, req)?;
        if let Some(z) = initial {
            checked_latents(z, shape)?;
        }
        let job = Job::prepare(req, plan, &self.opts.hive, &self.opts.magic_mode)?;
        Ok((job, shape))
    }

    pub(super) fn expand_job(&mut self, job: &mut Job) -> Result<Vec<Rewrite>, Error> {
        let result = self.expand_parts(job);
        if self.offload
            && !self.keep_magic
            && matches!(self.opts.magic_mode, MagicMode::Local | MagicMode::Auto)
        {
            self.magic.set(None);
        }
        result
    }

    fn expand_parts(&mut self, job: &mut Job) -> Result<Vec<Rewrite>, Error> {
        let plan = &job.plan;
        let mut done = Vec::with_capacity(job.pieces.len());
        let slots = match self.opts.magic_mode {
            MagicMode::Auto | MagicMode::Local => self.opts.magic_slots,
            _ => 1,
        };
        for (index, pieces) in job.pieces.chunks_mut(slots).enumerate() {
            self.wanted()?;
            done.extend(self.expand(
                plan,
                pieces,
                (job.seed.wrapping_add((index * slots * job.n) as u64), job.n),
            )?);
            for piece in pieces {
                piece.magic = Default::default();
            }
        }
        Ok(done)
    }

    /// Makes `job.n` images for each prompt, as its plan checked.
    pub(super) fn run_job(
        &mut self,
        job: &mut Job,
        initial: Option<&[f32]>,
        latent_output: Option<&mut Vec<f32>>,
        ticket: Option<&Ticket>,
    ) -> Result<Vec<Painted>, Error> {
        if let Some(selected) = job.plan.selection.take() {
            let (mut output, receipt) = self.adapt(&selected, false, |p| {
                p.render(job, initial, latent_output, ticket)
            })?;
            for picture in &mut output {
                picture.render.adapters = Some(receipt.clone());
            }
            return Ok(output.into_iter().map(Painted::from).collect());
        }
        let result = self.render(job, initial, latent_output, ticket);
        if self.offload {
            self.drop_dit();
            self.vae.clear();
        }
        Ok(result?.into_iter().map(Painted::from).collect())
    }

    fn render(
        &mut self,
        job: &mut Job,
        initial: Option<&[f32]>,
        mut latent_output: Option<&mut Vec<f32>>,
        ticket: Option<&Ticket>,
    ) -> Result<Vec<Drawn>, Error> {
        let start = Instant::now();
        let (expansions, magic_time, outside) = match job.expanded.take() {
            Some((done, elapsed)) => (done, elapsed, elapsed),
            None => {
                let done = self.expand_job(job)?;
                let took = if job.plan.use_magic {
                    start.elapsed()
                } else {
                    Duration::ZERO
                };
                (done, took, Duration::ZERO)
            }
        };
        self.wanted()?;
        let plan = &job.plan;
        let mut captions = Vec::with_capacity(job.pieces.len());
        for (k, (piece, exp)) in job.pieces.iter().zip(&expansions).enumerate() {
            if let Rewrite::Skipped(why) = exp {
                Progress::default().note(&format!("magic prompt skipped prompt[{k}]: {why}"));
            }
            let caption = exp.expansion();
            let text = caption.map_or(piece.prompt.as_str(), |e| e.caption.as_str());
            captions.push((text, !piece.refs.is_empty(), caption.is_some()));
        }
        let written: Vec<_> = captions.iter().map(|&(c, _, magic)| (c, magic)).collect();
        self.verify_captions(&written, plan.verify)?;
        let ids = match job.tokens.take() {
            Some(ids) => ids,
            None => {
                let ids = caption_ids(&self.rules.tokenizer, &captions)?;
                if let Some(t) = ticket {
                    t.expanded();
                    update_work(t, job, &ids);
                }
                ids
            }
        };
        self.fit_device(plan, &ids)?;
        let ((w, h), (gw, gh)) = (plan.out(), plan.size);
        let upscale = plan
            .exact_out
            .map(|_| ((w * h) as f64 / (gw * gh) as f64).sqrt());
        if plan.fitted && latent_output.is_none() {
            let most = self.opts.largest;
            let note = format!(
                "edit generates {gw}x{gh} under --image-size {most}, then upscales to {w}x{h}"
            );
            Progress::default().note(&note);
        }
        let n = job.n;
        // Guidance and LoRA scales overflow: refuse what the request set.
        let guided = |e: Error| {
            if !e.is::<NonFinite>() {
                return e;
            }
            let why = format!("{e} at {}", in_effect(plan));
            match plan.overflow {
                Some(field) => api::Refused(why, field).into(),
                None => why.into(),
            }
        };
        let mut painted = Vec::new();
        if latent_output.is_none() {
            painted.try_reserve_exact(n * job.pieces.len())?;
        }
        for (k, (piece, exp)) in job.pieces.iter().zip(&expansions).enumerate() {
            let seed = job.seed.wrapping_add((k * n) as u64);
            let mut d = self.condition_prompt(plan, piece, &ids[k], seed)?;
            let shows = job.show.clone().filter(|_| plan.partials > 0);
            d.partial = shows.map(|show| Partials {
                show,
                at: partial_steps(plan.steps, plan.partials),
                first: k * n,
                out: plan.out(),
            });
            let euler = self.euler(&d);
            let stride = d.grid.0 * d.grid.1 * IN_CHANNELS as usize * n;
            let input = initial.map(|all| &all[k * stride..(k + 1) * stride]);
            if let Some(out) = latent_output.as_deref_mut() {
                let start = out.len();
                for sample in 0..n {
                    let z = self.denoise(&d, sample, input, ticket).map_err(guided)?;
                    out.extend_from_slice(z.floats()?);
                }
                if self.offload {
                    self.drop_dit();
                }
                if self.opts.hive.visual.is_some() {
                    for z in out[start..].chunks_exact(stride / n) {
                        let rgb = self.vae_decode(d.grid, z)?;
                        crate::ideogram::safety::screen_image(
                            &self.opts.hive,
                            ("output image", "output"),
                            &rgb,
                        )?;
                    }
                    if self.offload {
                        self.vae.clear_half(Half::Decoder);
                    }
                }
                continue;
            }
            let picture = |index: usize, image: Image| Drawn {
                image,
                render: RenderInfo {
                    seed: seed.wrapping_add(index as u64),
                    generator: if initial.is_some() {
                        "provided"
                    } else {
                        "xorshift64-box-muller-v2"
                    },
                    generated: plan.size,
                    output: plan.out(),
                    upscale,
                    adapters: None,
                    references: plan.grids[k].clone(),
                    text_tokens: ids[k].len(),
                    snapback: plan.restores[k],
                    magic_prompt: exp.status(),
                    device_euler: euler,
                    mask: job.finish.mask_use(),
                },
                caption: exp.expansion().map(|e| e.caption.clone()),
                brief: exp.expansion().and_then(|e| e.brief.clone()),
            };
            let early = job.show.as_deref().filter(|s| s.early);
            let made = AtomicUsize::new(0);
            let drawn = self.paint(&d, (input, n), ticket, |rgb| {
                let image = job.finish.finish(k, piece, rgb)?;
                let index = made.fetch_add(1, Ordering::Relaxed);
                let painted = picture(index, image);
                if let Some(show) = early {
                    let of = k * n + index;
                    show.send(Shown::Final {
                        of,
                        painted: Box::new(painted.clone().into()),
                    });
                }
                Ok(painted)
            });
            painted.extend(drawn.map_err(guided)?);
        }
        if let Some(ticket) = ticket {
            ticket.ran(start.elapsed() + outside, magic_time);
        }
        Ok(painted)
    }

    /// Conditions both guidance passes for one prompt.
    fn condition_prompt(
        &mut self,
        plan: &Plan,
        piece: &Piece,
        token_ids: &[u32],
        seed: u64,
    ) -> Result<Denoise, Error> {
        let (gen_w, gen_h) = plan.size;
        let grid_h = gen_h / PIXELS_PER_OUTPUT_TOKEN;
        let grid_w = gen_w / PIXELS_PER_OUTPUT_TOKEN;
        let negative_ids = plan.negative_ids.as_deref();
        let (token_ids, negative_ids, ref_latents, ref_grids) = if plan.guidance == 0.0 {
            let ids = negative_ids.ok_or("zero guidance needs the negative prompt")?;
            (ids, None, Vec::new(), Vec::new())
        } else {
            let (latents, grids) = self.encode_references(&piece.refs)?;
            (token_ids, negative_ids, latents, grids)
        };
        let num_text = token_ids.len();
        let num_ref: usize = ref_grids.iter().map(|&(h, w)| h * w).sum();
        let refs = (ref_latents, num_ref);
        let grid = (grid_h, grid_w);
        let (cond, uncond) = if self.offload {
            let (c, u) = self.condition_pair(token_ids, negative_ids, refs)?;
            (
                inputs(c, num_text, &ref_grids, grid),
                negative_ids
                    .zip(u)
                    .map(|(ids, u)| inputs(u, ids.len(), &[], grid)),
            )
        } else {
            // The positive reference projection must remain the last launch.
            let u = negative_ids
                .map(|ids| self.text_cond(ids, grid))
                .transpose()?;
            let c = if ref_grids.is_empty() {
                self.text_cond(token_ids, grid)?
            } else {
                let te = self
                    .text_encoder
                    .as_mut()
                    .ok_or("ideogram: no text encoder")?;
                let inputs = text_inputs(token_ids);
                te.launch(&inputs.each_ref().map(Input::Host))?;
                let text = te.handoff(0, num_text)?;
                let cond = self.cond_model.as_mut().ok_or("ideogram: no transformer")?;
                Rc::new(StepConds::project(
                    cond,
                    (&text, num_text),
                    refs,
                    self.hidden,
                    &ref_grids,
                    grid,
                )?)
            };
            (c, u)
        };
        Ok(Denoise {
            cond,
            uncond,
            sched: plan.sched.clone(),
            work: plan.work(num_text, num_ref) / plan.steps as f64,
            steps: plan.steps,
            guidance: plan.guidance,
            seed,
            grid: (grid_h, grid_w),
            partial: None,
        })
    }

    pub(super) fn drop_dit(&mut self) {
        self.integration = None;
        self.cond_model = None;
        self.adaln_model = None;
        self.step_model = None;
    }

    /// Denoises and decodes each sample in order.
    fn paint<U: Send>(
        &mut self,
        denoise: &Denoise,
        (input, n): (Option<&[f32]>, usize),
        ticket: Option<&Ticket>,
        finish: impl Fn(RgbImage) -> Result<U, Error> + Sync,
    ) -> Result<Vec<U>, Error> {
        let (grid_h, grid_w) = denoise.grid;
        let images = if self.offload {
            let mut latents = Vec::with_capacity(n);
            for sample_i in 0..n {
                latents.push(self.denoise(denoise, sample_i, input, ticket)?);
            }
            self.drop_dit();
            let decode = |z: Tensor| {
                self.wanted()?;
                self.vae_decode((grid_h, grid_w), z.floats()?)
            };
            pipelined(latents, decode, finish)?
        } else {
            let make = |sample_i| {
                let z = self.denoise(denoise, sample_i, input, ticket)?;
                self.wanted()?;
                self.vae_decode((grid_h, grid_w), z.floats()?)
            };
            pipelined(0..n, make, finish)?
        };
        if self.offload {
            self.vae.clear_half(Half::Decoder);
        }
        Ok(images)
    }
}

type Grid = (usize, usize);

fn inputs(projected: Projected, text: usize, refs: &[Grid], grid: Grid) -> Rc<StepConds> {
    let (bucket, pad, cond, indicator) = projected;
    let meta = pack_step_meta(pad, text, refs, bucket, grid.0, grid.1);
    Rc::new(StepConds::new(cond, indicator, meta))
}

struct CachedText {
    ids: Vec<u32>,
    grid: Grid,
    value: Rc<StepConds>,
    bytes: usize,
}

/// Each open model owns its cache and adapters.
#[derive(Default)]
pub(super) struct TextCache {
    entries: std::collections::VecDeque<CachedText>,
    pub(super) bytes: usize,
}

impl Ideogram46 {
    fn text_cond(&mut self, ids: &[u32], grid: Grid) -> Result<Rc<StepConds>, Error> {
        let cache = &mut self.text_cache;
        if let Some(at) = cache
            .entries
            .iter()
            .position(|v| v.grid == grid && v.ids == ids)
        {
            let hit = cache.entries.remove(at).expect("matching entry");
            let value = Rc::clone(&hit.value);
            cache.entries.push_back(hit);
            return Ok(value);
        }
        let p = self.condition(ids, (Vec::new(), 0))?;
        let bytes = p.2.bytes().len()
            + p.3.bytes().len()
            + ((p.0 + grid.0 * grid.1) * 5 + ids.len()) * size_of::<u32>();
        let value = inputs(p, ids.len(), &[], grid);
        let budget = self.opts.text_cache_bytes;
        let spare = self.spare();
        let cache = &mut self.text_cache;
        if bytes <= budget && bytes as u64 <= spare {
            while cache.bytes > budget - bytes {
                cache.bytes -= cache.entries.pop_front().expect("nonempty cache").bytes;
            }
            cache.entries.push_back(CachedText {
                ids: ids.to_vec(),
                grid,
                value: Rc::clone(&value),
                bytes,
            });
            cache.bytes += bytes;
        }
        Ok(value)
    }
}

impl Ideogram46 {
    /// Whether `d` integrates on the device.
    fn euler(&self, d: &Denoise) -> bool {
        self.opts.device_euler && self.hook.is_none() && d.uncond.is_none() && d.steps > 1
    }

    /// Denoises sample `sample_i` of one prompt from its seeded noise.
    pub(super) fn denoise(
        &mut self,
        d: &Denoise,
        sample_i: usize,
        initial: Option<&[f32]>,
        ticket: Option<&Ticket>,
    ) -> Result<Tensor, Error> {
        let (grid_h, grid_w) = d.grid;
        let img_rows = grid_h * grid_w;
        let (steps, sched) = (d.steps, &d.sched);
        let chunk = ADALN_CHUNK_STEPS as usize;
        let (hidden, layers) = (self.hidden, self.layers);
        let width = img_rows * IN_CHANNELS as usize;
        let values = match initial {
            Some(batch) => batch[sample_i * width..(sample_i + 1) * width].to_vec(),
            None => noise(d.seed.wrapping_add(sample_i as u64), width),
        };
        let mut z = Tensor::f32(vec![img_rows, IN_CHANNELS as usize], values);
        let mut moved: Option<f32> = None;
        let mut mods = None;
        let on_device = self.euler(d);
        if on_device && self.integration.is_none() {
            self.integration = Some(super::warm::integrators(
                self.rules.max_img as u64,
                &self.settings,
                false,
            )?);
        }
        let mut held = d.cond.held(self.cond_model.as_ref())?;
        for idx in 0..steps {
            self.wanted()?;
            let first = idx / chunk * chunk;
            if first == idx {
                let ts: Vec<_> = (first..first.saturating_add(chunk).min(steps))
                    .map(|k| sched.at(k, steps))
                    .collect();
                let model = self.adaln_model.as_mut().expect("adaln model");
                let cache = self.mods.get(model, &ts, hidden, layers)?;
                mods = Some((ts, cache));
            }
            let (times, cache) = mods.as_ref().expect("the current chunk");
            let scheduled = times[idx - first];
            let t_curr = moved.take().unwrap_or(scheduled);
            let mut step_ctx = Step {
                index: idx,
                steps,
                sigma: t_curr,
                end: sched.at(steps, steps),
                next: sched.at(idx + 1, steps),
                grid: [grid_h, grid_w],
                channels: IN_CHANNELS as usize,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.before(&step_ctx, z.view_mut().as_f32_mut()?)?;
                finite(z.floats()?, "before hook")?;
            }
            let single;
            let mod_all = if t_curr.to_bits() == scheduled.to_bits() {
                Input::Resident(&cache[idx - first])
            } else {
                let model = self.adaln_model.as_mut().expect("adaln model");
                single = compute_adaln_mods(model, &[t_curr], hidden, layers)?;
                Input::Host(&single[0])
            };
            let early = TURBO_STEPS.saturating_sub(self.late);
            let late = early < TURBO_STEPS
                && (idx as u128) * TURBO_STEPS as u128 >= early as u128 * steps as u128;
            let step_m = self.step_model.as_mut().expect("step model");
            step_m.use_variant(usize::from(late));
            if on_device {
                let buffers = self.integration.as_mut().expect("opened Euler models");
                let [scale, a, b] = buffers;
                let (read, write) = if idx % 2 == 0 { (a, b) } else { (b, a) };
                let prior = if idx == 0 {
                    None
                } else {
                    Some(read.handoff(0, img_rows)?)
                };
                let current = prior.as_ref().map_or(Input::Host(&z), Input::Handoff);
                let inputs =
                    crate::ideogram::step::step_inputs(&d.cond, current, mod_all, held.as_ref())?;
                step_m.launch(&inputs)?;
                let velocity = step_m.handoff(0, img_rows)?;
                let dt = Tensor::f32(
                    vec![step_ctx.channels],
                    vec![step_ctx.next - t_curr; step_ctx.channels],
                );
                scale.launch(&[Input::Handoff(&velocity), Input::Host(&dt)])?;
                let delta = scale.handoff(0, img_rows)?;
                write.launch(&[current, Input::Handoff(&delta)])?;
                if idx + 1 == steps {
                    z = write.handoff(0, img_rows)?.to_host()?;
                    finite(z.floats()?, "device Euler integration")?;
                }
                let shown = d.partial.as_ref().and_then(|p| p.index(idx));
                if let Some(index) = shown {
                    let z = write.handoff(0, img_rows)?.to_host()?;
                    let v = velocity.to_host()?;
                    let next = step_ctx.next;
                    drop(held);
                    self.show_partial(d, (sample_i, index), (z.floats()?, v.floats()?), next)?;
                    held = d.cond.held(self.cond_model.as_ref())?;
                }
                if let Some(t) = ticket {
                    t.completed(d.work);
                }
                continue;
            }
            let pos_v = run_step(step_m, &d.cond, &z, mod_all, held.as_ref())?;
            let mut v = match &d.uncond {
                Some(uncond) => {
                    let mut base = run_step(step_m, uncond, &z, mod_all, None)?;
                    for (b, p) in base
                        .view_mut()
                        .as_f32_mut()?
                        .iter_mut()
                        .zip(pos_v.floats()?)
                    {
                        *b += d.guidance * (p - *b);
                    }
                    base
                }
                None => pos_v,
            };
            if let Some(h) = self.hook.as_deref_mut() {
                h.after(
                    &mut step_ctx,
                    z.view_mut().as_f32_mut()?,
                    v.view_mut().as_f32_mut()?,
                )?;
                moved = Some(step_ctx.checked_next()?);
                finite(v.floats()?, "velocity hook")?;
                finite(z.floats()?, "after hook")?;
            }
            let dt = step_ctx.next - t_curr;
            for (zi, vi) in z.view_mut().as_f32_mut()?.iter_mut().zip(v.floats()?) {
                *zi += dt * vi;
            }
            if let Some(h) = self.hook.as_deref_mut() {
                h.integrated(&step_ctx, z.view_mut().as_f32_mut()?)?;
            }
            if self.hook.is_some() || idx + 1 == steps || d.uncond.is_some() {
                finite(z.floats()?, "Euler integration")?;
            }
            if let Some(index) = d.partial.as_ref().and_then(|p| p.index(idx)) {
                let next = step_ctx.next;
                drop(held);
                self.show_partial(d, (sample_i, index), (z.floats()?, v.floats()?), next)?;
                held = d.cond.held(self.cond_model.as_ref())?;
            }
            if let Some(t) = ticket {
                t.completed(d.work);
            }
        }
        Ok(z)
    }

    /// Shows the clean latent `z + (1 - t) v`.
    fn show_partial(
        &mut self,
        d: &Denoise,
        (sample, index): (usize, usize),
        (z, v): (&[f32], &[f32]),
        t: f32,
    ) -> Result<(), Error> {
        let p = d.partial.as_ref().ok_or("ideogram: no partial pictures")?;
        let clean: Vec<f32> = z.iter().zip(v).map(|(z, v)| z + (1.0 - t) * v).collect();
        let mut rgb = self.vae_decode(d.grid, &clean)?;
        if (rgb.width, rgb.height) != p.out {
            let (w, h) = p.out;
            let pixels = resize_bicubic(&rgb.pixels, rgb.width, rgb.height, w, h);
            rgb = RgbImage {
                width: w,
                height: h,
                pixels,
            };
        }
        let screened = ("partial image", "output");
        crate::ideogram::safety::screen_image(&self.opts.hive, screened, &rgb)?;
        let image = crate::ideogram::step::rgb_image_to_rgba(&rgb);
        let of = p.first + sample;
        p.show.send(Shown::Partial { of, index, image });
        Ok(())
    }
}

/// Step boundaries of `count` partial pictures, spread before the end.
fn partial_steps(steps: usize, count: usize) -> Vec<usize> {
    let mut at: Vec<usize> = (1..=count).map(|p| p * steps / (count + 1)).collect();
    at.retain(|&b| b > 0 && b < steps);
    at.dedup();
    at
}

impl Partials {
    /// The partial picture that step `idx` ends on, if any.
    fn index(&self, idx: usize) -> Option<usize> {
        self.at.iter().position(|&b| b == idx + 1)
    }
}

/// Where a streamed job shows its pictures.
pub(crate) struct Show {
    sink: std::sync::Mutex<Box<dyn FnMut(Shown) + Send>>,
    /// Finished pictures show as they come, not at the end.
    early: bool,
}

impl Show {
    fn send(&self, shown: Shown) {
        let mut sink = self
            .sink
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        sink(shown);
    }
}

/// The partial pictures of one prompt's samples.
pub(super) struct Partials {
    show: Arc<Show>,
    /// Step boundaries after which a partial picture shows.
    at: Vec<usize>,
    /// The answer index of the prompt's first sample.
    first: usize,
    out: (usize, usize),
}

/// Paints a queued job, keeping its ticket with the pictures.
pub(super) fn reserve(
    p: &mut Ideogram46,
    job: Job,
    client: Option<Peer>,
    ticket: Ticket,
) -> Result<ReservedImages, Error> {
    let painted = p.serve(job, client, &ticket)?;
    Ok((painted, Box::new(ticket)))
}

/// A queued job that paints on its caller's thread.
pub(super) struct Streamed {
    pub(super) worker: Arc<Worker<Ideogram46>>,
    pub(super) queued: Queued,
}

impl Started for Streamed {
    fn run(self: Box<Self>, shown: Box<dyn FnMut(Shown) + Send>) -> Result<ReservedImages, Error> {
        let Self { worker, mut queued } = *self;
        // An adapter receipt is known only once the job ends.
        let early = queued.job.plan.selection.is_none();
        let sink = std::sync::Mutex::new(shown);
        queued.job.show = Some(Arc::new(Show { sink, early }));
        queued.run(&worker, reserve)
    }
}
