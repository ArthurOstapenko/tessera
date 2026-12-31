//! `size`: memory a model needs, and memory this machine has.

#[cfg(test)]
mod size_test;

use crate::source::{Origin, Source, Stop};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tessera_engine::progress::{Event, Progress, Report, State};
use tessera_engine::{Memory, Settings, sizer};
use tessera_recipe::Files;
use tessera_routes::Model;
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Shown, Sink, Task};

/// Print the memory a model needs and this machine has.
#[derive(Task)]
pub(crate) struct Size {
    /// Context length in tokens.
    #[arg(value = "<tokens>")]
    pub ctx: Option<usize>,
    /// Load the model and run one step to measure.
    pub boot: bool,
    /// Flags for the server and model load.
    #[arg(extra)]
    pub flags: Vec<String>,
}

impl Run<Option<Origin>> for Size {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut flags = Vec::new();
        if let Some(ctx) = self.ctx {
            flags.extend(["--max-model-len".into(), ctx.to_string()]);
        }
        flags.extend(self.flags);
        let files = match self.boot {
            true => Files::Whole,
            false => Files::Headers,
        };
        let manifest = crate::machine::manifest_flag(&flags);
        let source = Source::open_as(origin, sink.progress(), (files, manifest))?;
        let options = source.options(&flags)?;
        let settings = sizing_settings(&options);
        let specs = specs(&settings);
        let [total, available] = specs.host;
        let mut out = json!({
            "model": options.name.clone().unwrap_or_else(|| options.model.display().to_string()),
            "ctx": options.max_model_len,
            "slots": options.slots,
            "device": {
                "backend": specs.backend,
                "name": specs.name,
                "integrated": specs.integrated,
                "total": specs.memory,
                "free": specs.free,
            },
            "host": {"total": total, "available": available},
        });
        if let Some(limit) = specs.max_buffer {
            out["device"]["max_buffer"] = limit.into();
        }
        if self.boot {
            let guard = sizer::sizing().starting_pool();
            crate::task::load(source.options(&flags)?)?;
            let dry = guard.sized();
            drop(guard);
            out["boot"] = self::boot(options, &settings, dry, specs.integrated)?;
        } else {
            let attic = sizer::attic(&settings);
            let (progress, stated) = (
                options.progress.clone(),
                options
                    .kv_cache_tokens
                    .unwrap_or_else(|| options.slots.saturating_mul(options.max_model_len)),
            );
            let res = plan_from(options, &specs, attic, settings.memory, |kv| {
                let mut o = source.options(&flags)?;
                o.kv_cache_tokens = kv.or(o.kv_cache_tokens);
                Ok(o)
            })?;
            if let Some(to) = res.clamped {
                log_clamp(&progress, stated, to, res.avail);
                out["kv_cache_tokens"] = to.into();
            }
            out["weights"] = res.sizes.weights.into();
            if res.sizes.shadow > 0 {
                out["shadow"] = res.sizes.shadow.into();
            }
            out["kv"] = res.sizes.kept.into();
            out["scratch"] = res.sizes.scratch.into();
            out["load_copy"] = res.copy.into();
            if res.sizes.ple > 0 {
                out["ple"] = res.sizes.ple.into();
            }
            out["need"] = res.need.into();
            if attic > 0 {
                out["attic"] = attic.into();
            }
            let fits = res.need <= res.avail && check_buffer(&res, &specs).is_ok();
            out["fits"] = fits.into();
            out["headroom"] = (res.avail as i64 - res.need as i64).into();
        }
        if !sink.show(Shown::Size(&out)) {
            sink.record(out);
        }
        Ok(())
    }
}

crate::task::cli_entry!("size": Size, crate::task::OnOrigin<true>, false);

/// The device and memory of this machine, in bytes.
#[derive(Default)]
pub struct Specs {
    pub name: String,
    pub backend: String,
    pub arch: String,
    pub driver: String,
    /// Whether the device uses host memory.
    pub integrated: bool,
    pub memory: u64,
    pub free: Option<u64>,
    /// Largest single allocation the device allows, if capped.
    pub max_buffer: Option<u64>,
    /// Host total and available bytes.
    pub host: [u64; 2],
}

/// Reads [`Specs`] for the device `settings` picks.
pub fn specs(settings: &Settings) -> Specs {
    let platform = sizer::platform(settings);
    Specs {
        name: platform.name,
        backend: platform.backend,
        arch: platform.arch,
        driver: platform.driver,
        integrated: platform.integrated,
        memory: platform.memory,
        free: sizer::free(settings),
        max_buffer: platform.limits.max_buffer_bytes,
        host: sizer::host(),
    }
}

/// Builds a [`tessera_recipe::Host`] from probed [`Specs`] and optional rank count.
pub fn host(specs: &Specs, ranks: Option<u32>) -> tessera_recipe::Host {
    let gpus = ranks.unwrap_or_else(|| if specs.backend == "host" { 0 } else { 1 });
    tessera_recipe::Host {
        backend: specs.backend.clone(),
        arch: specs.arch.clone(),
        device: specs.name.clone(),
        gpus,
        vram_bytes: specs.memory,
        host_bytes: specs.host[0],
        integrated: specs.integrated,
    }
}

/// Bytes of memory that weights can fill on `specs`.
pub fn room(specs: &Specs) -> u64 {
    let free = specs.free.unwrap_or(specs.memory);
    match specs.integrated && specs.backend != "metal" {
        true => free.min(specs.host[1]),
        false => free,
    }
}

fn sizing_settings(options: &tessera_serve::start::Options) -> Settings {
    let mut settings = tessera_frontend_settings::read();
    if options.attic && settings.attic.is_none() {
        settings.attic = Some(tessera_frontend_settings::attic_default());
    }
    settings
}

/// KV page size in rows from the paged layout.
pub(crate) fn kv_page_rows() -> usize {
    tessera_engine::Engine::paged_layout()
        .page()
        .expect("paged layout")
}

/// Available base room, respecting the engine's own budget.
pub(crate) fn base_room(specs: &Specs, memory: Memory) -> u64 {
    let live = room(specs);
    match tessera_engine::device_budget(memory, specs.memory, specs.integrated) {
        Some(budget) => live.min(budget),
        None => live,
    }
}

/// Dry-run sizing result, with any opt-in KV clamp.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanResult {
    pub sizes: sizer::Sizes,
    pub copy: u64,
    pub need: u64,
    pub avail: u64,
    /// Installed bytes that weights and KV can fill, if known.
    pub installed: Option<u64>,
    pub clamped: Option<usize>,
}

/// Memory bounds and KV limits for sizing.
pub(crate) struct ClampBudget {
    pub requested: Option<usize>,
    pub slots: usize,
    pub max_model_len: usize,
    pub base: u64,
    pub attic: u64,
    pub installed: u64,
    pub integrated: bool,
    pub elastic: bool,
}

fn eval_sizes(sizes: sizer::Sizes, budget: &ClampBudget) -> PlanResult {
    let borrowed = sizes.kept.min(budget.attic);
    PlanResult {
        sizes,
        copy: if budget.integrated { sizes.largest } else { 0 },
        need: sizes.need(budget.integrated),
        avail: budget.base.saturating_add(borrowed),
        installed: (budget.installed > 0).then(|| budget.installed.saturating_add(borrowed)),
        clamped: None,
    }
}

/// Next smaller page-aligned KV pool, at least `floor`.
fn next_tokens(
    cur_tokens: usize,
    floor: usize,
    page: usize,
    over: u64,
    rate: (usize, u64),
    stall_drop: usize,
) -> Option<(usize, usize)> {
    let (sample_tokens, sample_bytes) = rate;
    if cur_tokens <= floor || sample_bytes == 0 {
        return None;
    }
    let est_drop = (u128::from(over) * u128::from(sample_tokens as u64))
        .div_ceil(u128::from(sample_bytes))
        .min(cur_tokens as u128) as usize;
    let raw_drop = est_drop.max(stall_drop).max(page);
    let drop = raw_drop.div_ceil(page).saturating_mul(page);
    let next = (cur_tokens.saturating_sub(drop) / page * page).max(floor);
    (next < cur_tokens).then_some((next, cur_tokens - next))
}

/// Sizes a plan, clamping KV pages when `budget.elastic`.
pub(crate) fn plan_clamped(
    budget: &ClampBudget,
    mut measure: impl FnMut(Option<usize>) -> Result<sizer::Sizes, Stop>,
) -> Result<PlanResult, Stop> {
    let initial = eval_sizes(measure(budget.requested)?, budget);
    let start = budget
        .requested
        .unwrap_or_else(|| budget.slots.saturating_mul(budget.max_model_len));
    let page = kv_page_rows();
    let floor = budget.max_model_len.div_ceil(page).saturating_mul(page);
    if !budget.elastic
        || initial.need <= initial.avail
        || initial.sizes.kept == 0
        || start <= floor
        || initial.need.saturating_sub(initial.sizes.kept) > budget.base
    {
        return Ok(initial);
    }
    let mut cur_tokens = start;
    let mut cur = initial;
    let mut rate = (cur_tokens, cur.sizes.kept);
    let mut stall_drop = 0usize;
    loop {
        let over = cur.need - cur.avail;
        let Some((next, dropped)) = next_tokens(cur_tokens, floor, page, over, rate, stall_drop)
        else {
            return Ok(initial);
        };
        let tried = eval_sizes(measure(Some(next))?, budget);
        if tried.need <= tried.avail {
            return Ok(PlanResult {
                clamped: Some(next),
                ..tried
            });
        }
        if next <= floor {
            return Ok(initial);
        }
        let delta_over = over.saturating_sub(tried.need - tried.avail);
        if delta_over > 0 {
            rate = (dropped, delta_over);
            stall_drop = 0;
        } else {
            rate = (next, tried.sizes.kept);
            stall_drop = dropped.saturating_mul(2).max(page);
        }
        cur_tokens = next;
        cur = tried;
    }
}

fn log_clamp(progress: &Progress, from: usize, to: usize, avail: u64) {
    tessera_engine::note!(
        progress,
        "tesserax: warning: clamped kv_cache_tokens {from} -> {to} to fit {:.2} GB budget",
        crate::source::gb(avail),
    );
}

pub(crate) fn start_preflight(
    ranks: &mut tessera_serve::ranks::Ranks,
    model: &str,
    settings: &Settings,
    progress: &Progress,
) -> Result<Option<tessera_serve::ranks::PeerLink>, Stop> {
    if !ranks.alone() {
        ranks
            .ensure_mentat(model, settings, progress)
            .map_err(Stop::Failed)?;
    }
    ranks.meet_peers(progress).map_err(Stop::Failed)
}

pub(crate) fn finish_preflight(
    peer: Option<tessera_serve::ranks::PeerLink>,
    cfg: &tessera_serve::ranks::RankConfig,
    local: Result<Option<PlanResult>, Stop>,
    progress: &Progress,
) -> Result<Option<usize>, Stop> {
    let mine = local
        .as_ref()
        .ok()
        .map(|res| (cfg, res.and_then(|r| r.clamped)));
    let (res, agreed) = if let Some(link) = peer {
        let synced = link.exchange_kv(mine);
        let res = local?;
        (res, synced.map_err(Stop::Failed)?)
    } else {
        let res = local?;
        (res, res.and_then(|r| r.clamped))
    };
    let from = cfg
        .kv_cache_tokens
        .unwrap_or_else(|| cfg.slots.saturating_mul(cfg.max_model_len));
    if let Some(to) = agreed
        && to < from
    {
        if res.is_some_and(|r| r.clamped == Some(to)) {
            log_clamp(progress, from, to, res.expect("checked").avail);
        } else {
            tessera_engine::note!(
                progress,
                "tesserax: warning: clamped kv_cache_tokens {from} -> {to} to match smallest rank"
            );
        }
    }
    Ok(agreed)
}

/// Elects, meets peers, sizes, and folds opt-in KV clamps.
pub(crate) fn preflight_ranked(
    mut first: tessera_serve::start::Options,
    prepared: tessera_serve::ranks::Ranks,
    do_size: bool,
    progress: &Progress,
    mut build: impl FnMut(
        &tessera_serve::ranks::Ranks,
        Option<usize>,
    ) -> Result<tessera_serve::start::Options, Stop>,
) -> Result<
    (
        Option<usize>,
        tessera_serve::ranks::Ranks,
        Option<tessera_serve::start::Options>,
    ),
    Stop,
> {
    first.ranks.adopt_prepared(prepared);
    first.ranks.apply_mentat_env().map_err(Stop::Failed)?;
    if !do_size && first.ranks.alone() {
        let ranks = first.ranks.detach_prepared();
        return Ok((None, ranks, Some(first)));
    }
    let settings = sizing_settings(&first);
    let model = first
        .name
        .clone()
        .unwrap_or_else(|| first.model.display().to_string());
    let cfg = tessera_serve::ranks::RankConfig::from_options(&first);
    let peer = start_preflight(&mut first.ranks, &model, &settings, progress)?;
    let ranks = first.ranks.detach_prepared();
    let (local, kept) = if do_size {
        let specs = specs(&settings);
        let attic = sizer::attic(&settings);
        let strict = first.clamp_kv && settings.memory != Memory::Off && first.also.is_empty();
        let local = plan_from(first, &specs, attic, settings.memory, |kv| {
            build(&ranks, kv)
        })
        .and_then(|plan| {
            let warn = check_plan_mode(&plan, &specs, strict)?;
            warn.iter().for_each(|w| progress.note(w));
            Ok(Some(plan))
        });
        (local, None)
    } else {
        (Ok(None), Some(first))
    };
    let agreed = finish_preflight(peer, &cfg, local, progress)?;
    Ok((agreed, ranks, kept))
}

/// Checks fit against installed memory, or available budget when `strict`.
pub(crate) fn check_plan_mode(
    plan: &PlanResult,
    specs: &Specs,
    strict: bool,
) -> Result<Option<String>, Stop> {
    check_buffer(plan, specs)?;
    let held = plan.sizes.weights + plan.sizes.shadow + plan.sizes.kept;
    if let Some(installed) = plan.installed
        && held > installed
    {
        return Err(Stop::Failed(format!(
            "weights and KV cache need {:.2} GB but this machine has {:.2} GB",
            crate::source::gb(held),
            crate::source::gb(installed),
        )));
    }
    if plan.need > plan.avail {
        let msg = format!(
            "the model needs about {:.2} GB and {:.2} GB is available",
            crate::source::gb(plan.need),
            crate::source::gb(plan.avail),
        );
        if strict {
            return Err(Stop::Failed(msg));
        }
        return Ok(Some(format!("tesserax: warning: {msg}")));
    }
    Ok(None)
}

fn check_buffer(plan: &PlanResult, specs: &Specs) -> Result<(), Stop> {
    let largest = plan.sizes.max_buffer.max(plan.sizes.largest);
    if let Some(limit) = specs.max_buffer
        && largest > limit
    {
        return Err(Stop::Failed(format!(
            "largest buffer needs {:.2} GB but device max buffer is {:.2} GB",
            crate::source::gb(largest),
            crate::source::gb(limit),
        )));
    }
    Ok(())
}

fn plan_from(
    first: tessera_serve::start::Options,
    specs: &Specs,
    attic: u64,
    memory: Memory,
    mut build: impl FnMut(Option<usize>) -> Result<tessera_serve::start::Options, Stop>,
) -> Result<PlanResult, Stop> {
    let requested = first.kv_cache_tokens;
    let budget = ClampBudget {
        requested,
        slots: first.slots,
        max_model_len: first.max_model_len,
        base: base_room(specs, memory),
        attic,
        installed: match specs.integrated {
            true => specs.host[0],
            false => specs.memory,
        },
        integrated: specs.integrated,
        elastic: first.clamp_kv && memory != Memory::Off && first.also.is_empty(),
    };
    let mut first = Some(first);
    plan_clamped(&budget, |kv| {
        let options = match first.take() {
            Some(o) if kv == requested => o,
            _ => build(kv)?,
        };
        measure_plan(options)
    })
}

/// Count bytes without loading the weights.
fn measure_plan(options: tessera_serve::start::Options) -> Result<sizer::Sizes, Stop> {
    let guard = sizer::sizing();
    crate::task::load(options)?;
    Ok(guard.sized())
}

/// A step's name, start and seconds once it ends.
type Phase = (Arc<str>, Instant, Option<f64>);

/// Each step by id, so in the order they start.
#[derive(Default)]
struct Phases(Mutex<BTreeMap<u64, Phase>>);

impl Report for Phases {
    fn report(&self, e: &Event) {
        // One file's download is part of a whole repository's.
        if e.name.contains('/') && !e.name.starts_with("download") {
            return;
        }
        let mut held = self.0.lock().expect("phases");
        match e.state {
            State::Start => {
                held.insert(e.id, (e.name.clone(), Instant::now(), None));
            }
            State::Done | State::Stopped => {
                if let Some(step) = held.get_mut(&e.id) {
                    step.2 = Some(step.1.elapsed().as_secs_f64());
                }
            }
            State::Move => {}
        }
    }
}

/// The least host available and device free memory seen.
struct Lows {
    host: AtomicU64,
    device: AtomicU64,
    done: AtomicBool,
}

impl Lows {
    fn sample(&self, settings: &Settings) {
        self.host.fetch_min(sizer::host()[1], Ordering::Relaxed);
        if let Some(free) = sizer::free(settings) {
            self.device.fetch_min(free, Ordering::Relaxed);
        }
    }
}

/// Bytes beyond the dry run's need, and measured `device_bytes`.
pub(crate) fn calibrate(
    dry: sizer::Sizes,
    integrated: bool,
    device: Option<u64>,
    host: u64,
) -> Option<(i64, u64)> {
    let ple = if integrated { dry.ple } else { 0 };
    // A shared-memory device reports either its own buffers or nothing.
    let used = match device {
        Some(device) => device + ple,
        None if integrated => host,
        None => return None,
    };
    let fixed = used.checked_sub(dry.kept + ple)?;
    Some((used as i64 - dry.need(integrated) as i64, fixed))
}

/// Loads, runs one step, and measures memory and time.
fn boot(
    mut options: tessera_serve::start::Options,
    settings: &Settings,
    dry: sizer::Sizes,
    integrated: bool,
) -> Result<Value, Stop> {
    let phases = Arc::new(Phases::default());
    options.progress = options.progress.also(phases.clone());
    // Borrowed display memory is outside the free readings.
    let attic = sizer::attic(settings).min(dry.kept);
    let before = (sizer::host()[1], sizer::free(settings));
    let lows = Arc::new(Lows {
        host: AtomicU64::new(before.0),
        device: AtomicU64::new(before.1.unwrap_or(u64::MAX)),
        done: AtomicBool::new(false),
    });
    let watch = {
        let (lows, settings) = (lows.clone(), settings.clone());
        std::thread::spawn(move || {
            while !lows.done.load(Ordering::Relaxed) {
                lows.sample(&settings);
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    let start = Instant::now();
    let slot = crate::task::load(options);
    let slot = slot.inspect_err(|_| lows.done.store(true, Ordering::Relaxed))?;
    let loaded = start.elapsed().as_secs_f64();
    let model = slot.get().expect("the model loaded");
    let stepping = Instant::now();
    let stepped = first_step(model);
    let step = stepping.elapsed().as_secs_f64();
    lows.sample(settings);
    lows.done.store(true, Ordering::Relaxed);
    let _ = watch.join();
    let held = phases.0.lock().expect("phases");
    let mut steps = Vec::new();
    for (name, _, seconds) in held.values() {
        steps.push(json!({"name": &**name, "seconds": seconds}));
    }
    let device = before
        .1
        .map(|b| b - lows.device.load(Ordering::Relaxed).min(b));
    let host = before.0 - lows.host.load(Ordering::Relaxed).min(before.0);
    let calibrated = calibrate(dry, integrated, device, host + attic);
    let mut out = json!({
        "phases": steps,
        "load_seconds": loaded,
        "first_step_seconds": step,
        "first_step": stepped,
        "peak_rss": peak_rss(),
        "peak_host_used": host,
        "peak_device_used": device,
        "need": dry.need(integrated),
        "kv": dry.kept,
        "runtime_overhead_bytes": calibrated.map(|c| c.0),
        "calibrated_device_bytes": calibrated.map(|c| c.1),
    });
    if dry.shadow > 0 {
        out["shadow"] = dry.shadow.into();
    }
    Ok(out)
}

/// The kind of model step that ran, or its error.
fn first_step(model: &Model) -> Value {
    let ran = if model.generator.is_some() {
        model
            .answer("Hello", Some(1), None, &mut |_| {})
            .map(|_| "generate")
    } else if let Some(image) = &model.image {
        let size = image.sizes().default;
        image
            .generate("a red circle", 1, 0, [size, size])
            .map(|_| "image")
    } else if let Some(embed) = &model.embed {
        embed.embed(&["Hello".into()]).map(|_| "embed")
    } else if let Some(detect) = &model.detect {
        let img = tessera_tasks::api::Image {
            width: 64,
            height: 64,
            rgba: vec![114u8; 64 * 64 * 4],
        };
        let req = img.png().map(tessera_tasks::api::DetectRequest::new);
        req.and_then(|req| detect.detect(&req)).map(|_| "detect")
    } else if let Some(decide) = &model.decide {
        let field = tessera_tasks::api::Field {
            id: "ok".into(),
            kind: tessera_tasks::api::FieldKind::Noul,
            instructions: Some(json!("Is this ok?")),
            criteria: None,
        };
        let rec = tessera_tasks::api::Record {
            state: json!("Hello"),
            fields: vec![field],
        };
        decide.decide(&rec).map(|_| "decide")
    } else {
        Ok("none")
    };
    match ran {
        Ok(kind) => kind.into(),
        Err(e) => json!({"error": e.to_string()}),
    }
}

/// The most resident memory this process held, in bytes.
#[cfg(target_os = "linux")]
fn peak_rss() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let kib = line.and_then(|l| l.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
    kib.unwrap_or(0) * 1024
}

/// The most resident memory this process held, in bytes.
#[cfg(target_os = "macos")]
fn peak_rss() -> u64 {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: `rusage` fits in 144 bytes.
    let failed = unsafe { getrusage(0, &mut usage) };
    // After the two times, `ru_maxrss` counts bytes on macOS.
    if failed != 0 { 0 } else { usage[4] as u64 }
}

/// The most resident memory this process held, in bytes.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn peak_rss() -> u64 {
    0
}
