//! Runs JSON MTP cases against the target's greedy answers.

use serde::Deserialize;
use std::sync::mpsc::{Receiver, channel};
use tessera_engine::comm::Transport;
use tessera_engine::testing::{
    collect_ids, gen_events, gen_ids, host_settings, loopback_links, open_engine, two_place,
    zero_last,
};
use tessera_engine::{
    Allowed, Engine, Error, Event, Fault, Guide, Penalties, Prefix, Program, Reason, Recipe,
    Request, Scoped, Stacked, Steps, Term,
};
use tessera_graph::{Graph, PathSeg};
use tessera_interp::Tensor;
use tessera_lower::{Settings, Weight};
use tessera_models::{mla, mtp};
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchMtp, Drafter, MtpDrafter, MtpSpeculate, SpecStats};
use tessera_testkit::{Noise, weights};

/// One model pair, one speculator setup, and its requests.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    model: Model,
    /// Target seed, then MTP head seed.
    seeds: [u64; 2],
    #[serde(default)]
    zeroed: bool,
    depths: Vec<usize>,
    modes: Vec<Mode>,
    #[serde(default)]
    host_only: bool,
    #[serde(default)]
    ranked: Option<Ranked>,
    /// Pages in the shared kept pool. None keeps rows apart.
    #[serde(default)]
    paged: Option<u64>,
    #[serde(default)]
    side: Side,
    #[serde(default)]
    reuse: bool,
    /// Batch only: run each request alone, in order.
    #[serde(default)]
    in_turn: bool,
    asks: Vec<Ask>,
    #[serde(default)]
    want: Want,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    indexed: bool,
    ffn: u64,
    #[serde(default)]
    vocab: Option<u64>,
    #[serde(default)]
    seqs: Option<u64>,
    #[serde(default = "Rows::context")]
    context: Rows,
    #[serde(default)]
    masked: bool,
}

/// `pages` kept pages plus `rows`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rows {
    #[serde(default)]
    pages: usize,
    #[serde(default)]
    rows: usize,
}

impl Rows {
    fn context() -> Self {
        Rows { pages: 0, rows: 24 }
    }

    fn of(self, page: usize) -> usize {
        self.pages * page + self.rows
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Single,
    Batch,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Side {
    #[serde(default)]
    chunk: Option<Rows>,
    #[serde(default)]
    knobs: Vec<(String, String, usize)>,
}

/// Two ranks over loopback links.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ranked {
    moe_tp: bool,
    /// The follower's setup. None copies the leader's.
    #[serde(default)]
    follower: Option<Side>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ask {
    prompt: Prompt,
    max_tokens: usize,
    /// Stop at the greedy answer's token at this index.
    #[serde(default)]
    stop_at: Option<usize>,
    /// Batch only: the sink refuses after this many tokens.
    #[serde(default)]
    cancel_after: Option<usize>,
    #[serde(default)]
    guide: Option<GuideName>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Prompt {
    Ids(Vec<u32>),
    Ramp(Ramp),
}

/// Ids `(i * mul + add) % 16` over `len` rows.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ramp {
    len: Rows,
    mul: u32,
    add: u32,
    /// Change the last id by one.
    #[serde(default)]
    bump: bool,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum GuideName {
    Thirds,
    Unforked,
    Penalties,
    Stacked,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Want {
    /// Drafts were accepted and saved target steps.
    #[serde(default)]
    accepted: bool,
    /// Whether some answer reused kept rows.
    #[serde(default)]
    kept: Option<bool>,
    /// Every greedy answer differs from the first.
    #[serde(default)]
    distinct: bool,
    #[serde(default)]
    kernels: Vec<String>,
    /// MTP weights that each rank holds a share of.
    #[serde(default)]
    sharded: Vec<String>,
}

/// Graphs, weights and pool sizes for one case.
struct Built {
    tg: Graph,
    mg: Graph,
    tw: Vec<Tensor>,
    mw: Vec<Tensor>,
    recipe: Recipe,
    page: usize,
    ctx: usize,
}

/// One answer's events, with stats from a single speculator.
type Got = (Vec<Event>, Option<SpecStats>);

/// Runs every case in `<dir>/<file>.json`.
pub fn run_file(dir: &str, file: &str) {
    let path = format!("{dir}/{file}.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&text).unwrap();
    for case in &cases {
        run_case(case);
    }
}

/// The case files in `dir`, to check the listed tests.
pub fn files(dir: &str) -> Vec<String> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        out.push(path.file_stem().unwrap().to_string_lossy().into_owned());
    }
    out.sort();
    out
}

fn build(case: &Case) -> Built {
    let mut recipe = Recipe::default();
    let mut page = 0;
    if let Some(pages) = case.paged {
        recipe.share_kept(1);
        page = recipe.kept.page().expect("paged layout");
        recipe.share_kept(page * pages as usize);
    }
    let m = &case.model;
    let ctx = m.context.of(page);
    let mut cfg = mla_cfg(m.indexed, m.ffn);
    cfg.stack.max_context = ctx as u64;
    if let Some(vocab) = m.vocab {
        cfg.stack.vocab = vocab;
    }
    if let Some(seqs) = m.seqs {
        cfg.stack.max_seqs = seqs;
    }
    if m.masked {
        cfg.stack.steps = Steps::Masked;
    }
    let tg = mla::stepper::<mla::Moe>(&cfg);
    let mg = mtp::stepper::<mla::Moe>(&mtp::config(&cfg, m.indexed));
    let tw = seeded(&tg, case.seeds[0], case.zeroed);
    let mw = seeded(&mg, case.seeds[1], case.zeroed);
    Built {
        tg,
        mg,
        tw,
        mw,
        recipe,
        page,
        ctx,
    }
}

fn seeded(g: &Graph, seed: u64, zeroed: bool) -> Vec<Tensor> {
    let mut w = weights(g, &mut Noise(seed));
    if zeroed {
        zero_last(&mut w);
    }
    w
}

fn run_case(case: &Case) {
    let built = build(case);
    let settings = if case.host_only || case.ranked.is_some() {
        vec![host_settings()]
    } else {
        runs()
    };
    for s in &settings {
        let mut baseline = open_engine(&built.tg, &built.tw, built.ctx, &Recipe::default(), s);
        let (asks, wants) = greedy(case, &built, &mut baseline);
        for &mode in &case.modes {
            for &depth in &case.depths {
                let got = match &case.ranked {
                    None => run_local(case, &built, s, mode, depth, &asks),
                    Some(r) => run_ranked(case, &built, s, (mode, depth), r, &asks),
                };
                check(case, mode, depth, &got, &wants);
            }
        }
    }
}

/// Each request with its stop, and its greedy events.
fn greedy(case: &Case, built: &Built, baseline: &mut Engine) -> (Vec<Request>, Vec<Vec<Event>>) {
    let (mut asks, mut wants) = (Vec::new(), Vec::new());
    for ask in &case.asks {
        let tokens = prompt(&ask.prompt, built.page);
        let make = || Request {
            tokens: tokens.clone(),
            max_tokens: ask.max_tokens,
            guide: ask.guide.and_then(|g| guide(g, &tokens)),
            ..Request::default()
        };
        let mut request = make();
        if let Some(at) = ask.stop_at {
            let plain = gen_ids(baseline, make());
            request.stop = vec![plain[at]];
        }
        let stop = request.stop.clone();
        wants.push(gen_events(baseline, request));
        asks.push(Request {
            stop,
            guide: None,
            ..make()
        });
    }
    if case.want.distinct {
        for want in &wants[1..] {
            assert_ne!(want, &wants[0], "{}: a guide changed nothing", case.name);
        }
    }
    (asks, wants)
}

fn prompt(p: &Prompt, page: usize) -> Vec<u32> {
    match p {
        Prompt::Ids(ids) => ids.clone(),
        Prompt::Ramp(r) => {
            let len = r.len.of(page) as u32;
            let mut ids: Vec<u32> = (0..len).map(|i| (i * r.mul + r.add) % 16).collect();
            if r.bump {
                let last = ids.last_mut().unwrap();
                *last = (*last + 1) % 16;
            }
            ids
        }
    }
}

fn knob_fn(knobs: &[(String, String, usize)]) -> impl Fn(&str, &str) -> Option<usize> + use<> {
    let knobs = knobs.to_vec();
    move |kernel, name| {
        let hit = knobs.iter().find(|(k, n, _)| k == kernel && n == name);
        hit.map(|(_, _, v)| *v)
    }
}

fn mtp_drafter(built: &Built, s: &Settings) -> MtpDrafter {
    let mut dr = MtpDrafter::open(built.mg.clone(), built.ctx, &built.recipe, s).unwrap();
    dr.load(&stored(&built.mw)).unwrap();
    dr
}

fn stored(w: &[Tensor]) -> Vec<Weight> {
    w.iter().cloned().map(Weight::Floats).collect()
}

fn run_local(
    case: &Case,
    built: &Built,
    s: &Settings,
    mode: Mode,
    depth: usize,
    asks: &[Request],
) -> Vec<Got> {
    let mut target = open_engine(&built.tg, &built.tw, built.ctx, &built.recipe, s);
    let mut drafter = mtp_drafter(built, s);
    drive(
        case,
        built,
        (&mut target, &mut drafter),
        (mode, depth),
        asks,
    )
}

/// Runs `asks` on rank 0 as rank 1 follows.
fn run_ranked(
    case: &Case,
    built: &Built,
    s: &Settings,
    (mode, depth): (Mode, usize),
    ranked: &Ranked,
    asks: &[Request],
) -> Vec<Got> {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let follower = ranked.follower.clone().unwrap_or_else(|| case.side.clone());
    let (tg, mg, s_f) = (built.tg.clone(), built.mg.clone(), s.clone());
    let (recipe, ctx, page, moe_tp) = (built.recipe.clone(), built.ctx, built.page, ranked.moe_tp);
    let (seeds, zeroed, reuse) = (case.seeds, case.zeroed, case.reuse);
    let thread = std::thread::spawn(move || {
        let open = (tg, mg, recipe, ctx, moe_tp);
        let tw = seeded(&open.0, seeds[0], zeroed);
        let mw = seeded(&open.1, seeds[1], zeroed);
        let (mut te, mut dr) = open_ranked(&open, &s_f, (&tw, &mw), (Box::new(s1), c1));
        let chunk = follower.chunk.map(|c| c.of(page));
        let knobs = knob_fn(&follower.knobs);
        match mode {
            Mode::Single => {
                let mut sp = MtpSpeculate::new(&mut te, &mut dr, depth).unwrap();
                sp = sp.with_knobs(knobs);
                if let Some(c) = chunk {
                    sp = sp.with_prefill_chunk(c);
                }
                sp.follow().unwrap();
            }
            Mode::Batch => {
                let mut b = BatchMtp::new(&mut te, &mut dr, depth).unwrap();
                b = b.with_knobs(knobs);
                if let Some(c) = chunk {
                    b = b.with_prefill_chunk(c);
                }
                if reuse {
                    b.reuse();
                }
                b.follow().unwrap();
            }
        }
    });
    let open = (
        built.tg.clone(),
        built.mg.clone(),
        built.recipe.clone(),
        ctx,
        moe_tp,
    );
    let (mut target, mut drafter) =
        open_ranked(&open, s, (&built.tw, &built.mw), (Box::new(s0), c0));
    for name in &case.want.kernels {
        assert!(drafter.has_kernel(name), "{}: no {name}", case.name);
    }
    for name in &case.want.sharded {
        let field = |w: &tessera_graph::Weight| matches!(w.path.last(), Some(PathSeg::Field(f)) if f == name);
        let at = built.mg.weights.iter().position(field).unwrap() as u32;
        assert!(
            drafter.share(at).is_some(),
            "{}: {name} should shard",
            case.name
        );
    }
    let got = drive(
        case,
        built,
        (&mut target, &mut drafter),
        (mode, depth),
        asks,
    );
    target.dismiss().unwrap();
    thread.join().unwrap();
    got
}

type Opened = (Graph, Graph, Recipe, usize, bool);

fn open_ranked<C: Transport + 'static>(
    (tg, mg, recipe, ctx, moe_tp): &Opened,
    s: &Settings,
    (tw, mw): (&[Tensor], &[Tensor]),
    (sums, control): (Box<dyn Transport>, C),
) -> (Engine, MtpDrafter) {
    let [ts, ms] = Drafter::share_transport(sums);
    let place = || two_place(*moe_tp);
    let at = (recipe, s);
    let mut te = Engine::open_ranked(tg.clone(), *ctx, at, place(), ts, Box::new(control)).unwrap();
    te.load(&stored(tw)).unwrap();
    let mut dr = MtpDrafter::open_ranked(mg.clone(), *ctx, at, place(), ms).unwrap();
    dr.load(&stored(mw)).unwrap();
    (te, dr)
}

/// Runs `asks` on one speculator with the leader's setup.
fn drive(
    case: &Case,
    built: &Built,
    (target, drafter): (&mut Engine, &mut MtpDrafter),
    (mode, depth): (Mode, usize),
    asks: &[Request],
) -> Vec<Got> {
    let chunk = case.side.chunk.map(|c| c.of(built.page));
    let knobs = knob_fn(&case.side.knobs);
    let mut out = Vec::new();
    match mode {
        Mode::Single => {
            let mut sp = MtpSpeculate::new(target, drafter, depth).unwrap();
            sp = sp.with_knobs(knobs);
            if let Some(c) = chunk {
                sp = sp.with_prefill_chunk(c);
            }
            for (ask, spec) in asks.iter().zip(&case.asks) {
                let r = fresh(ask, spec);
                let (evs, stats) = spec_events(|e| sp.generate(r, e));
                out.push((evs, Some(stats)));
            }
        }
        Mode::Batch => {
            let mut b = BatchMtp::new(target, drafter, depth).unwrap();
            b = b.with_knobs(knobs);
            if let Some(c) = chunk {
                b = b.with_prefill_chunk(c);
            }
            if case.reuse {
                b.reuse();
            }
            let mut rxs = Vec::new();
            for (ask, spec) in asks.iter().zip(&case.asks) {
                rxs.push(submit(&mut b, fresh(ask, spec), spec.cancel_after));
                if case.in_turn {
                    while b.step().unwrap() {}
                }
            }
            while b.step().unwrap() {}
            for rx in rxs {
                out.push((rx.try_iter().collect(), None));
            }
        }
    }
    out
}

/// A copy of `r` with a fresh guide for `ask`.
fn fresh(r: &Request, ask: &Ask) -> Request {
    Request {
        tokens: r.tokens.clone(),
        max_tokens: r.max_tokens,
        stop: r.stop.clone(),
        guide: ask.guide.and_then(|g| guide(g, &r.tokens)),
        ..Request::default()
    }
}

fn submit(b: &mut BatchMtp<'_>, r: Request, cancel: Option<usize>) -> Receiver<Event> {
    let (tx, rx) = channel();
    let mut seen = 0usize;
    let sink = move |e: Event| {
        if matches!(e, Event::Token(_)) {
            seen += 1;
        }
        let _ = tx.send(e);
        cancel.is_none_or(|n| seen < n)
    };
    b.submit(r, Box::new(sink));
    rx
}

/// Events a greedy answer and a speculative one share.
fn plain(events: &[Event]) -> Vec<&Event> {
    let mut out = Vec::new();
    for e in events {
        if !matches!(e, Event::Spec { .. } | Event::Kept(_)) {
            out.push(e);
        }
    }
    out
}

fn check(case: &Case, mode: Mode, depth: usize, got: &[Got], wants: &[Vec<Event>]) {
    let at = |i: usize| format!("{} {mode:?} depth {depth} ask {i}", case.name);
    let (mut kept, mut accepted, mut steps, mut emitted) = (false, 0, 0, 0);
    for (i, ((events, stats), want)) in got.iter().zip(wants).enumerate() {
        kept |= kept_count(events) > 0;
        if let Some(n) = case.asks[i].cancel_after {
            let ids = collect_ids(events);
            assert_eq!(ids[..n], collect_ids(want)[..n], "{}", at(i));
            assert_eq!(events.last(), Some(&Event::Done(Reason::Stop)), "{}", at(i));
        } else {
            assert_eq!(plain(events), plain(want), "{}", at(i));
        }
        if let Some(stats) = stats {
            assert_eq!(
                SpecStats::from_events(events).counts(),
                stats.counts(),
                "{}",
                at(i)
            );
            (accepted, steps, emitted) = (
                accepted + stats.accepted,
                steps + stats.steps,
                emitted + stats.emitted,
            );
        }
    }
    if let Some(want) = case.want.kept {
        assert_eq!(kept, want, "{} {mode:?}: kept rows", case.name);
    }
    if case.want.accepted {
        assert!(
            accepted > 0 && steps < emitted,
            "{} depth {depth}: no drafts held",
            case.name
        );
    }
}

fn guide(name: GuideName, prompt: &[u32]) -> Option<Box<dyn Guide>> {
    match name {
        GuideName::Thirds => Some(Box::new(Thirds(0))),
        GuideName::Unforked => Some(Box::new(Unforked(Thirds(0)))),
        GuideName::Penalties => penalties(prompt),
        GuideName::Stacked => Stacked::of(vec![
            Box::new(Prefix(vec![5, 0])),
            penalties(prompt).unwrap(),
            Box::new(Scoped::new(sequence(), prompt, 0)),
        ]),
    }
}

/// Bans 0 every third token and forces 1 every fifth.
#[derive(Clone)]
struct Thirds(usize);

impl Guide for Thirds {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        match self.0 % 3 {
            2 => Ok(Allowed::Except(vec![0])),
            _ => Ok(Allowed::Any),
        }
    }

    fn forced(&mut self) -> Vec<u32> {
        if self.0 % 5 != 4 {
            return Vec::new();
        }
        self.0 += 1;
        vec![1]
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        self.0 += 1;
        Ok(())
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// `Thirds` with no fork.
struct Unforked(Thirds);

impl Guide for Unforked {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        self.0.allowed()
    }

    fn forced(&mut self) -> Vec<u32> {
        self.0.forced()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.0.accept(id)
    }
}

/// A sequence penalty from runs of one id.
fn sequence() -> Program {
    let terms = vec![Term::Sequence {
        mult: vec![2.0],
        base: vec![2.0],
        min: vec![1],
        cap: vec![8.0],
    }];
    Program {
        moves: Vec::new(),
        terms,
    }
}

fn penalties(prompt: &[u32]) -> Option<Box<dyn Guide>> {
    let p = Penalties {
        presence: 4.0,
        ..Penalties::default()
    };
    p.guide(prompt)
}

pub fn kept_count(events: &[Event]) -> usize {
    events
        .iter()
        .find_map(|e| match *e {
            Event::Kept(n) => Some(n),
            _ => None,
        })
        .unwrap_or(0)
}

pub fn spec_events(
    run: impl FnOnce(&mut dyn FnMut(Event) -> bool) -> Result<SpecStats, Error>,
) -> (Vec<Event>, SpecStats) {
    let mut out = Vec::new();
    let stats = run(&mut |e| {
        out.push(e);
        true
    })
    .unwrap();
    (out, stats)
}

pub fn mla_cfg(indexed: bool, ffn: u64) -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack.max_seqs = 1;
    cfg.stack.max_context = 24;
    cfg.stack.ffn = ffn;
    cfg.index = indexed.then_some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    cfg.stack.taps = vec![mtp::tap_layer(&cfg)];
    cfg
}
