//! DFlash speculative decoding and tapped step tests.

mod common;
mod dflash_batch;

use common::{
    answer, asks, collect_ids, dflash2_cfg, gen_ids, host_settings, ids_of, kept_count, markov,
    open_drafter, open_engine, open_tp_dflash, ranks, req, run_all, run_each, sink, spec_events,
    submit_all, target_spec, toy_tapped,
};
use tessera_engine::Engine;
use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::{Event, Recipe, Request, ThinkLimit};
use tessera_graph::Graph;
use tessera_lower::Settings;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{Drafter, Speculate};
use tessera_speculate_flash::BatchDFlash;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Untied toy target and DFlash graphs with `seqs` slots.
fn toy_pair(seqs: u64, ctx: u64, window: Option<u64>) -> (Graph, Graph) {
    let (cfg, spec) = toy_tapped(seqs, ctx);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, ctx);
    d_cfg.sliding_window = window;
    (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

/// Target and drafter graphs with weight seeds.
#[derive(Clone)]
struct Toy {
    graphs: (Graph, Graph),
    seeds: (u64, u64),
    ctx: usize,
    s: Settings,
}

impl Toy {
    fn new(graphs: (Graph, Graph), ctx: usize, seeds: (u64, u64)) -> Self {
        let s = host_settings();
        Toy {
            graphs,
            seeds,
            ctx,
            s,
        }
    }

    fn engine(&self, recipe: &Recipe) -> Engine {
        let tw = weights(&self.graphs.0, &mut Noise(self.seeds.0));
        open_engine(&self.graphs.0, &tw, self.ctx, recipe, &self.s)
    }

    fn target(&self) -> Engine {
        self.engine(&Recipe::default())
    }

    fn drafter(&self) -> Drafter {
        let dw = weights(&self.graphs.1, &mut Noise(self.seeds.1));
        open_drafter(&self.graphs.1, &dw, self.ctx, 4, 0, &self.s)
    }

    /// One rank of a 2-rank TP pair on `links`.
    fn tp<C: Transport + 'static>(&self, links: (Box<dyn Transport>, C)) -> (Engine, Drafter) {
        let (g, (ts, ds)) = (&self.graphs, self.seeds);
        open_tp_dflash((&g.0, ts), (&g.1, ds), self.ctx, false, &self.s, links)
    }

    /// Answers from one solo `Speculate` with prefill chunk 3.
    fn solo(&self, prompts: &[(&[u32], usize)]) -> Vec<Vec<u32>> {
        let (mut te, mut dr) = (self.target(), self.drafter());
        let mut solo = Speculate::new(&mut te, &mut dr)
            .unwrap()
            .with_prefill_chunk(3);
        let mut one = |p, max| collect_ids(&spec_events(|e| solo.generate(req(p, max), e)).0);
        prompts.iter().map(|&(p, max)| one(p, max)).collect()
    }

    /// Runs `r` on a solo `Speculate`. Gives the drafter back.
    fn spec_once(&self, r: Request) -> (Vec<Event>, Drafter) {
        let (mut te, mut dr) = (self.target(), self.drafter());
        let ev = spec_events(|e| Speculate::new(&mut te, &mut dr).unwrap().generate(r, e)).0;
        (ev, dr)
    }

    /// Runs `f` on a new batch. Gives the drafter back.
    fn with_batch<R>(
        &self,
        mut te: Engine,
        chunk: Option<usize>,
        f: impl FnOnce(&mut BatchDFlash<'_>) -> R,
    ) -> (R, Drafter) {
        let mut dr = self.drafter();
        let mut batch = BatchDFlash::new(&mut te, &mut dr).unwrap();
        if let Some(c) = chunk {
            batch = batch.with_prefill_chunk(c);
        }
        (f(&mut batch), dr)
    }

    /// Runs `reqs` on a new `BatchDFlash` over `te`.
    fn run(&self, te: Engine, chunk: Option<usize>, reqs: Vec<Request>) -> Vec<Vec<u32>> {
        self.with_batch(te, chunk, |b| ids_of(&run_all(b, reqs))).0
    }
}
