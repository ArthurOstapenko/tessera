//! DFlash speculative decoding and tapped step tests.

mod common;
mod dflash_batch;

use common::{
    asks, collect_ids, dflash2_cfg, gen_ids, host_settings, ids_of, kept_count, loopback_links,
    open_drafter, open_engine, open_tp_dflash, req, run_all, run_each, sink, spec_events,
    target_spec,
};
use tessera_engine::Engine;
use tessera_engine::comm::Transport;
use tessera_engine::{Event, Recipe, Request, ThinkLimit};
use tessera_graph::Graph;
use tessera_lower::Settings;
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_run_device::testing::runs;
use tessera_speculate::{BatchDFlash, Drafter, Speculate};
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

/// Untied toy target and DFlash graphs with `seqs` slots.
fn toy_pair_ctx(seqs: u64, t_ctx: u64, d_ctx: u64, window: Option<u64>) -> (Graph, Graph) {
    let mut cfg = Config::toy(seqs, t_ctx);
    (cfg.tied, cfg.stack.taps) = (false, vec![1, 2]);
    let spec = target_spec(cfg.stack.vocab, cfg.stack.hidden, cfg.stack.layers, false);
    let mut d_cfg = dflash::Config::toy(&spec, 4, 0, seqs, d_ctx);
    d_cfg.sliding_window = window;
    (
        stepper::<Norm, Swiglu>(&cfg),
        dflash::stepper::<Norm>(&d_cfg),
    )
}

fn toy_pair(seqs: u64, ctx: u64, window: Option<u64>) -> (Graph, Graph) {
    toy_pair_ctx(seqs, ctx, ctx, window)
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

#[test]
fn window_trim_batch() {
    let toy = Toy::new(toy_pair_ctx(2, 64, 20, Some(6)), 20, (107, 109));
    let (tw, r) = (weights(&toy.graphs.0, &mut Noise(107)), Recipe::default());
    let p_over: Vec<u32> = (0..26).map(|i| (i * 3 + 1) % 16).collect();
    let p_cross: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % 16).collect();
    let want: Vec<_> = [(&p_over, 8), (&p_cross, 18)]
        .into_iter()
        .map(|(p, m)| {
            gen_ids(
                &mut open_engine(&toy.graphs.0, &tw, 64, &r, &toy.s),
                req(p, m),
            )
        })
        .collect();
    let te = open_engine(&toy.graphs.0, &tw, 64, &r, &toy.s);
    assert_eq!(
        toy.run(te, Some(5), asks(&[(&p_over, 8), (&p_cross, 18)])),
        want
    );
}
