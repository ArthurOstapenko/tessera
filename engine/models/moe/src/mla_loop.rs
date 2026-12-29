//! Looped decoder helpers for GLM-5.4 (`glm_loop`).

use crate::mla::{Attention, Config, Index, Keys, LATENT, MlaBody, Pass, Routed};
use tessera_models_core::shared::{Indexer, NOPE, ROPE, Stack, rows};
use tessera_trace::DimName::{HeadDim, Heads, Hidden, Seqs};
use tessera_trace::{
    Act, Composite, DimExpr, DimName, DualAttend, Linear, Model, Tensor, Vector, Weights,
};

/// Number of passes over the shared loop block.
pub(crate) const LOOP_CYCLES: DimName = DimName::named("LoopCycles");
/// Unweighted RMSNorm epsilon for loop region damping gates.
const LOOP_GATE_EPS: f32 = 1e-6;

/// Region layout and cycle-1 SWA window for looped MLA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopConfig {
    pub prelude: u64,
    pub layers: u64,
    pub cycles: u64,
    pub coda: u64,
    pub swa_window: u64,
}

impl LoopConfig {
    /// Physical layer index right after the looped block.
    pub fn loop_end(self) -> u64 {
        self.prelude + self.layers
    }

    /// Extra per-cycle SWA KV caches past physical layers.
    pub fn extra_caches(self) -> u64 {
        self.cycles.saturating_sub(1) * self.layers
    }
}

impl Config {
    /// Executed layer count, expanding looped middle cycles.
    pub fn executed_layers(&self) -> u64 {
        self.stack.layers + self.looped.map_or(0, LoopConfig::extra_caches)
    }

    /// GLM-5.4 looped decoder at its released sizes.
    pub fn glm54(max_seqs: u64, max_context: u64) -> Self {
        Self {
            looped: Some(LoopConfig {
                prelude: 26,
                layers: 28,
                cycles: 2,
                coda: 24,
                swa_window: 128,
            }),
            mrope: Some([8, 12, 12]),
            ..Self::glm53(max_seqs, max_context)
        }
    }

    /// Four-layer looped MLA config for tests.
    pub fn glm54_small() -> Self {
        let index = Index {
            heads: 2,
            dim: 32,
            keep: 4,
            every: 2,
            rope_interleave: true,
        };
        Self {
            stack: Stack::sized([64, 128, 4, 2, 32, 128], 4, 16),
            index: Some(index),
            looped: Some(LoopConfig {
                prelude: 1,
                layers: 2,
                cycles: 2,
                coda: 1,
                swa_window: 4,
            }),
            mrope: Some([2, 3, 3]),
            ..Self::deepseek_small()
        }
    }
}

/// Per-cycle scalar damping gate `beta = sigmoid(gate(rms(x)))`.
#[derive(Weights)]
pub struct LoopGate {
    #[shape(Hidden, 1)]
    pub proj: Linear,
    #[shape(1)]
    pub bias: Vector,
}

/// Computes `sigmoid(proj(rms(x)) + bias)` for one cycle.
pub(crate) fn gate_beta(x: &Tensor, gate: &LoopGate) -> Tensor {
    x.rms(LOOP_GATE_EPS)
        .matmul(&gate.proj)
        .add_vector(&gate.bias)
        .act(Act::Sigmoid)
}

/// Applies `cycle_in + beta * (out - cycle_in)`.
pub(crate) fn gate_mix(cycle_in: &Tensor, out: &Tensor, beta: &Tensor, axis: u32) -> Tensor {
    let delta = out.add(&cycle_in.scale(-1.0));
    cycle_in.add(&delta.mul(&beta.expand(axis, Hidden)))
}

/// Dual-bank absorbed MLA over SWA and cycle-0 KV.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dual_absorbed(
    m: &Model,
    w: &Attention,
    [nope, rope]: [&Tensor; 2],
    [swa, prefix, picked]: [&Tensor; 3],
    window: u32,
    topk: u32,
    scale: f32,
    step: Option<[&Tensor; 2]>,
) -> Tensor {
    let set = || {
        w.kv_b
            .stored()
            .reshape(vec![Heads.into(), NOPE + HeadDim, LATENT.into()])
    };
    let to_latent = set().slice(1, 0u64, NOPE).permute(&[0, 2, 1]);
    let v_proj = set().slice(1, NOPE, HeadDim);
    let cfg = DualAttend {
        window,
        ratio: 1,
        scale,
        topk,
        ragged: step.is_some(),
        no_sinks: true,
    };
    let _ = ROPE;
    match step {
        Some(_) => {
            let swap = [1, 0, 2];
            let q = nope
                .permute(&swap)
                .matmul_rows(&to_latent)
                .permute(&swap)
                .concat(rope);
            let out = m.dual_attend_plain(cfg, [&q, swa, prefix, picked], step);
            out.slice(2, 0u64, LATENT)
                .permute(&swap)
                .matmul_rows(&v_proj)
                .permute(&swap)
        }
        None => {
            let swap = [0, 2, 1, 3];
            let to_lat = to_latent
                .reshape(vec![1u64.into(), Heads.into(), LATENT.into(), NOPE.into()])
                .expand(0, Seqs);
            let v_4d = v_proj
                .reshape(vec![
                    1u64.into(),
                    Heads.into(),
                    HeadDim.into(),
                    LATENT.into(),
                ])
                .expand(0, Seqs);
            let q = nope
                .permute(&swap)
                .matmul_rows(&to_lat)
                .permute(&swap)
                .concat(rope);
            let out = m.dual_attend_plain(cfg, [&q, swa, prefix, picked], None);
            out.slice(3, 0u64, LATENT)
                .permute(&swap)
                .matmul_rows(&v_4d)
                .permute(&swap)
        }
    }
}

/// Picks the key-read mode for layer `l`.
pub(crate) fn next_read<'a>(
    c: &Config,
    l: usize,
    keys: &Option<Tensor>,
    indexers: &mut std::slice::Iter<'a, Indexer>,
) -> Keys<'a> {
    let reused = keys.clone().filter(|_| !c.indexes(l as u64));
    match (reused, &c.index) {
        (Some(k), _) => Keys::Given(k),
        (None, None) => Keys::All,
        (None, Some(_)) => Keys::Pick(indexers.next().expect("an indexer per indexing layer")),
    }
}

/// Callback recording layer residual taps by executed and stored index.
pub(crate) type TapRec<'a> = &'a dyn Fn(usize, usize, &Tensor, &mut dyn FnMut(u64, &Tensor));

impl Pass<'_> {
    /// Wraps `body` in a region with optional outputs.
    pub(crate) fn region(
        &self,
        kind: Composite,
        picks: bool,
        save_kv: bool,
        body: impl FnOnce() -> (Tensor, Option<Tensor>, Option<Tensor>),
    ) -> (Tensor, Option<Tensor>, Option<Tensor>) {
        match (picks, save_kv) {
            (false, false) => {
                let [out] = self.m.composite(kind, || [body().0]);
                (out, None, None)
            }
            (true, false) => {
                let [out, keys] = self.m.composite(kind, || {
                    let (out, keys, _) = body();
                    [out, keys.expect("picked keys")]
                });
                (out, Some(keys), None)
            }
            (false, true) => {
                let [out, kv] = self.m.composite(kind, || {
                    let (out, _, kv) = body();
                    [out, kv.expect("kv bank")]
                });
                (out, None, Some(kv))
            }
            (true, true) => {
                let [out, keys, kv] = self.m.composite(kind, || {
                    let (out, keys, kv) = body();
                    [out, keys.expect("picked keys"), kv.expect("kv bank")]
                });
                (out, Some(keys), Some(kv))
            }
        }
    }

    /// Runs prelude, looped middle cycles, and coda layers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn trunk_looped<R: Routed>(
        &self,
        lp: LoopConfig,
        w: &MlaBody<R>,
        mut x: Tensor,
        axis: u32,
        indexers: &mut std::slice::Iter<'_, Indexer>,
        mut keys: Option<Tensor>,
        record_tap: TapRec<'_>,
        tap: &mut impl FnMut(u64, &Tensor),
    ) -> Tensor {
        let c = self.c;
        assert_eq!(
            lp.prelude + lp.layers + lp.coda,
            c.stack.layers,
            "loop regions must cover all layers"
        );
        assert!(lp.cycles >= 2 && lp.swa_window > 0, "invalid loop config");
        for l in 0..lp.prelude as usize {
            let read = next_read(c, l, &keys, indexers);
            let picks = matches!(read, Keys::Pick(_));
            let layer = || self.layer(w, l, l, &x, read, false);
            let (out, picked, _) = self.region(Composite::Layer, picks, false, layer);
            x = out;
            keys = picked.or(keys);
            record_tap(l, l, &x, tap);
        }
        let mut c0_kv = Vec::with_capacity(lp.layers as usize);
        let mut c0_keys = Vec::with_capacity(lp.layers as usize);
        let lp_len = lp.layers as usize;
        for cycle in 0..lp.cycles as usize {
            let cycle_in = x.clone();
            let beta = gate_beta(&cycle_in, &w.loop_gates[cycle]);
            for offset in 0..lp_len {
                let l = lp.prelude as usize + offset;
                let exec_l = lp.prelude as usize + cycle * lp_len + offset;
                if cycle == 0 {
                    let read = next_read(c, l, &keys, indexers);
                    let picks = matches!(read, Keys::Pick(_));
                    let layer = || self.layer(w, l, l, &x, read, true);
                    let (out, picked, kv) = self.region(Composite::Layer, picks, true, layer);
                    x = out;
                    keys = picked.or(keys);
                    c0_kv.push(kv.expect("cycle-0 kv bank"));
                    c0_keys.push(keys.clone().expect("cycle-0 picked keys"));
                } else {
                    let slot = c.stack.layers as usize + (cycle - 1) * lp_len + offset;
                    let read = Keys::Dual {
                        prefix: c0_kv[offset].clone(),
                        picked: c0_keys[offset].clone(),
                        window: lp.swa_window as u32,
                    };
                    let layer = || self.layer(w, l, slot, &x, read, false);
                    let (out, _, _) = self.region(Composite::Layer, false, false, layer);
                    x = out;
                }
                if offset + 1 < lp_len {
                    record_tap(exec_l, l, &x, tap);
                }
            }
            x = gate_mix(&cycle_in, &x, &beta, axis);
            let last_exec = lp.prelude as usize + (cycle + 1) * lp_len - 1;
            record_tap(last_exec, lp.loop_end() as usize - 1, &x, tap);
        }
        let coda_exec0 = lp.prelude as usize + lp.cycles as usize * lp_len;
        for l in lp.loop_end() as usize..w.attn.len() {
            let exec_l = coda_exec0 + (l - lp.loop_end() as usize);
            let read = next_read(c, l, &keys, indexers);
            let picks = matches!(read, Keys::Pick(_));
            let layer = || self.layer(w, l, l, &x, read, false);
            let (out, picked, _) = self.region(Composite::Layer, picks, false, layer);
            x = out;
            keys = picked.or(keys);
            record_tap(exec_l, l, &x, tap);
        }
        x
    }

    /// Runs cycle-1 dual-bank attention for forward or step.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_step(
        &self,
        cache_slot: usize,
        w: &Attention,
        [nope, rope, latent, shared]: [&Tensor; 4],
        (prefix, picked, window): (Tensor, Tensor, u32),
        topk: u32,
        scale: f32,
    ) -> Tensor {
        match &self.step {
            None => {
                let swa = latent
                    .concat(shared)
                    .reshape(rows([DimExpr::Const(1), LATENT + ROPE]));
                dual_absorbed(
                    self.m,
                    w,
                    [nope, rope],
                    [&swa, &prefix, &picked],
                    window,
                    topk,
                    scale,
                    None,
                )
            }
            Some((slots, caches)) => {
                let by = [*slots, self.positions];
                let kv_row = latent
                    .concat(shared)
                    .reshape(self.lead([DimExpr::Const(1), LATENT + ROPE]));
                let swa = kv_row.append(&caches[cache_slot].kv, by);
                dual_absorbed(
                    self.m,
                    w,
                    [nope, rope],
                    [&swa, &prefix, &picked],
                    window,
                    topk,
                    scale,
                    Some(by),
                )
            }
        }
    }
}
