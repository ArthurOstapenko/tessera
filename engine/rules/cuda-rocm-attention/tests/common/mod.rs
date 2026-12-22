//! Graph builders and knob helpers for attention tests.
#![allow(dead_code)]
use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{DType, DimName, Graph, Mask, Port, Qsa, Role, TensorType};
use tessera_lower::{Device, Plan, Settings, lower};
pub use tessera_rule_cases::testing::*;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{OutGate, Ragged, Relative, Sinks, ragged};

pub const REL_DIM: DimName = DimName::named("RelDim");
pub const REL_WIN: DimName = DimName::named("RelWin");

#[derive(Clone, Copy, Debug)]
pub struct RaggedCase(
    pub u64,
    pub u64,
    pub u64,
    pub u64,
    pub u64,
    pub Mask,
    pub u8,
    pub u64,
    pub bool,
);

fn port(role: Role, dims: &[DimName], dt: DType) -> Port {
    let sh = tessera_graph::Shape(dims.iter().map(|&d| d.into()).collect());
    let ty = TensorType::new(sh, dt);
    Port { role, ty }
}

pub fn f32_port(dims: &[DimName]) -> Port {
    port(Role::Tokens, dims, DType::F32)
}

pub fn u32_port(role: Role, dims: &[DimName]) -> Port {
    port(role, dims, DType::U32)
}

/// QSA settings with no M-RoPE or block cache.
pub fn qsa_cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    }
}

/// Clones `base` and parses every knob override in `specs`.
pub fn with_knobs(base: &Device, specs: &[&str]) -> Device {
    tuned(base, specs)
}

/// Uploads page tables of `plan`, in reverse order if `rev`.
pub fn upload_tables(runner: &mut dyn tessera_run::Run, plan: &Plan, rev: bool) {
    for slot in [plan.table, plan.index_table].into_iter().flatten() {
        let mut ids: Vec<u32> = (0..slot.len as u32).collect();
        if rev {
            ids.reverse();
        }
        let pages: Vec<u8> = ids.into_iter().flat_map(u32::to_le_bytes).collect();
        runner.held_mut().upload(slot, &pages).unwrap();
    }
}

/// Causal kept KV with 24 heads and 8 KV heads.
fn kept_spec(seqs: u64, context: u64, max_rows: u64, head_dim: u64) -> Ragged {
    Ragged {
        seqs,
        context,
        max_rows,
        heads: 24,
        kv_heads: 8,
        head_dim,
        mask: Mask::Causal,
        kept: true,
        rows_scale: 1,
        sinks: None,
        relative: None,
        gate: None,
        picks: None,
    }
}

/// Ragged attention with optional kept KV, sinks, and relative bias.
pub fn ragged_graph(c: RaggedCase, kept: bool, rows_cap: u64) -> Graph {
    let RaggedCase(seqs, context, heads, kv_heads, head_dim, mask, sinks, window, projected) = c;
    ragged(&Ragged {
        heads,
        kv_heads,
        mask,
        kept,
        sinks: match sinks {
            0 => None,
            1 => Some(Sinks::PerHead),
            _ => Some(Sinks::PerRow),
        },
        relative: match (window, projected) {
            (0, _) => None,
            (_, true) => Some(Relative::Projected(window)),
            (_, false) => Some(Relative::Given(window)),
        },
        ..kept_spec(seqs, context, rows_cap, head_dim)
    })
}

/// Kept KV attention over `picks` listed keys per row.
pub fn picked_graph(seqs: u64, ctx: u64, heads: u64, kv_heads: u64, dim: u64, picks: u64) -> Graph {
    ragged(&Ragged {
        heads,
        kv_heads,
        picks: Some(picks),
        ..kept_spec(seqs, ctx, 64, dim)
    })
}

/// Two-slot decode whose output takes a gate.
pub fn gated_graph(ctx: u64, heads: u64, kv_heads: u64, dim: u64, sliced: bool) -> Graph {
    let gate = if sliced {
        OutGate::SlicedSigmoid
    } else {
        OutGate::Plain
    };
    ragged(&Ragged {
        heads,
        kv_heads,
        kept: false,
        gate: Some(gate),
        ..kept_spec(2, ctx, 16, dim)
    })
}

/// A GB10-like integrated GPU.
pub fn igpu() -> Platform {
    Platform {
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
        ..test_platform("cuda", "sm_121", 96 * 1024)
    }
}

/// The live `backend` GPU settings, if `picked()` names it.
pub fn live(backend: Backend) -> Option<Settings> {
    if picked() != Some(backend) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// Live GPU platform, read by opening a plan of `g`.
pub fn live_platform(settings: &Settings, g: &Graph, sizes: &[(DimName, u64)]) -> Platform {
    let probe = lower(g, 0, sizes, &Device::guess(settings)).unwrap();
    open(probe, settings).unwrap().platform()
}

/// Kept-KV attention over `seqs` slots.
pub fn kept_graph_seqs(s: u64, m: Mask, c: u64, r: u64, d: u64, sunk: bool) -> Graph {
    ragged(&Ragged {
        mask: m,
        sinks: sunk.then_some(Sinks::PerRow),
        ..kept_spec(s, c, r, d)
    })
}

/// Kept-KV attention with `2 * Rows` query/KV tokens.
pub fn doubled_kept_graph(seqs: u64, ctx: u64, rows: u64, dim: u64) -> Graph {
    ragged(&Ragged {
        rows_scale: 2,
        ..kept_spec(seqs, ctx, rows, dim)
    })
}
