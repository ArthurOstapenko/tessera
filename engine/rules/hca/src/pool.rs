//! Block-pooling kernels for hierarchical compressed attention (HCA).

use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Extent, Keeping, Kernel, KernelRef, Launch, Load, Ops, Shape, Source, Step, ZoneKind,
};

pub(crate) const POOL_THREADS: u32 = 128;
const POOL_STEPS: u32 = 7;
const POOL_HALF: u32 = 64;

/// Parallel full-block compressor for contiguous ragged prefill batches.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hca_pool_blocks(
    c_kv: Buf<F32>,
    c_sc: Buf<F32>,
    ape: Buf<F32>,
    norm: Buf<F32>,
    cos_t: Buf<F32>,
    sin_t: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut state_out: BufMut<F32>,
    seqs: u32,
    rows: u32,
    logical_ctx: u32,
    max_blocks: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    #[build] rope: u32,
    eps: f32,
) {
    let g = gid() / POOL_THREADS;
    if rows < ratio || logical_ctx < ratio {
        return;
    }
    let r_probe = g * ratio;
    if r_probe >= rows {
        return;
    }
    let s = slots[r_probe as u64];
    let p = positions[r_probe as u64];
    if s >= seqs || p >= logical_ctx {
        return;
    }
    let sub = p % ratio;
    let blk = p / ratio;
    if blk >= max_blocks || r_probe < sub {
        return;
    }
    let r0 = r_probe - sub;
    let base_p = blk * ratio;
    if r0 > rows - ratio || base_p > logical_ctx - ratio {
        return;
    }
    let mut red = shared::<f32>(POOL_THREADS);
    let mut bad = 0.0f32;
    for k in (lid()..ratio).by(POOL_THREADS) {
        if slots[(r0 + k) as u64] != s || positions[(r0 + k) as u64] != base_p + k {
            bad = 1.0f32;
        }
    }
    red[lid()] = bad;
    barrier();
    if lid() == 0 {
        let mut any = 0.0f32;
        for t in 0..POOL_THREADS {
            any += red[t];
        }
        red[0] = any;
    }
    barrier();
    if red[0] != 0.0f32 {
        return;
    }
    barrier();

    let half = rope / 2;
    let start = dim - rope;
    let slot_rows = max_blocks + 2 * ratio;
    let slot_base = s as u64 * slot_rows as u64 * dim as u64;
    let dst = slot_base + blk as u64 * dim as u64;

    // Norm and rope in shared memory, then per-thread global writes.
    let mut buf = shared::<f32>(dim);
    let mut partial_sq = 0.0f32;
    for d in (lid()..dim).by(POOL_THREADS) {
        let mut mg = f32::NEG_INFINITY;
        let mut sum_e = 0.0f32;
        let mut acc = 0.0f32;
        for k in 0..ratio {
            let o = k as u64 * dim as u64 + d as u64;
            let at = r0 as u64 * dim as u64 + o;
            let v = c_sc[at] + ape[o];
            let m_new = max(mg, v);
            let corr = exp(mg - m_new);
            let e = exp(v - m_new);
            sum_e = sum_e * corr + e;
            acc = acc * corr + e * c_kv[at];
            mg = m_new;
        }
        let pooled = acc / sum_e;
        buf[d] = pooled;
        partial_sq += pooled * pooled;
    }
    red[lid()] = partial_sq;
    barrier();
    if lid() == 0 {
        let mut tot = 0.0f32;
        for t in 0..POOL_THREADS {
            tot += red[t];
        }
        red[0] = tot;
    }
    barrier();
    let inv = rsqrt(red[0] / dim as f32 + eps);
    let row = (blk * ratio) as u64 * half as u64;
    // One pass: norm plain dims, rotate rope pairs.
    for j in (lid()..start + half).by(POOL_THREADS) {
        if j < start {
            buf[j] = buf[j] * inv * norm[j as u64];
        } else {
            let pr = j - start;
            let a = start + 2 * pr;
            let x0 = buf[a] * inv * norm[a as u64];
            let x1 = buf[a + 1] * inv * norm[(a + 1) as u64];
            let cs = cos_t[row + pr as u64];
            let sn = sin_t[row + pr as u64];
            buf[a] = x0 * cs - x1 * sn;
            buf[a + 1] = x1 * cs + x0 * sn;
        }
    }
    barrier();
    for d in (lid()..dim).by(POOL_THREADS) {
        state_out[dst + d as u64] = buf[d];
    }
}

/// Cooperative block compressor for whole-sequence and ragged modes.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hca_pool<const RAGGED: bool>(
    c_kv: Buf<F32>,
    c_sc: Buf<F32>,
    ape: Buf<F32>,
    norm: Buf<F32>,
    cos_t: Buf<F32>,
    sin_t: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    state_in: Buf<F32>,
    mut state_out: BufMut<F32>,
    mut comp_out: BufMut<F32>,
    seqs: u32,
    rows: u32,
    logical_ctx: u32,
    max_blocks: u32,
    copy_state: u32,
    copy_comp: u32,
    skip_full: u32,
    #[build] ratio: u32,
    #[build] dim: u32,
    #[build] rope: u32,
    eps: f32,
) {
    let group = gid() / POOL_THREADS;
    let total_groups = if RAGGED { seqs } else { seqs * max_blocks };
    if group >= total_groups {
        return;
    }
    let half = rope / 2;
    let start = dim - rope;
    let mut red = shared::<f32>(POOL_THREADS);
    let mut buf = shared::<f32>(dim);
    let slot_rows = max_blocks + 2 * ratio;
    let slot_elems = slot_rows * dim;
    let slot_base = group as u64 * slot_elems as u64;
    // Thread d % POOL_THREADS owns column d of every state row.
    if RAGGED && copy_state != 0 {
        for sr in 0..slot_rows {
            for d in (lid()..dim).by(POOL_THREADS) {
                let i = slot_base + sr as u64 * dim as u64 + d as u64;
                state_out[i] = state_in[i];
            }
        }
    }
    let iters = if RAGGED { rows } else { 1u32 };
    let mut skip_until = 0u32;
    for r in 0..iters {
        let mut fire = !RAGGED;
        let mut blk = if RAGGED { 0u32 } else { group % max_blocks };
        let s = if RAGGED { group } else { group / max_blocks };
        if !RAGGED && (blk + 1) * ratio > rows {
            fire = false;
        }
        if RAGGED && r >= skip_until && slots[r as u64] == group {
            let p = positions[r as u64];
            if p < logical_ctx {
                let sub = p % ratio;
                blk = p / ratio;
                let mut skipped = false;
                if skip_full != 0
                    && sub == 0
                    && blk < max_blocks
                    && rows >= ratio
                    && r <= rows - ratio
                    && logical_ctx >= ratio
                    && p <= logical_ctx - ratio
                {
                    let mut bad = 0.0f32;
                    for k in (lid()..ratio).by(POOL_THREADS) {
                        if slots[(r + k) as u64] != group || positions[(r + k) as u64] != p + k {
                            bad = 1.0f32;
                        }
                    }
                    red[lid()] = bad;
                    barrier();
                    if lid() == 0 {
                        let mut any = 0.0f32;
                        for t in 0..POOL_THREADS {
                            any += red[t];
                        }
                        red[0] = any;
                    }
                    barrier();
                    if red[0] == 0.0f32 {
                        skip_until = r + ratio;
                        skipped = true;
                    }
                    barrier();
                }
                if !skipped {
                    let kv_dst = slot_base + ((max_blocks + sub) as u64 * dim as u64);
                    let sc_dst = slot_base + ((max_blocks + ratio + sub) as u64 * dim as u64);
                    let src = r as u64 * dim as u64;
                    for d in (lid()..dim).by(POOL_THREADS) {
                        state_out[kv_dst + d as u64] = c_kv[src + d as u64];
                        state_out[sc_dst + d as u64] = c_sc[src + d as u64];
                    }
                    barrier();
                    if sub + 1 == ratio && blk < max_blocks {
                        fire = true;
                    }
                }
            }
        }
        if fire {
            let dst = if RAGGED {
                slot_base + (blk as u64 * dim as u64)
            } else {
                group as u64 * dim as u64
            };
            let mut partial_sq = 0.0f32;
            for d in (lid()..dim).by(POOL_THREADS) {
                let mut pooled = 0.0f32;
                if RAGGED {
                    let kv_at = slot_base + max_blocks as u64 * dim as u64 + d as u64;
                    let sc_at = kv_at + ratio as u64 * dim as u64;
                    let mut mg = state_out[sc_at] + ape[d as u64];
                    for k in 1..ratio {
                        let o = k as u64 * dim as u64;
                        let v = state_out[sc_at + o] + ape[o + d as u64];
                        if v > mg {
                            mg = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    let mut acc = 0.0f32;
                    for k in 0..ratio {
                        let o = k as u64 * dim as u64;
                        let e = exp(state_out[sc_at + o] + ape[o + d as u64] - mg);
                        sum_e += e;
                        acc += e * state_out[kv_at + o];
                    }
                    pooled = acc / sum_e;
                } else {
                    let at = (s as u64 * rows as u64 + (blk * ratio) as u64) * dim as u64;
                    let mut mg = c_sc[at + d as u64] + ape[d as u64];
                    for k in 1..ratio {
                        let o = k as u64 * dim as u64 + d as u64;
                        let v = c_sc[at + o] + ape[o];
                        if v > mg {
                            mg = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    let mut acc = 0.0f32;
                    for k in 0..ratio {
                        let o = k as u64 * dim as u64 + d as u64;
                        let e = exp(c_sc[at + o] + ape[o] - mg);
                        sum_e += e;
                        acc += e * c_kv[at + o];
                    }
                    pooled = acc / sum_e;
                }
                buf[d] = pooled;
                partial_sq += pooled * pooled;
            }
            red[lid()] = partial_sq;
            barrier();
            for level in 0..POOL_STEPS {
                let span = POOL_HALF >> level;
                if lid() < span {
                    red[lid()] += red[lid() + span];
                }
                barrier();
            }
            let inv = rsqrt(red[0] / dim as f32 + eps);
            barrier();
            let row = (blk * ratio) as u64 * half as u64;
            for j in (lid()..start + half).by(POOL_THREADS) {
                if j < start {
                    buf[j] = buf[j] * inv * norm[j as u64];
                } else {
                    let pr = j - start;
                    let a = start + 2 * pr;
                    let x0 = buf[a] * inv * norm[a as u64];
                    let x1 = buf[a + 1] * inv * norm[(a + 1) as u64];
                    let cs = cos_t[row + pr as u64];
                    let sn = sin_t[row + pr as u64];
                    buf[a] = x0 * cs - x1 * sn;
                    buf[a + 1] = x1 * cs + x0 * sn;
                }
            }
            barrier();
            for d in (lid()..dim).by(POOL_THREADS) {
                if RAGGED {
                    state_out[dst + d as u64] = buf[d];
                } else {
                    comp_out[dst + d as u64] = buf[d];
                }
            }
            barrier();
        }
    }
    if RAGGED && copy_comp != 0 {
        let comp_base = group as u64 * (max_blocks * dim) as u64;
        for b in 0..max_blocks {
            for d in (lid()..dim).by(POOL_THREADS) {
                let o = b as u64 * dim as u64 + d as u64;
                comp_out[comp_base + o] = state_out[slot_base + o];
            }
        }
    }
}

/// Parallel full-block prefill step for ragged HCA.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = self.0.sizes(),
    work = self.0.work(),
    runs_on = self.0.zone,
    accepts = blocks_accepts,
    emits = pool_emits,
    source = blocks_source(self),
    launches = blocks_launches,
    shape = Shape::grid((self.groups().max(1), 1), POOL_THREADS as usize),
    load = blocks_load,
    load_key = self.0.key(),
    unproven,
)]
pub(crate) struct HcaPoolBlocksStep(pub(crate) HcaPoolStep);

impl HcaPoolBlocksStep {
    fn name(&self) -> &'static str {
        if self.0.zone == ZoneKind::Cpu {
            "cpu_hca_pool_blocks"
        } else {
            "hca_pool_blocks"
        }
    }

    fn groups(&self) -> usize {
        if self.0.max_blocks == 0 {
            0
        } else {
            self.0.rows.most().div_ceil(self.0.ratio)
        }
    }
}

fn blocks_accepts(_: &HcaPoolBlocksStep, input: usize, form: &dyn Stored) -> bool {
    let want = match input {
        6 | 7 => "u32",
        _ => "f32",
    };
    form.name() == want
}

fn blocks_source(k: &HcaPoolBlocksStep) -> Source {
    let [r, d, rp] = [k.0.ratio as u32, k.0.dim as u32, k.0.rope as u32];
    let body = hca_pool_blocks_ir(r, d, rp);
    let entry = format!("plan_hca_pool_blocks_{r}_{d}_{rp}");
    Source::named(body, entry)
}

fn blocks_launches(k: &HcaPoolBlocksStep, step: &Step) -> Vec<Launch> {
    let n_groups = k.groups();
    if n_groups == 0 {
        return Vec::new();
    }
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.read(8),
        Arg::count(k.0.seqs),
        Arg::size(k.0.rows),
        Arg::size(k.0.live_ctx),
        Arg::count(k.0.max_blocks),
        Arg::value(&k.0.eps),
    ];
    let shape = Shape::grid((n_groups, 1), POOL_THREADS as usize);
    vec![Launch { args, shape }]
}

fn blocks_load(k: &HcaPoolBlocksStep, _: usize) -> Option<Load> {
    let groups = k.groups();
    if groups == 0 {
        return None;
    }
    let bytes = (k.0.rows.most() * k.0.dim * 4 * 2) as f64;
    Some(Load {
        threads: groups * POOL_THREADS as usize,
        group: POOL_THREADS as usize,
        trips: k.0.ratio as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (groups * k.0.dim * 4) as f64,
        ..Default::default()
    })
}

/// Block-pooling step for HCA.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = self.sizes(),
    work = self.work(),
    runs_on = self.zone,
    accepts = pool_accepts,
    emits = pool_emits,
    source = pool_source(self),
    launches = pool_launches,
    commit = pool_commit,
    shape = Shape::grid((self.groups().max(1), 1), POOL_THREADS as usize),
    load = pool_load,
    load_key = self.key(),
    unproven,
)]
pub(crate) struct HcaPoolStep {
    pub(crate) zone: ZoneKind,
    pub(crate) ragged: bool,
    pub(crate) keeping: Keeping,
    pub(crate) skip_full: bool,
    pub(crate) seqs: usize,
    pub(crate) rows: Extent,
    pub(crate) live_ctx: Extent,
    pub(crate) max_blocks: usize,
    pub(crate) ratio: usize,
    pub(crate) dim: usize,
    pub(crate) rope: usize,
    pub(crate) eps: f32,
}

pub(crate) fn step_name(zone: ZoneKind, ragged: bool, names: [&'static str; 4]) -> &'static str {
    names[usize::from(zone == ZoneKind::Cpu) * 2 + usize::from(ragged)]
}

impl HcaPoolStep {
    fn sizes(&self) -> Vec<usize> {
        vec![
            self.seqs,
            self.rows.most(),
            self.max_blocks.max(1),
            self.dim,
        ]
    }

    fn work(&self) -> usize {
        self.rows.most() * self.dim
    }

    fn key(&self) -> u64 {
        let shape = (self.seqs, self.rows, self.live_ctx, self.max_blocks);
        let k = (
            self.ratio,
            self.dim,
            self.rope,
            self.keeping as u8,
            self.skip_full,
        );
        tessera_lower::load_key((shape, k))
    }

    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "hca_pool",
                "hca_pool_rows",
                "cpu_hca_pool",
                "cpu_hca_pool_rows",
            ],
        )
    }

    fn groups(&self) -> usize {
        if self.ragged {
            self.seqs
        } else {
            self.seqs * self.max_blocks
        }
    }
}

fn pool_accepts(k: &HcaPoolStep, input: usize, form: &dyn Stored) -> bool {
    let want = match (k.ragged, input) {
        (true, 6 | 7) => "u32",
        _ => "f32",
    };
    form.name() == want
}

fn pool_emits<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn pool_commit(k: &HcaPoolStep) -> Option<KernelRef> {
    k.keeping.twin(|keeping| HcaPoolStep {
        keeping,
        skip_full: false,
        ..*k
    })
}

fn pool_source(k: &HcaPoolStep) -> Source {
    let [r, d, rp] = [k.ratio as u32, k.dim as u32, k.rope as u32];
    let body = if k.ragged {
        hca_pool_ir::<true>(r, d, rp)
    } else {
        hca_pool_ir::<false>(r, d, rp)
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!("plan_hca_pool_{mode}_{r}_{d}_{rp}");
    Source::named(body, entry)
}

fn pool_launches(k: &HcaPoolStep, step: &Step) -> Vec<Launch> {
    let n_groups = k.groups();
    if n_groups == 0 {
        return Vec::new();
    }
    let copy_state = usize::from(k.ragged && k.keeping == Keeping::Peeks);
    let copy_comp = usize::from(k.ragged && k.keeping == Keeping::Peeks);
    let skip_full = usize::from(k.ragged && k.skip_full);
    let state_in = if k.ragged {
        step.read(step.reads.len() - 1)
    } else {
        step.read(0)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        if k.ragged { step.read(6) } else { step.read(0) },
        if k.ragged { step.read(7) } else { step.read(0) },
        state_in,
        if k.ragged {
            k.keeping.keep(step)
        } else {
            step.out()
        },
        step.out(),
        Arg::count(k.seqs),
        if k.ragged {
            Arg::size(k.keeping.rows(k.rows))
        } else {
            Arg::size(k.rows)
        },
        Arg::size(k.live_ctx),
        Arg::count(k.max_blocks),
        Arg::count(copy_state),
        Arg::count(copy_comp),
        Arg::count(skip_full),
        Arg::value(&k.eps),
    ];
    let shape = Shape::grid((n_groups, 1), POOL_THREADS as usize);
    vec![Launch { args, shape }]
}

fn pool_load(k: &HcaPoolStep, _: usize) -> Option<Load> {
    let groups = k.groups();
    if groups == 0 {
        return None;
    }
    let threads = groups * POOL_THREADS as usize;
    let trips = if k.ragged { k.rows.most() } else { 1 } as f64;
    let bytes = (k.rows.most() * k.dim * 4 * 2) as f64;
    Some(Load {
        threads,
        group: POOL_THREADS as usize,
        trips,
        trip: Ops::default(),
        reads: vec![bytes],
        written: bytes,
        ..Default::default()
    })
}
