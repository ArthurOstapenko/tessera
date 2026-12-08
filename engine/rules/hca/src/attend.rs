//! Shared-softmax MQA attention kernel for hierarchical compressed attention (HCA).

use crate::pool::step_name;
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Extent, Kernel, Launch, Load, Ops, Shape, Source, Step, ZoneKind};

pub(crate) const ATTN_THREADS: u32 = 256;
const ATTN_STEPS: u32 = 8;
const ATTN_HALF: u32 = 128;

/// Picks how many Q heads share each KV read.
pub(crate) fn head_group(heads: usize, rows_most: usize) -> usize {
    if heads >= 8 && rows_most >= 4 {
        8
    } else if heads >= 4 {
        4
    } else {
        1
    }
}

/// Shared-softmax MQA attention over compressed blocks, SWA keys, sinks.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn hca_attend<const RAGGED: bool>(
    #[form(q_form)] q: Buf<Dyn>,
    #[form(swa_form)] swa: Buf<Dyn>,
    comp: Buf<F32>,
    sinks: Buf<F32>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    seqs: u32,
    total_rows: u32,
    ctx: u32,
    max_blocks: u32,
    comp_stride: u32,
    heads: u32,
    head_groups: u32,
    #[build] ratio: u32,
    #[build] window: u32,
    #[build] dim: u32,
    #[build] hg: usize,
    scale: f32,
    #[build] q_form: &'static dyn Stored,
    #[build] swa_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let group = gid() / ATTN_THREADS;
    let row = group / head_groups;
    let hg_idx = group % head_groups;
    let limit = if RAGGED { total_rows } else { seqs * ctx };
    if row >= limit {
        return;
    }
    let h0 = hg_idx * hg as u32;
    let d0 = lid();
    let d1 = lid() + ATTN_THREADS;
    let d0_ok = d0 < dim;
    let d1_ok = d1 < dim;

    let s = if RAGGED { slots[row as u64] } else { row / ctx };
    let p = if RAGGED {
        positions[row as u64]
    } else {
        row % ctx
    };
    if RAGGED && (s >= seqs || p >= ctx) {
        for h in (0..hg as u32).unroll(hg as u32) {
            let qh = h0 + h;
            if qh < heads {
                let q_off = (row as u64 * heads as u64 + qh as u64) * dim as u64;
                if d0_ok {
                    out[q_off + d0 as u64] = 0.0f32;
                }
                if d1_ok {
                    out[q_off + d1 as u64] = 0.0f32;
                }
            }
        }
        return;
    }

    let mut q0 = local::<f32>(hg);
    let mut q1 = local::<f32>(hg);
    let mut acc0 = local::<f32>(hg);
    let mut acc1 = local::<f32>(hg);
    let mut m = local::<f32>(hg);
    let mut l = local::<f32>(hg);
    for h in (0..hg as u32).unroll(hg as u32) {
        let qh = h0 + h;
        let idx = h as usize;
        if qh < heads {
            let q_off = (row as u64 * heads as u64 + qh as u64) * dim as u64;
            q0[idx] = if d0_ok { q[q_off + d0 as u64] } else { 0.0f32 };
            q1[idx] = if d1_ok { q[q_off + d1 as u64] } else { 0.0f32 };
            m[idx] = sinks[qh as u64];
            l[idx] = 1.0f32;
        } else {
            q0[idx] = 0.0f32;
            q1[idx] = 0.0f32;
            m[idx] = 0.0f32;
            l[idx] = 1.0f32;
        }
        acc0[idx] = 0.0f32;
        acc1[idx] = 0.0f32;
    }

    let mut red = shared::<f32>(hg as u32 * ATTN_THREADS);
    let raw_comp = (p + 1) / ratio;
    let n_comp = if raw_comp < max_blocks {
        raw_comp
    } else {
        max_blocks
    };
    let lo = if p + 1 > window { p + 1 - window } else { 0 };
    let n_swa = p + 1 - lo;
    let comp_base = s as u64 * comp_stride as u64 * dim as u64;

    for idx in 0..(n_comp + n_swa) {
        let is_comp = idx < n_comp;
        let t = if is_comp { 0u32 } else { lo + (idx - n_comp) };
        let k_off = if is_comp {
            comp_base + idx as u64 * dim as u64
        } else if RAGGED {
            kept_row(s, t) as u64 * dim as u64
        } else {
            (s as u64 * ctx as u64 + t as u64) * dim as u64
        };
        let kv0 = if d0_ok {
            if is_comp {
                comp[k_off + d0 as u64]
            } else {
                swa[k_off + d0 as u64]
            }
        } else {
            0.0f32
        };
        let kv1 = if d1_ok {
            if is_comp {
                comp[k_off + d1 as u64]
            } else {
                swa[k_off + d1 as u64]
            }
        } else {
            0.0f32
        };
        for h in (0..hg as u32).unroll(hg as u32) {
            let hi = h as usize;
            red[h * ATTN_THREADS + lid()] = q0[hi] * kv0 + q1[hi] * kv1;
        }
        barrier();
        for level in 0..ATTN_STEPS {
            let span = ATTN_HALF >> level;
            if lid() < span {
                for h in (0..hg as u32).unroll(hg as u32) {
                    let base = h * ATTN_THREADS;
                    red[base + lid()] += red[base + lid() + span];
                }
            }
            barrier();
        }
        for h in (0..hg as u32).unroll(hg as u32) {
            let hi = h as usize;
            let dot = red[h * ATTN_THREADS] * scale;
            let m_new = max(m[hi], dot);
            let corr = exp(m[hi] - m_new);
            let pr = exp(dot - m_new);
            m[hi] = m_new;
            l[hi] = l[hi] * corr + pr;
            acc0[hi] = acc0[hi] * corr + pr * kv0;
            acc1[hi] = acc1[hi] * corr + pr * kv1;
        }
        barrier();
    }

    for h in (0..hg as u32).unroll(hg as u32) {
        let qh = h0 + h;
        if qh < heads {
            let hi = h as usize;
            let inv = if l[hi] > 0.0 { 1.0 / l[hi] } else { 0.0 };
            let q_off = (row as u64 * heads as u64 + qh as u64) * dim as u64;
            if d0_ok {
                out[q_off + d0 as u64] = acc0[hi] * inv;
            }
            if d1_ok {
                out[q_off + d1 as u64] = acc1[hi] * inv;
            }
        }
    }
}

/// Shared-softmax MQA HCA attention step.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = self.name(),
    sizes = [self.seqs, self.total_rows.most(), self.heads, self.dim],
    work = self.total_rows.most() * self.heads * self.dim,
    runs_on = self.zone,
    accepts = attn_accepts,
    emits = attn_emits,
    source = attn_source(self),
    launches = attn_launches,
    shape = Shape::grid((self.groups().max(1), 1), ATTN_THREADS as usize),
    load = attn_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.live_ctx, self.context, self.max_blocks, self.comp_stride, self.heads, self.hg, self.ratio, self.window, self.dim, self.swa_sparse), (self.swa_kept.name(), self.q_form.name(), self.swa_form.name(), self.out_form.name()))),
    unproven,
)]
pub(crate) struct HcaAttendStep {
    pub(crate) zone: ZoneKind,
    pub(crate) ragged: bool,
    pub(crate) seqs: usize,
    pub(crate) total_rows: Extent,
    pub(crate) live_ctx: Extent,
    pub(crate) context: usize,
    pub(crate) max_blocks: usize,
    pub(crate) comp_stride: usize,
    pub(crate) heads: usize,
    pub(crate) hg: usize,
    pub(crate) ratio: usize,
    pub(crate) window: usize,
    pub(crate) dim: usize,
    pub(crate) scale: f32,
    pub(crate) swa_kept: &'static dyn Layout,
    pub(crate) swa_sparse: bool,
    pub(crate) q_form: &'static dyn Stored,
    pub(crate) swa_form: &'static dyn Stored,
    pub(crate) out_form: &'static dyn Stored,
}

impl HcaAttendStep {
    fn name(&self) -> &'static str {
        step_name(
            self.zone,
            self.ragged,
            [
                "hca_attend",
                "hca_attend_rows",
                "cpu_hca_attend",
                "cpu_hca_attend_rows",
            ],
        )
    }

    fn head_groups(&self) -> usize {
        self.heads.div_ceil(self.hg)
    }

    fn groups(&self) -> usize {
        self.total_rows.most() * self.head_groups()
    }
}

fn attn_emits(k: &HcaAttendStep, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn attn_accepts(k: &HcaAttendStep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.q_form.name(),
        1 => form.name() == k.swa_form.name(),
        2 | 3 => form.name() == "f32",
        4 | 5 => !k.ragged || form.name() == "u32",
        6 => k.ragged && form.name() == "f32",
        _ => false,
    }
}

fn attn_source(k: &HcaAttendStep) -> Source {
    let [r, w, d] = [k.ratio as u32, k.window as u32, k.dim as u32];
    let body = if k.ragged {
        kept::attach(
            hca_attend_ir::<true>(r, w, d, k.hg, k.q_form, k.swa_form, k.out_form),
            k.swa_kept,
        )
    } else {
        kept::attach(
            hca_attend_ir::<false>(r, w, d, k.hg, k.q_form, k.swa_form, k.out_form),
            kept::DENSE,
        )
    };
    let mode = if k.ragged { "rows" } else { "seq" };
    let entry = format!(
        "plan_hca_attend_{mode}_g{}_{}_{}_{}_{}_{}_{}_{}",
        k.hg,
        k.swa_kept.name(),
        k.q_form.name(),
        k.swa_form.name(),
        k.out_form.name(),
        r,
        w,
        d
    );
    Source::named(body, entry)
}

fn attn_launches(k: &HcaAttendStep, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        if k.ragged { step.read(4) } else { step.read(0) },
        if k.ragged { step.read(5) } else { step.read(0) },
        step.out(),
    ];
    if k.ragged {
        args.extend(step.kept_for(k.swa_kept, !k.swa_sparse));
    }
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
        Arg::count(k.max_blocks),
        Arg::count(k.comp_stride),
        Arg::count(k.heads),
        Arg::count(k.head_groups()),
        Arg::value(&k.scale),
    ]);
    let kept = if k.ragged { k.swa_kept } else { kept::DENSE };
    args.extend(
        kept.values(k.seqs, k.context)
            .into_iter()
            .map(|v| Arg::count(v as usize)),
    );
    let shape = Shape::grid((k.groups().max(1), 1), ATTN_THREADS as usize);
    vec![Launch { args, shape }]
}

fn attn_load(k: &HcaAttendStep, _: usize) -> Option<Load> {
    let groups = k.groups().max(1);
    let keys = (k.max_blocks + k.window) as f64;
    let rows = k.total_rows.most() as f64;
    let bytes = rows * k.head_groups() as f64 * keys * k.dim as f64 * 4.0;
    Some(Load {
        threads: groups * ATTN_THREADS as usize,
        group: ATTN_THREADS as usize,
        trips: keys,
        trip: Ops::default(),
        reads: vec![bytes],
        written: rows * k.heads as f64 * k.dim as f64 * 4.0,
        ..Default::default()
    })
}
