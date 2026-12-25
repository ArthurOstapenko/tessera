//! Writes rows into kept rows by slot and position.

use crate::Kernel;
use crate::Step;
use crate::form::{Load as Stored, U8_FORM, U32_FORM, plain, plan_entry, writable};
use crate::tree::{T, Tree};
use crate::{Arg, Launch, Load, Needs, Ops, Shape, Source};
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;

/// Row `r` lands in its slot's kept row.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] wide: bool,
    #[build] shift: u32,
) {
    if wide {
        let quads = width / 4;
        if gid() >= rows * quads {
            return;
        }
        let r = if shift > 0 {
            gid() >> shift
        } else {
            gid() / quads
        };
        let j4 = if shift > 0 {
            gid() & ((1u32 << shift) - 1)
        } else {
            gid() % quads
        };
        // Only the last of repeated rows writes.
        if r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64]
        {
            return;
        }
        let dst =
            kept_row(slots[r as u64], positions[r as u64]) as u64 * width as u64 + j4 as u64 * 4u64;
        let v = x.load4(gid() as u64 * 4u64);
        out.store4(dst, F32x4::new(v.x, v.y, v.z, v.w));
    } else {
        if gid() >= rows * width {
            return;
        }
        let r = gid() / width;
        let j = gid() % width;
        // Only the last of repeated rows writes.
        if r + 1u32 < rows
            && slots[(r + 1u32) as u64] == slots[r as u64]
            && positions[(r + 1u32) as u64] == positions[r as u64]
        {
            return;
        }
        let at = kept_row(slots[r as u64], positions[r as u64]) as u64 * width as u64 + j as u64;
        out[at] = x[gid() as u64];
    }
}

/// Quantizes rows into MLA INT4 or group-32 INT4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_int4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
    #[build] rope: bool,
    #[build] interleaved: bool,
) {
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    // Only the last of repeated rows writes.
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src_row = r as u64 * (groups as u64 * 32u64 + if rope { 64u64 } else { 0u64 });
    let dst_row = kept_row(slots[r as u64], positions[r as u64]) as u64
        * (groups as u64 * 18u64 + if rope { 128u64 } else { 0u64 });
    let lat_at = src_row + g as u64 * 32u64;
    let mut vals = [0.0f32; 32];
    let mut neg_lo = 0.0f32;
    let mut hi = 0.0f32;
    for j in 0..32u32 {
        let v = x[lat_at + j as u64];
        vals[j as usize] = v;
        neg_lo = max(neg_lo, -v);
        hi = max(hi, v);
    }
    let raw = if neg_lo >= hi {
        max(neg_lo / 8.0f32, hi / 7.0f32)
    } else {
        -max(hi / 8.0f32, neg_lo / 7.0f32)
    };
    let s_bits = to_f16(raw);
    let scale = s_bits.f16(0u32);
    let inv = if scale == 0.0f32 {
        0.0f32
    } else {
        1.0f32 / scale
    };
    let s_at = if interleaved {
        dst_row + g as u64 * 18u64
    } else {
        dst_row + groups as u64 * 16u64 + g as u64 * 2u64
    };
    out[s_at] = s_bits & 0xffu32;
    out[s_at + 1u64] = (s_bits >> 8u32) & 0xffu32;
    let c_at = if interleaved {
        dst_row + g as u64 * 18u64 + 2u64
    } else {
        dst_row + g as u64 * 16u64
    };
    for j in 0..16u32 {
        let q0 = clamp(vals[(j * 2u32) as usize] * inv + 8.5f32, 0.0f32, 15.0f32) as u32;
        let q1 = clamp(
            vals[(j * 2u32 + 1u32) as usize] * inv + 8.5f32,
            0.0f32,
            15.0f32,
        ) as u32;
        out[c_at + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
    if rope {
        let r_src = src_row + 512u64 + g as u64 * 4u64;
        let r_dst = dst_row + 288u64 + g as u64 * 8u64;
        for w in 0..2u32 {
            let s = r_src + w as u64 * 2u64;
            let p = bf16_pair(x[s + 1u64], x[s]);
            for b in 0..4u32 {
                out[r_dst + w as u64 * 4u64 + b as u64] = (p >> (b * 8u32)) & 0xffu32;
            }
        }
    }
}

/// Quantizes rows into headless group-16 NVFP4 kept rows.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn scatter_nvfp4(
    #[form(in_form)] x: Buf<Dyn>,
    slots: Buf<U32>,
    positions: Buf<U32>,
    mut out: BufMut<U8>,
    rows: u32,
    groups: u32,
    #[build] in_form: &'static dyn Stored,
) {
    if gid() >= rows * groups {
        return;
    }
    let r = gid() / groups;
    let g = gid() % groups;
    // Only the last of repeated rows writes.
    if r + 1u32 < rows
        && slots[(r + 1u32) as u64] == slots[r as u64]
        && positions[(r + 1u32) as u64] == positions[r as u64]
    {
        return;
    }
    let src = (r as u64 * groups as u64 + g as u64) * 16u64;
    let dst = kept_row(slots[r as u64], positions[r as u64]) as u64 * groups as u64 * 9u64
        + g as u64 * 9u64;
    let mut vals = [0.0f32; 16];
    let mut amax = 0.0f32;
    for j in 0..16u32 {
        let v = x[src + j as u64];
        vals[j as usize] = v;
        amax = max(amax, max(v, -v));
    }
    let s_bits = to_e4m3(amax / 6.0f32);
    let scale = s_bits.e4m3(0u32);
    let inv = if scale == 0.0f32 {
        0.0f32
    } else {
        1.0f32 / scale
    };
    out[dst] = s_bits & 0xffu32;
    for j in 0..8u32 {
        let q0 = to_e2m1(vals[(j * 2u32) as usize] * inv);
        let q1 = to_e2m1(vals[(j * 2u32 + 1u32) as usize] * inv);
        out[dst + 1u64 + j as u64] = (q0 & 0xfu32) | ((q1 & 0xfu32) << 4u32);
    }
}

/// `rows` of `width` elements into `slots` of `context` rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "scatter",
    sizes = [],
    work = self.rows * self.width,
    accepts = scatter_accepts,
    emits = scatter_emits,
    source = scatter_source,
    launches = scatter_launches,
)]
pub(crate) struct Scatter {
    pub rows: usize,
    pub width: usize,
    pub slots: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub input: &'static dyn Stored,
    pub output: &'static dyn Stored,
    pub wide: bool,
}

impl Scatter {
    fn shift(&self) -> u32 {
        let quads = self.width / 4;
        if self.wide && quads > 1 && quads.is_power_of_two() {
            quads.trailing_zeros()
        } else {
            0
        }
    }

    /// The scatter that runs append node `t` into kept `index`.
    pub(crate) fn at(tree: &Tree, t: T, index: u32) -> Option<Scatter> {
        let (_, kept, context) = tree.kept_layout(index)?;
        let node = tree.node(t);
        let all = &node.shape;
        let width: usize = all[2..].iter().product();
        let src = node.args[0];
        let (sf, nf) = (tree.node(src).form, node.form);
        let (input, output) = match nf.name() {
            "u32" if sf.name() == "u32" => (sf, nf),
            "u32" => return None,
            "int4" if width == 576 => (plain(sf), nf),
            "int4_512" if width == 512 => (plain(sf), nf),
            "int4_g32" if width > 0 && width.is_multiple_of(32) => (plain(sf), nf),
            "nvfp4_g16" if width > 0 && width.is_multiple_of(16) => (plain(sf), nf),
            "int4" | "int4_512" | "int4_g32" | "nvfp4" | "nvfp4_g16" => return None,
            _ => (plain(sf), writable(nf)),
        };
        let wide = width.is_multiple_of(4)
            && matches!(input.name(), "f32" | "bf16" | "f16" | "fp8")
            && matches!(output.name(), "f32" | "bf16" | "fp8");
        Some(Scatter {
            rows: tree.elements(src) / width,
            width,
            slots: all[0],
            context,
            kept,
            sparse: tree.is_sparse_kept(index),
            input,
            output,
            wide,
        })
    }
}

fn scatter_accepts(k: &Scatter, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.input.name(),
        _ => !form.narrow(),
    }
}

fn scatter_emits(k: &Scatter, form: &dyn Stored) -> bool {
    form.name() == k.output.name()
}

fn scatter_source(k: &Scatter) -> Source {
    let (o, kn, i) = (k.output.name(), k.kept.name(), k.input.name());
    let packed = match o {
        "nvfp4_g16" => Some(scatter_nvfp4_ir(k.input)),
        "int4" | "int4_512" | "int4_g32" => {
            Some(scatter_int4_ir(k.input, o == "int4", o == "int4_g32"))
        }
        _ => None,
    };
    if let Some(ir) = packed {
        return Source::named(
            kept::attach(ir, k.kept),
            format!("plan_scatter_{o}_{kn}_{i}"),
        );
    }
    let shift = k.shift();
    let body = kept::attach(scatter_ir(k.input, k.output, k.wide, shift), k.kept);
    let suffix = match (k.wide, shift) {
        (true, s) if s > 0 => format!("_x4_s{s}"),
        (true, _) => "_x4".into(),
        (false, _) => String::new(),
    };
    Source::named(body, plan_entry(&format!("scatter{suffix}_{kn}"), &[i, o]))
}

fn scatter_launches(k: &Scatter, step: &Step) -> Vec<Launch> {
    let values = k.kept.values(k.slots, k.context);
    let kept = values.into_iter().map(|v| Arg::count(v as usize));
    let args = [step.read(0), step.read(1), step.read(2), step.out()];
    let table = step.kept_for(k.kept, !k.sparse);
    // Columns passed and threads per row.
    let (cols, per_row) = match k.output.name() {
        "int4" => (16, 16),
        "nvfp4_g16" => (k.width / 16, k.width / 16),
        "int4_512" | "int4_g32" => (k.width / 32, k.width / 32),
        _ if k.wide => (k.width, k.width / 4),
        _ => (k.width, k.width),
    };
    let sizes = [k.rows, cols].map(Arg::count);
    let args = args.into_iter().chain(table).chain(sizes).chain(kept);
    vec![Launch {
        args: args.collect(),
        shape: Shape::Line(k.rows * per_row),
    }]
}

/// Threads per slot workgroup in `swa_bounds`.
const BOUNDS_THREADS: u32 = 64;

/// Threads per copied row in `swa_copy`.
const COPY_THREADS: u32 = 64;

/// Per-slot `[min_pos, max_pos]`, or `[u32::MAX, 0]` if absent.
#[kernel]
fn swa_bounds(slots: Buf<U32>, positions: Buf<U32>, mut out: BufMut<U32>, rows: u32, seqs: u32) {
    let slot = gid() / BOUNDS_THREADS;
    if slot >= seqs {
        return;
    }
    let l = lid();
    let mut mn = 0xffff_ffffu32;
    let mut mx = 0u32;
    for r in (l..rows).by(BOUNDS_THREADS) {
        if slots[r as u64] == slot {
            let p = positions[r as u64];
            if p < mn {
                mn = p;
            }
            if p > mx {
                mx = p;
            }
        }
    }
    let mut min_s = shared::<u32>(BOUNDS_THREADS);
    let mut max_s = shared::<u32>(BOUNDS_THREADS);
    min_s[l] = mn;
    max_s[l] = mx;
    barrier();
    for shift in 0..6u32 {
        let half = 32u32 >> shift;
        if l < half {
            let o_mn = min_s[l + half];
            let o_mx = max_s[l + half];
            if o_mn < min_s[l] {
                min_s[l] = o_mn;
            }
            if o_mx > max_s[l] {
                max_s[l] = o_mx;
            }
        }
        barrier();
    }
    if l == 0 {
        out[(slot * 2u32) as u64] = min_s[0];
        out[(slot * 2u32 + 1u32) as u64] = max_s[0];
    }
}

/// Copies active SWA rows between persistent and working rings.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn swa_copy(
    #[form(elem)] src: Buf<Dyn>,
    bounds: Buf<U32>,
    #[form(elem)] mut dst: BufMut<Dyn>,
    seqs: u32,
    span: u32,
    src_ring: u32,
    dst_ring: u32,
    units: u32,
    #[build] elem: &'static dyn Stored,
    #[build] save: bool,
) {
    let idx = gid() / COPY_THREADS;
    if idx >= seqs * span {
        return;
    }
    let s = idx / span;
    let k = idx % span;
    let p_min = bounds[(s * 2u32) as u64];
    if p_min == 0xffff_ffffu32 {
        return;
    }
    let mut lo = 0u32;
    let mut count = 0u32;
    if save {
        let p_max = bounds[(s * 2u32 + 1u32) as u64];
        let tail = if p_max >= span {
            p_max - span + 1u32
        } else {
            0u32
        };
        lo = if p_min > tail { p_min } else { tail };
        count = p_max - lo + 1u32;
    } else {
        lo = if p_min > span { p_min - span } else { 0u32 };
        count = p_min - lo;
    }
    if k >= count {
        return;
    }
    let pos = lo + k;
    let src_base = (s as u64 * src_ring as u64 + (pos % src_ring) as u64) * units as u64;
    let dst_base = (s as u64 * dst_ring as u64 + (pos % dst_ring) as u64) * units as u64;
    let l = lid();
    for u in (l..units).by(COPY_THREADS) {
        dst[dst_base + u as u64] = src[src_base + u as u64];
    }
}

/// Per-slot `[min_pos, max_pos]` bounds for staged SWA rings.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "swa_bounds",
    sizes = [self.rows, self.slots],
    work = self.rows.saturating_mul(self.slots),
    needs = bounds_needs(),
    accepts = bounds_accepts,
    emits = form.name() == "u32",
    source = bounds_source,
    source_key = crate::source_key("plan_swa_bounds"),
    launches = bounds_launches,
    load = bounds_load,
    load_key = crate::load_key((self.rows, self.slots)),
)]
pub(crate) struct SwaBounds {
    pub rows: usize,
    pub slots: usize,
}

fn bounds_needs() -> Needs {
    Needs {
        group_bytes: (BOUNDS_THREADS as usize) * 8,
        group_threads: BOUNDS_THREADS as usize,
        ..Needs::default()
    }
}

fn bounds_accepts(_: &SwaBounds, input: usize, form: &dyn Stored) -> bool {
    matches!(input, 0 | 1) && form.name() == "u32"
}

fn bounds_source(_: &SwaBounds) -> Source {
    Source::named(swa_bounds_ir(), "plan_swa_bounds")
}

fn bounds_launches(k: &SwaBounds, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.slots),
        ],
        shape: Shape::grid((k.slots.max(1), 1), BOUNDS_THREADS as usize),
    }]
}

fn bounds_load(k: &SwaBounds, _: usize) -> Option<Load> {
    let bytes = (k.slots.max(1) as f64) * (k.rows as f64) * 8.0;
    Some(Load {
        threads: k.slots.max(1) * BOUNDS_THREADS as usize,
        group: BOUNDS_THREADS as usize,
        trips: (k.rows.div_ceil(BOUNDS_THREADS as usize)).max(1) as f64,
        trip: Ops {
            loads: 2.0,
            int: 4.0,
            width: 8.0,
            ..Ops::default()
        },
        reads: vec![bytes],
        written: (k.slots * 8) as f64,
        ..Load::default()
    })
}

/// Copies staged SWA ring rows to or from persistence.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "swa_copy",
    sizes = [self.slots, self.span, self.row_bytes],
    work = self.slots.saturating_mul(self.span).saturating_mul(self.row_bytes),
    needs = copy_needs(),
    accepts = copy_accepts,
    emits = form.name() == self.form.name(),
    source = copy_source,
    source_key = crate::source_key(("plan_swa_copy", self.save, self.row_bytes.is_multiple_of(4))),
    launches = copy_launches,
    load = copy_load,
    load_key = crate::load_key((self.save, self.slots, self.span, self.src_ring, self.dst_ring, self.row_bytes)),
)]
pub(crate) struct SwaCopy {
    pub save: bool,
    pub slots: usize,
    pub span: usize,
    pub src_ring: usize,
    pub dst_ring: usize,
    pub row_bytes: usize,
    pub form: &'static dyn Stored,
}

fn copy_needs() -> Needs {
    Needs {
        group_threads: COPY_THREADS as usize,
        ..Needs::default()
    }
}

fn copy_accepts(k: &SwaCopy, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.form.name(),
        1 => form.name() == "u32",
        _ => false,
    }
}

fn copy_source(k: &SwaCopy) -> Source {
    let elem = if k.row_bytes.is_multiple_of(4) {
        U32_FORM
    } else {
        U8_FORM
    };
    let dir = if k.save { "save" } else { "load" };
    Source::named(
        swa_copy_ir(elem, k.save),
        format!("plan_swa_{dir}_{}", elem.name()),
    )
}

fn copy_launches(k: &SwaCopy, step: &Step) -> Vec<Launch> {
    let wide = k.row_bytes.is_multiple_of(4);
    let units = if wide { k.row_bytes / 4 } else { k.row_bytes };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.slots),
            Arg::count(k.span),
            Arg::count(k.src_ring),
            Arg::count(k.dst_ring),
            Arg::count(units),
        ],
        shape: Shape::grid(((k.slots * k.span).max(1), 1), COPY_THREADS as usize),
    }]
}

fn copy_load(k: &SwaCopy, _: usize) -> Option<Load> {
    let bytes = (k.slots * k.span * k.row_bytes) as f64;
    let wide = k.row_bytes.is_multiple_of(4);
    let units = if wide { k.row_bytes / 4 } else { k.row_bytes };
    Some(Load {
        threads: (k.slots * k.span).max(1) * COPY_THREADS as usize,
        group: COPY_THREADS as usize,
        trips: units.div_ceil(COPY_THREADS as usize).max(1) as f64,
        trip: Ops {
            loads: 1.0,
            width: if wide { 4.0 } else { 1.0 },
            ..Ops::default()
        },
        reads: vec![bytes],
        written: bytes,
        ..Load::default()
    })
}
