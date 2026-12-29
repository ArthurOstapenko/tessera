//! Fused post-RMSNorm, residual add, and optional next RMSNorm kernel.

use crate::resid_gate::{block_rms_inv, block_rms_inv_inline, float_form};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_codegen::prelude::*;
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Backend, Draft, Kernel, Lanes, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, ToArg,
    Tree, define_prefix, sites,
};

const WIDE: u32 = 4;
const MAX_CACHE_TRIPS: u32 = 8;
const FLAG_POST_P1: u32 = 1;
const FLAG_NEXT_P1: u32 = 2;
const FLAG_HAS_NEXT: u32 = 4;
const FLAG_WRITE_RESID: u32 = 8;
const FLAG_EXACT: u32 = 16;

/// Scales one normalized element by `w` or `1 + w`.
#[kernel]
fn scale_norm(val: f32, inv: f32, w: f32, #[build] flags: u32, #[build] mask: u32) -> f32 {
    let r = val * inv;
    if (flags & mask) != 0 {
        r + r * w
    } else {
        r * w
    }
}

/// Fused post-RMSNorm, residual add, and optional pre-RMSNorm.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn post_norm_add_x4(
    #[form(b_form)] branch: Buf<Dyn>,
    #[form(pw_form)] post_w: Buf<Dyn>,
    #[form(r_form)] resid: Buf<Dyn>,
    #[form(nw_form)] next_w: Buf<Dyn>,
    #[form(o_form)] mut out: BufMut<Dyn>,
    #[form(no_form)] mut next_out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    post_eps: f32,
    next_eps: f32,
    #[build] flags: u32,
    #[build] lanes: u32,
    #[build] warps: u32,
    #[build] trips: u32,
    #[build] cache_slots: usize,
    #[build] b_form: &'static dyn Stored,
    #[build] pw_form: &'static dyn Stored,
    #[build] r_form: &'static dyn Stored,
    #[build] nw_form: &'static dyn Stored,
    #[build] o_form: &'static dyn Stored,
    #[build] no_form: &'static dyn Stored,
) {
    let stride = warps * lanes * WIDE;
    let row = gid() / (warps * lanes);
    if row >= rows {
        return;
    }
    let base_col = lid() * WIDE;
    let row_off = row as u64 * width as u64;
    let mut vals = local::<f32>(cache_slots);
    let mut sq = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = base_col + t * stride;
        if (flags & FLAG_EXACT) != 0 || col < width {
            let v = branch.load4(row_off + col as u64);
            let k = (t * WIDE) as usize;
            vals[k] = v.x;
            vals[k + 1] = v.y;
            vals[k + 2] = v.z;
            vals[k + 3] = v.w;
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    let inv1 = block_rms_inv(sq, width, post_eps, lanes, warps);
    let mut sq2 = 0.0f32;
    for t in (0..trips).unroll(trips) {
        let col = base_col + t * stride;
        if (flags & FLAG_EXACT) != 0 || col < width {
            let pw = post_w.load4(col as u64);
            let rv = resid.load4(row_off + col as u64);
            let k = (t * WIDE) as usize;
            let o0 = rv.x + scale_norm(vals[k], inv1, pw.x, flags, FLAG_POST_P1);
            let o1 = rv.y + scale_norm(vals[k + 1], inv1, pw.y, flags, FLAG_POST_P1);
            let o2 = rv.z + scale_norm(vals[k + 2], inv1, pw.z, flags, FLAG_POST_P1);
            let o3 = rv.w + scale_norm(vals[k + 3], inv1, pw.w, flags, FLAG_POST_P1);
            if (flags & FLAG_WRITE_RESID) != 0 {
                out.store4(row_off + col as u64, F32x4::new(o0, o1, o2, o3));
            }
            if (flags & FLAG_HAS_NEXT) != 0 {
                vals[k] = o0;
                vals[k + 1] = o1;
                vals[k + 2] = o2;
                vals[k + 3] = o3;
                sq2 += o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
            }
        }
    }
    if (flags & FLAG_HAS_NEXT) != 0 {
        let inv2 = block_rms_inv(sq2, width, next_eps, lanes, warps);
        for t in (0..trips).unroll(trips) {
            let col = base_col + t * stride;
            if (flags & FLAG_EXACT) != 0 || col < width {
                let nw = next_w.load4(col as u64);
                let k = (t * WIDE) as usize;
                let y0 = scale_norm(vals[k], inv2, nw.x, flags, FLAG_NEXT_P1);
                let y1 = scale_norm(vals[k + 1], inv2, nw.y, flags, FLAG_NEXT_P1);
                let y2 = scale_norm(vals[k + 2], inv2, nw.z, flags, FLAG_NEXT_P1);
                let y3 = scale_norm(vals[k + 3], inv2, nw.w, flags, FLAG_NEXT_P1);
                next_out.store4(row_off + col as u64, F32x4::new(y0, y1, y2, y3));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_next { "post_norm_add_norm" } else { "post_norm_add" },
    sizes = [self.rows, self.width],
    work = self.rows * self.width * if self.has_next { 8 } else { 5 },
    order = Order::PerConfig,
    accepts = (input < 3 || self.has_next) && self.forms.get(input).is_some_and(|f| f.name() == form.name()),
    emits = self.output_form(0).is_some_and(|f| f.name() == form.name()),
    emits_at = self.output_form(output).is_none_or(|f| f.name() == form.name()),
    needs = Needs {
        lanes: self.lanes.into(),
        group_bytes: pna_shared_bytes(self.warps, self.has_next),
        group_threads: self.group_threads(),
        ..Needs::default()
    },
    source = pna_source(self),
    launches = pna_launches,
    load = pna_load,
    load_key = tessera_lower::load_key((
        (self.rows, self.width, self.lanes, self.warps),
        (self.post_eps.to_bits(), self.next_eps.to_bits()),
        (
            self.post_plus_one,
            self.has_next,
            self.next_plus_one,
            self.write_resid,
        ),
        (
            self.forms.map(|f| f.name()),
            self.out.name(),
            self.next_out.name(),
        ),
    )),
)]
struct PostNormAdd {
    rows: usize,
    width: usize,
    post_eps: f32,
    next_eps: f32,
    lanes: usize,
    warps: u32,
    post_plus_one: bool,
    has_next: bool,
    next_plus_one: bool,
    write_resid: bool,
    // [branch, post_w, resid, next_w] (next_w mirrors post_w when absent).
    forms: [&'static dyn Stored; 4],
    out: &'static dyn Stored,
    next_out: &'static dyn Stored,
}

fn pna_shared_bytes(warps: u32, has_next: bool) -> usize {
    if warps > 1 {
        (if has_next { 8 } else { 4 }) * warps as usize
    } else {
        0
    }
}

impl PostNormAdd {
    fn group_threads(&self) -> usize {
        self.warps as usize * self.lanes
    }

    fn output_form(&self, output: usize) -> Option<&'static dyn Stored> {
        match (self.has_next, self.write_resid, output) {
            (true, _, 0) => Some(self.next_out),
            (true, true, 1) | (false, _, 0) => Some(self.out),
            _ => None,
        }
    }

    fn trips(&self) -> u32 {
        let stride = self.group_threads() * WIDE as usize;
        self.width.div_ceil(stride) as u32
    }

    fn body(&self) -> tessera_codegen::ir::Body {
        let trips = self.trips();
        let stride = self.group_threads() * WIDE as usize;
        let flags = (u32::from(self.post_plus_one) * FLAG_POST_P1)
            | (u32::from(self.next_plus_one) * FLAG_NEXT_P1)
            | (u32::from(self.has_next) * FLAG_HAS_NEXT)
            | (u32::from(self.write_resid) * FLAG_WRITE_RESID)
            | (u32::from(self.width.is_multiple_of(stride)) * FLAG_EXACT);
        post_norm_add_x4_ir(
            flags,
            self.lanes as u32,
            self.warps,
            trips,
            (trips * WIDE) as usize,
            self.forms[0],
            self.forms[1],
            self.forms[2],
            self.forms[3],
            self.out,
            self.next_out,
        )
    }
}

fn pna_source(k: &PostNormAdd) -> Source {
    let mut body = k.body();
    body.entry = format!("plan_post_norm_add_x4_{:x}", body.hash());
    Source::Made(body)
}

fn pna_launch(
    step: &Step,
    threads: usize,
    (has_next, write_resid): (bool, bool),
    (rows, width): (usize, usize),
    (post_eps, next_eps): (f32, f32),
) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: rows,
        down: 1,
        threads,
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if has_next {
        args.push(step.read(3));
        args.push(if write_resid {
            step.out_at(1)
        } else {
            step.out()
        });
        args.push(step.out_at(0));
    } else {
        args.push(step.read(1));
        args.push(step.out());
        args.push(step.out());
    }
    args.extend([rows.arg(), width.arg(), post_eps.arg(), next_eps.arg()]);
    vec![Launch { args, shape }]
}

fn pna_launches(k: &PostNormAdd, step: &Step) -> Vec<Launch> {
    pna_launch(
        step,
        k.group_threads(),
        (k.has_next, k.write_resid),
        (k.rows, k.width),
        (k.post_eps, k.next_eps),
    )
}

fn pna_load(k: &PostNormAdd, _: usize) -> Option<Load> {
    let len = k.rows * k.width;
    let mut reads = vec![
        k.forms[0].bytes(len) as f64,
        k.forms[1].bytes(k.width) as f64,
        k.forms[2].bytes(len) as f64,
    ];
    if k.has_next {
        reads.push(k.forms[3].bytes(k.width) as f64);
    }
    let threads = k.group_threads();
    let flight = (k.forms[0].element_bytes() + k.forms[2].element_bytes()) * WIDE as f64;
    let written = (if k.write_resid { k.out.bytes(len) } else { 0 })
        + if k.has_next { k.next_out.bytes(len) } else { 0 };
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        group_bytes: pna_shared_bytes(k.warps, k.has_next) as f64,
        trips: 1.0,
        trip: k.body().trip(),
        reads,
        written: written as f64,
        flight,
    })
}

/// Matched weighted RMS norm site.
struct NormSite {
    x: T,
    w: T,
    rms: Option<T>,
    eps: f32,
    plus_one: bool,
}

fn is_output(tree: &Tree, t: T) -> bool {
    tree.outputs.iter().any(|(o, _)| *o == t)
}

/// Matches weighted RMS norm with no external readers of intermediates.
fn match_weighted_norm(tree: &Tree, at: T, width: usize) -> Option<NormSite> {
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Add) && node.args.len() == 2 {
        let [a, b] = [node.args[0], node.args[1]];
        for (r, m) in [(a, b), (b, a)] {
            let Term::Stage(Stage::Rms { eps }) = tree.node(r).term else {
                continue;
            };
            let [x] = tree.node(r).args.as_slice() else {
                continue;
            };
            if is_output(tree, r) || is_output(tree, m) || tree.root(m) {
                continue;
            }
            let mn = tree.node(m);
            if mn.term != Term::Stage(Stage::Mul) || mn.args.len() != 2 {
                continue;
            }
            let gain = if mn.args[0] == r && tree.elements(mn.args[1]) == width {
                mn.args[1]
            } else if mn.args[1] == r && tree.elements(mn.args[0]) == width {
                mn.args[0]
            } else {
                continue;
            };
            if tree.node(*x).shape != node.shape || tree.node(r).shape != node.shape {
                continue;
            }
            if !tree.readers_of(r).iter().all(|&u| u == at || u == m) {
                continue;
            }
            return Some(NormSite {
                x: *x,
                w: gain,
                rms: Some(r),
                eps,
                plus_one: true,
            });
        }
    }
    let site: sites::Stage = tree.site(at)?;
    let (eps, true) = site.rms()? else {
        return None;
    };
    let w = site.operand?.0;
    if site.width != width || tree.elements(w) != width || tree.node(site.x).shape != node.shape {
        return None;
    }
    Some(NormSite {
        x: site.x,
        w,
        rms: None,
        eps,
        plus_one: false,
    })
}

fn pick_warps(width: usize, lanes: usize) -> u32 {
    let max_warps = (1024 / lanes).clamp(1, 32);
    let need_warps = width.div_ceil(lanes * WIDE as usize);
    let want = if width >= 8192 && lanes <= 32 {
        32
    } else if width >= 4096 && lanes <= 32 {
        16
    } else if width >= 1024 {
        8
    } else {
        4
    };
    want.min(need_warps).clamp(1, max_warps) as u32
}

fn build_pna(
    tree: &Tree,
    add_at: T,
    next: Option<(&NormSite, &'static dyn Stored, bool)>,
) -> Option<(PostNormAdd, Vec<T>, usize)> {
    if tree.lanes < 4 {
        return None;
    }
    let node = tree.node(add_at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let width = *node.shape.last()?;
    let len = tree.elements(add_at);
    if len == 0 || !width.is_multiple_of(4) || !len.is_multiple_of(4) {
        return None;
    }
    let [a, b] = [node.args[0], node.args[1]];
    if a == b || tree.node(a).shape != node.shape || tree.node(b).shape != node.shape {
        return None;
    }
    let (resid, post) = [(a, b), (b, a)].into_iter().find_map(|(r, p)| {
        if is_output(tree, p) || tree.root(p) {
            return None;
        }
        let site = match_weighted_norm(tree, p, width)?;
        Some((r, site))
    })?;
    let fb = plain(tree.node(post.x).form);
    let fpw = plain(tree.node(post.w).form);
    let fr = plain(tree.node(resid).form);
    let out = writable(node.form);
    let (has_next, fnw, next_eps, next_plus_one, next_out, write_resid) = match next {
        Some((ns, nout, keep_resid)) => (
            true,
            plain(tree.node(ns.w).form),
            ns.eps,
            ns.plus_one,
            nout,
            keep_resid,
        ),
        None => (false, fpw, 0.0, false, out, true),
    };
    if ![fb, fpw, fr, fnw, out, next_out]
        .into_iter()
        .all(float_form)
    {
        return None;
    }
    let k = PostNormAdd {
        rows: len / width,
        width,
        post_eps: post.eps,
        next_eps,
        lanes: tree.lanes,
        warps: pick_warps(width, tree.lanes),
        post_plus_one: post.plus_one,
        has_next,
        next_plus_one,
        write_resid,
        forms: [fb, fpw, fr, fnw],
        out,
        next_out,
    };
    if k.trips() > MAX_CACHE_TRIPS {
        return None;
    }
    let mut reads = vec![post.x, post.w, resid];
    if let Some((ns, _, _)) = next {
        reads.push(ns.w);
    }
    Some((k, reads, len))
}

const CUDA_WIDE: usize = 8;
const CUDA_MAX_TRIPS: u32 = 4;
const PNA_CUDA_SRC: &str = include_str!("post_norm_add_cuda.cu");

fn is_cuda_form(f: &'static dyn Stored) -> bool {
    matches!(f.name(), "f32" | "bf16")
}

fn pick_cuda_w8(width: usize) -> Option<(u32, u32)> {
    if width == 0 || !width.is_multiple_of(CUDA_WIDE) {
        return None;
    }
    let total_warps = width.div_ceil(32 * CUDA_WIDE);
    let trips = total_warps.div_ceil(16);
    if trips == 0 || trips > CUDA_MAX_TRIPS as usize {
        return None;
    }
    let warps = total_warps.div_ceil(trips).clamp(1, 16);
    Some((warps as u32, trips as u32))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.has_next { "post_norm_add_norm" } else { "post_norm_add" },
    sizes = [self.rows, self.width],
    work = self.rows * self.width * if self.has_next { 8 } else { 5 },
    order = Order::PerConfig,
    accepts = (input < 3 || self.has_next) && self.forms.get(input).is_some_and(|f| f.name() == form.name()),
    emits = self.output_form(0).is_some_and(|f| f.name() == form.name()),
    emits_at = self.output_form(output).is_none_or(|f| f.name() == form.name()),
    needs = Needs {
        lanes: Lanes::OneOf(&[32]),
        group_bytes: pna_shared_bytes(self.warps, self.has_next),
        group_threads: self.group_threads(),
        compiler: true,
        lacks: Backend::Cuda.others(),
        ..Needs::default()
    },
    source = pna_cuda_source(self),
    launches = pna_cuda_launches,
    load = pna_cuda_load,
    load_key = tessera_lower::load_key((
        "cuda_w8",
        (self.rows, self.width, self.warps, self.trips),
        (self.post_eps.to_bits(), self.next_eps.to_bits()),
        (
            self.post_plus_one,
            self.has_next,
            self.next_plus_one,
            self.write_resid,
        ),
        (
            self.forms.map(|f| f.name()),
            self.out.name(),
            self.next_out.name(),
        ),
    )),
)]
struct PostNormAddCuda {
    rows: usize,
    width: usize,
    post_eps: f32,
    next_eps: f32,
    warps: u32,
    trips: u32,
    post_plus_one: bool,
    has_next: bool,
    next_plus_one: bool,
    write_resid: bool,
    forms: [&'static dyn Stored; 4],
    out: &'static dyn Stored,
    next_out: &'static dyn Stored,
}

impl PostNormAddCuda {
    fn group_threads(&self) -> usize {
        self.warps as usize * 32
    }

    fn output_form(&self, output: usize) -> Option<&'static dyn Stored> {
        match (self.has_next, self.write_resid, output) {
            (true, _, 0) => Some(self.next_out),
            (true, true, 1) | (false, _, 0) => Some(self.out),
            _ => None,
        }
    }

    fn flags(&self) -> u32 {
        let stride = self.group_threads() * CUDA_WIDE;
        let exact = self.width == stride * self.trips as usize;
        (u32::from(self.post_plus_one) * FLAG_POST_P1)
            | (u32::from(self.next_plus_one) * FLAG_NEXT_P1)
            | (u32::from(self.has_next) * FLAG_HAS_NEXT)
            | (u32::from(self.write_resid) * FLAG_WRITE_RESID)
            | (u32::from(exact) * FLAG_EXACT)
    }

    fn bf_mask(&self) -> u32 {
        let bit = |f: &'static dyn Stored, b: u32| u32::from(f.name() == "bf16") << b;
        bit(self.forms[0], 0)
            | bit(self.forms[1], 1)
            | bit(self.forms[2], 2)
            | bit(self.forms[3], 3)
            | bit(self.out, 4)
            | bit(self.next_out, 5)
    }
}

fn pna_cuda_source(k: &PostNormAddCuda) -> Source {
    type CudaCache = Mutex<HashMap<(u32, u32, u32, u32), &'static str>>;
    static CACHE: OnceLock<CudaCache> = OnceLock::new();
    let key = (k.warps, k.trips, k.flags(), k.bf_mask());
    let mut map = CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("pna cuda source cache poisoned");
    let text = *map.entry(key).or_insert_with(|| {
        let (w, t, f, b) = (
            key.0.to_string(),
            key.1.to_string(),
            key.2.to_string(),
            key.3.to_string(),
        );
        let prefix = define_prefix([
            ("PNA_WARPS", w.as_str()),
            ("PNA_TRIPS", t.as_str()),
            ("PNA_FLAGS", f.as_str()),
            ("PNA_BF_MASK", b.as_str()),
        ])
        .expect("valid pna cuda defines");
        let full = format!("{prefix}{PNA_CUDA_SRC}");
        Box::leak(full.into_boxed_str())
    });
    Source::cuda(text, "post_norm_add_cuda")
}

fn pna_cuda_launches(k: &PostNormAddCuda, step: &Step) -> Vec<Launch> {
    pna_launch(
        step,
        k.group_threads(),
        (k.has_next, k.write_resid),
        (k.rows, k.width),
        (k.post_eps, k.next_eps),
    )
}

fn pna_cuda_load(k: &PostNormAddCuda, _: usize) -> Option<Load> {
    let len = k.rows * k.width;
    let mut reads = vec![
        k.forms[0].bytes(len) as f64,
        k.forms[1].bytes(k.width) as f64,
        k.forms[2].bytes(len) as f64,
    ];
    if k.has_next {
        reads.push(k.forms[3].bytes(k.width) as f64);
    }
    let threads = k.group_threads();
    let trips = k.trips as f64;
    let loads = trips * if k.has_next { 4.0 } else { 3.0 };
    let stores = trips * (usize::from(k.write_resid) + usize::from(k.has_next)) as f64;
    let trip = Ops {
        float: trips * if k.has_next { 40.0 } else { 24.0 },
        int: trips * 6.0,
        special: if k.has_next { 2.0 } else { 1.0 },
        loads,
        stores,
        fresh: 0.5,
        width: 16.0,
        shared: if k.warps > 1 {
            if k.has_next { 4.0 } else { 2.0 }
        } else {
            0.0
        },
        ..Ops::default()
    };
    let flight = (k.forms[0].element_bytes() + k.forms[2].element_bytes()) * CUDA_WIDE as f64;
    let written = (if k.write_resid { k.out.bytes(len) } else { 0 })
        + if k.has_next { k.next_out.bytes(len) } else { 0 };
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        group_bytes: pna_shared_bytes(k.warps, k.has_next) as f64,
        trips: 1.0,
        trip,
        reads,
        written: written as f64,
        flight,
    })
}

fn build_pna_cuda(k: &PostNormAdd) -> Option<PostNormAddCuda> {
    if k.lanes != 32 {
        return None;
    }
    if ![
        k.forms[0], k.forms[1], k.forms[2], k.forms[3], k.out, k.next_out,
    ]
    .into_iter()
    .all(is_cuda_form)
    {
        return None;
    }
    let (warps, trips) = pick_cuda_w8(k.width)?;
    Some(PostNormAddCuda {
        rows: k.rows,
        width: k.width,
        post_eps: k.post_eps,
        next_eps: k.next_eps,
        warps,
        trips,
        post_plus_one: k.post_plus_one,
        has_next: k.has_next,
        next_plus_one: k.next_plus_one,
        write_resid: k.write_resid,
        forms: k.forms,
        out: k.out,
        next_out: k.next_out,
    })
}

fn pna_drafts(k: PostNormAdd, reads: Vec<T>, len: usize, also: Option<T>) -> Vec<Draft> {
    let mut out = Vec::with_capacity(2);
    if let Some(ck) = build_pna_cuda(&k) {
        let mut d = Draft::new(ck, reads.clone(), len).choice(0);
        if let Some(a) = also {
            d = d.also(a, len);
        }
        out.push(d);
    }
    let mut d = Draft::new(k, reads, len).choice(out.len());
    if let Some(a) = also {
        d = d.also(a, len);
    }
    out.push(d);
    out
}

fn propose_with_next(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let width = *tree.node(at).shape.last()?;
    let ns = match_weighted_norm(tree, at, width)?;
    let add_at = ns.x;
    let direct = ns.rms.unwrap_or(at);
    if ((add_at.0 + 1)..at.0)
        .map(T)
        .any(|u| u != direct && tree.node(u).args.contains(&add_at))
    {
        return None;
    }
    let keep_resid =
        is_output(tree, add_at) || tree.readers_of(add_at).iter().any(|&u| u != direct);
    let next_out = writable(tree.node(at).form);
    let (k, reads, len) = build_pna(tree, add_at, Some((&ns, next_out, keep_resid)))?;
    Some(pna_drafts(k, reads, len, keep_resid.then_some(add_at)))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some(drafts) = propose_with_next(tree, at) {
        return Some(drafts);
    }
    let (k, reads, len) = build_pna(tree, at, None)?;
    Some(pna_drafts(k, reads, len, None))
}

tessera_lower::rule!("post_norm_add", propose);
