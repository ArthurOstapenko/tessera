//! Fused Metal post-mix, Sinkhorn, RMS-proj, and pre-norm rules.

mod fast;

use super::sites::{
    PostMixSite, PreMixSite, RmsProjSite, bit_form, match_post_mix, match_pre_norm, match_rms_proj,
    pack_bf16,
};
use super::{DI_THREADS, THREADS, mix_2d_grid, pre_norm_threads};
use fast::{
    PRP_FAST_MAX_ROWS, prp_fast_load, prp_fast_name, prp_fast_needs, prp_fast_p1, prp_fast_p2,
    prp_fast_plan, prp_fast_smem,
};
use std::collections::HashSet;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

const POST_PRE_SMEM: usize = 224;
const PRP_SPLIT_SMEM: usize = 4_864;
const PRP_NAX_BF_SMEM: usize = 6_210;
const PRP_NAX_F32_SMEM: usize = 13_120;

tessera_lower::knob_table! {
    kernel "metal_mhc_fuse" as MhcFuseTune;
    enable = 1, knob 0..=1;
    nax_min_rows = 17, knob 1..=4096;
    nax_single_rows = 512, knob 1..=4096;
    split_goal = 80, knob 16..=256;
    split_goal = 120, rows 17..=511, chip "applegpu_g17d";
    split_k, knob 1..=128, unset;
    prp_fast = 0, knob 0..=4;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MhcFuseCfg {
    rows: u32,
    dim: u32,
    ks: u32,
    bm: u32,
    post_stride: u32,
    post_off: u32,
    post_sig: u32,
    sh_iters: u32,
    sh_stride: u32,
    sh_off: u32,
    pre_stride: u32,
    pre_off: u32,
    emit_hyper: u32,
    phase: u32,
    post_scale: f32,
    sh_eps: f32,
    pre_eps: f32,
    rms_eps: f32,
    norm_eps: f32,
}

#[derive(Clone, Copy, Debug)]
struct GateCfg {
    post_span: (usize, usize),
    post_scale: f32,
    post_sig: bool,
    sh: Option<(usize, (usize, usize), f32)>,
    pre_span: (usize, usize),
    pre_eps: f32,
    norm_eps: f32,
}

impl GateCfg {
    fn from_sites(post: &PostMixSite, pre: &PreMixSite, norm_eps: f32) -> Self {
        Self {
            post_span: post.post_span,
            post_scale: post.post_scale,
            post_sig: post.post_sig,
            sh: post.sh,
            pre_span: (pre.stride, pre.off),
            pre_eps: pre.eps,
            norm_eps,
        }
    }

    fn to_raw(
        self,
        (rows, dim, ks): (usize, usize, usize),
        mask: u16,
        (emit_hyper, phase): (bool, u32),
        rms_eps: f32,
    ) -> MhcFuseCfg {
        let (sh_iters, (sh_stride, sh_off), sh_eps) = self.sh.unwrap_or((0, (16, 0), 0.0));
        MhcFuseCfg {
            rows: rows as u32,
            dim: dim as u32,
            ks: ks as u32,
            bm: u32::from(mask),
            post_stride: self.post_span.0 as u32,
            post_off: self.post_span.1 as u32,
            post_sig: u32::from(self.post_sig),
            sh_iters: sh_iters as u32,
            sh_stride: sh_stride as u32,
            sh_off: sh_off as u32,
            pre_stride: self.pre_span.0 as u32,
            pre_off: self.pre_span.1 as u32,
            emit_hyper: u32::from(emit_hyper),
            phase,
            post_scale: self.post_scale,
            sh_eps,
            pre_eps: self.pre_eps,
            rms_eps,
            norm_eps: self.norm_eps,
        }
    }

    fn key(&self) -> u64 {
        let sh = self.sh.map(|(it, (st, off), _)| (it, st, off));
        load_key((
            self.post_span.0,
            self.post_span.1,
            self.post_sig,
            sh,
            self.pre_span.0,
            self.pre_span.1,
        ))
    }
}

/// Fused 2-output post-mix, Sinkhorn, pre-mix, and RMS norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_post_pre",
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim * 2,
    guess = GUESS * 0.04,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = self.emits_at(0, form),
    emits_at = self.emits_at(output, form),
    needs = Needs::metal(pre_norm_threads(self.rows, self.dim), POST_PRE_SMEM),
    source = crate::mhc_fuse::source("mhcm_post_pre"),
    launches = MhcPostPre::launches,
    load = MhcPostPre::load,
    load_key = load_key((self.rows, self.dim, self.mask, self.emit_hyper, self.gate.key())),
)]
struct MhcPostPre {
    rows: usize,
    dim: usize,
    mask: u16,
    emit_hyper: bool,
    gate: GateCfg,
}

impl MhcPostPre {
    fn accepts(&self, i: usize, f: &dyn Stored) -> bool {
        i < 6 && bit_form(u32::from(self.mask), i as u32, f)
    }

    fn emits_at(&self, out: usize, f: &dyn Stored) -> bool {
        let valid = out == 0 || (self.emit_hyper && out == 1);
        valid && bit_form(u32::from(self.mask), (6 + out) as u32, f)
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let out_h = if self.emit_hyper {
            step.out_at(1)
        } else {
            step.out_at(0)
        };
        let cfg = self.gate.to_raw(
            (self.rows, self.dim, 1),
            self.mask,
            (self.emit_hyper, 0),
            0.0,
        );
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.out_at(0),
            out_h,
            Arg::value(&cfg),
        ];
        let thr = pre_norm_threads(self.rows, self.dim);
        vec![Launch {
            args,
            shape: Shape::grid((self.rows.max(1), 1), thr),
        }]
    }

    fn load(&self, _: usize) -> Option<Load> {
        let b = |bit: u32| {
            if ((self.mask >> bit) & 1) != 0 {
                2.0
            } else {
                4.0
            }
        };
        let thr = pre_norm_threads(self.rows, self.dim);
        let step = if self.dim.is_multiple_of(8) { 8 } else { 4 };
        let wr_h = if self.emit_hyper {
            (self.rows * 4 * self.dim) as f64 * b(7)
        } else {
            0.0
        };
        Some(Load {
            threads: self.rows.max(1) * thr,
            group: thr,
            trips: (self.dim / step).div_ceil(thr).max(1) as f64,
            trip: Ops {
                loads: 6.0,
                stores: if self.emit_hyper { 5.0 } else { 1.0 },
                float: 36.0,
                width: (step * 2) as f64,
                ..Ops::default()
            },
            reads: vec![
                (self.rows * 4 * self.dim) as f64 * b(0)
                    + (self.rows * self.dim) as f64 * b(1)
                    + self.dim as f64 * b(5),
            ],
            written: (self.rows * self.dim) as f64 * b(6) + wr_h,
            flight: 256.0,
            group_bytes: POST_PRE_SMEM as f64,
        })
    }
}

/// Fused 3-output post-mix, Sinkhorn, RMS-proj, and pre-norm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.name(),
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim * 27,
    guess = GUESS * 0.02,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = self.emits_at(0, form),
    emits_at = self.emits_at(output, form),
    needs = self.needs(),
    source = self.source(),
    launches = MhcPostRmsPre::launches,
    load = MhcPostRmsPre::load,
    load_key = load_key((
        self.rows,
        self.dim,
        self.ks,
        self.use_nax,
        self.prp_fast,
        self.mask,
        self.gate.key(),
    )),
)]
struct MhcPostRmsPre {
    rows: usize,
    dim: usize,
    ks: usize,
    use_nax: bool,
    prp_fast: u8,
    mask: u16,
    rms_eps: f32,
    gate: GateCfg,
}

impl MhcPostRmsPre {
    fn w_bf16(&self) -> bool {
        ((self.mask >> 4) & 1) != 0
    }

    fn is_split(&self) -> bool {
        match self.prp_fast {
            1 => false,
            2..=4 => true,
            _ => !self.use_nax || self.ks > 1,
        }
    }

    fn name(&self) -> &'static str {
        if self.prp_fast > 0 {
            return prp_fast_name(self.prp_fast, self.rows, self.w_bf16());
        }
        match (self.use_nax, self.w_bf16(), self.ks > 1) {
            (false, _, _) => "mhcm_prp_split",
            (true, true, false) => "mhcm_prp_bf",
            (true, true, true) => "mhcm_prp_bfsk",
            (true, false, false) => "mhcm_prp_f32",
            (true, false, true) => "mhcm_prp_f32sk",
        }
    }

    fn source(&self) -> Source {
        if self.prp_fast > 0 {
            return crate::prp_fast::source(self.use_nax, self.name());
        }
        if self.use_nax {
            crate::mhc_fuse::m4_source(self.name())
        } else {
            crate::mhc_fuse::source(self.name())
        }
    }

    fn smem(&self) -> usize {
        if self.prp_fast > 0 {
            return prp_fast_smem(self.prp_fast, self.rows, self.w_bf16());
        }
        match (self.use_nax, self.w_bf16()) {
            (false, _) => PRP_SPLIT_SMEM,
            (true, true) => PRP_NAX_BF_SMEM,
            (true, false) => PRP_NAX_F32_SMEM,
        }
    }

    fn needs(&self) -> Needs {
        if self.prp_fast > 0 {
            return prp_fast_needs(self.prp_fast, self.smem());
        }
        if self.use_nax {
            Needs {
                msl_bfloat: true,
                tensor_ops: true,
                ..Needs::metal(THREADS, self.smem())
            }
        } else {
            Needs::metal(DI_THREADS, self.smem())
        }
    }

    fn accepts(&self, i: usize, f: &dyn Stored) -> bool {
        i < 9 && bit_form(u32::from(self.mask), i as u32, f)
    }

    fn emits_at(&self, out: usize, f: &dyn Stored) -> bool {
        out < 3 && bit_form(u32::from(self.mask), (9 + out) as u32, f)
    }

    fn build_args(&self, step: &Step, phase: u32) -> Vec<Arg> {
        let scratch = if self.is_split() {
            step.out_at(3)
        } else {
            step.out_at(0)
        };
        let cfg = self.gate.to_raw(
            (self.rows, self.dim, self.ks),
            self.mask,
            (true, phase),
            self.rms_eps,
        );
        let mut args = Vec::with_capacity(14);
        args.extend((0..9).map(|i| step.read(i)));
        args.extend([
            step.out_at(0),
            step.out_at(1),
            step.out_at(2),
            scratch,
            Arg::value(&cfg),
        ]);
        args
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let p1_shape = if self.prp_fast > 0 {
            prp_fast_p1(self.prp_fast, self.rows, self.ks)
        } else if self.use_nax {
            Shape::grid(
                (
                    if self.ks > 1 { self.ks } else { 1 },
                    self.rows.div_ceil(16).max(1),
                ),
                THREADS,
            )
        } else {
            Shape::grid((self.ks, self.rows.div_ceil(8).max(1)), DI_THREADS)
        };
        let p1 = Launch {
            args: self.build_args(step, 0),
            shape: p1_shape,
        };
        if !self.is_split() {
            return vec![p1];
        }
        let p2_shape = if self.prp_fast > 0 {
            prp_fast_p2(self.prp_fast, self.rows, self.dim)
        } else if self.use_nax {
            let bx = if self.rows < 80 {
                (self.dim / 8).div_ceil(THREADS).clamp(1, 2)
            } else {
                1
            };
            Shape::grid((bx, self.rows.max(1)), THREADS)
        } else {
            let (bx, thr) = mix_2d_grid(self.rows, self.dim);
            Shape::grid((bx, self.rows.max(1)), thr)
        };
        let p2 = Launch {
            args: self.build_args(step, 1),
            shape: p2_shape,
        };
        vec![p1, p2]
    }

    fn load(&self, _: usize) -> Option<Load> {
        let b = |bit: u32| {
            if ((self.mask >> bit) & 1) != 0 {
                2.0
            } else {
                4.0
            }
        };
        let depth = self.dim * 4;
        let (blks, group, trips) = if self.prp_fast > 0 {
            prp_fast_load(self.prp_fast, self.rows, self.dim, self.ks)
        } else {
            let (tile, group) = if self.use_nax {
                (16, THREADS)
            } else {
                (8, DI_THREADS)
            };
            let rtiles = self.rows.div_ceil(tile).max(1);
            (
                rtiles * self.ks,
                group,
                (self.dim / 64).div_ceil(self.ks).max(1) * 4,
            )
        };
        let mut load = Load {
            threads: blks * group,
            group,
            trips: trips as f64,
            reads: vec![
                (self.rows * depth) as f64 * b(0)
                    + (self.rows * self.dim) as f64 * b(1)
                    + self.dim as f64 * b(8),
                (24 * depth) as f64 * b(4),
            ],
            written: (self.rows * depth) as f64 * b(11)
                + (self.rows * self.dim) as f64 * b(9)
                + (self.rows * 24) as f64 * b(10),
            flight: 512.0,
            group_bytes: self.smem() as f64,
            ..Load::default()
        };
        if self.use_nax {
            let (tile, bk) = if self.prp_fast == 3 {
                (self.rows.max(1), 32)
            } else {
                (16, 64)
            };
            load.trip.tensor_flops = (2 * tile * 24 * bk / group) as f64;
        }
        Some(load)
    }
}

/// Whether `start` reaches `target` along tree argument edges.
fn reaches_target(tree: &Tree, start: T, target: T) -> bool {
    let (mut work, mut seen) = (vec![start], HashSet::new());
    std::iter::from_fn(|| {
        let n = work.pop()?;
        let hit = n == target;
        if !hit && n.0 > target.0 && seen.insert(n) {
            work.extend_from_slice(&tree.node(n).args);
        }
        Some(hit)
    })
    .any(|hit| hit)
}

fn find_proj_site(
    tree: &Tree,
    post_id: T,
    at: T,
    rows: usize,
    depth: usize,
) -> Option<(T, RmsProjSite)> {
    for idx in (post_id.0 + 1)..at.0 {
        let cand = T(idx);
        if let Some(rms) = match_rms_proj(tree, cand)
            && rms.x_id == post_id
            && rms.rows == rows
            && rms.depth == depth
        {
            return Some((cand, rms));
        }
    }
    None
}

/// Proposes 2-output fused post-mix + Sinkhorn + pre-norm.
pub(super) fn propose_post_pre(tree: &Tree, at: T) -> Option<Draft> {
    let pn = match_pre_norm(tree, at)?;
    let post_id = pn.pre.hyper;
    let post = match_post_mix(tree, post_id)?;
    if post.rows != pn.pre.rows
        || post.dim != pn.pre.dim
        || reaches_target(tree, pn.pre.src, post_id)
        || reaches_target(tree, pn.norm_w, post_id)
    {
        return None;
    }
    let tgt = plan_target(tree, post.rows);
    if MhcFuseTune::at(&tree.knobs, tgt).enable() == 0 {
        return None;
    }
    let emit_hyper = tree.root(post_id);
    let reads = [
        post.hyper,
        post.y,
        post.post_src,
        post.comb_src,
        pn.pre.src,
        pn.norm_w,
    ];
    let outs: &[T] = if emit_hyper { &[at, post_id] } else { &[at] };
    let mask = u16::try_from(pack_bf16(tree, &reads, outs)?).ok()?;
    let k = MhcPostPre {
        rows: post.rows,
        dim: post.dim,
        mask,
        emit_hyper,
        gate: GateCfg::from_sites(&post, &pn.pre, pn.norm_eps),
    };
    let draft = Draft::new(k, reads, post.rows * post.dim).choice(1);
    Some(if emit_hyper {
        draft.also(post_id, post.rows * 4 * post.dim)
    } else {
        draft
    })
}

/// Proposes 3-output fused post-mix + Sinkhorn + RMS-proj + pre-norm.
pub(super) fn propose_fuse_all(tree: &Tree, at: T) -> Option<Draft> {
    let pn = match_pre_norm(tree, at)?;
    let post_id = pn.pre.hyper;
    if !tree.root(post_id) || !pn.pre.dim.is_multiple_of(64) {
        return None;
    }
    let post = match_post_mix(tree, post_id)?;
    if post.rows != pn.pre.rows
        || post.dim != pn.pre.dim
        || reaches_target(tree, pn.pre.src, post_id)
        || reaches_target(tree, pn.norm_w, post_id)
    {
        return None;
    }
    let depth = post.dim * 4;
    if u32::try_from(depth).is_err() || u32::try_from(post.rows).is_err() {
        return None;
    }
    let (proj_id, rms) = find_proj_site(tree, post_id, at, post.rows, depth)?;
    let tgt = plan_target(tree, post.rows);
    let tune = MhcFuseTune::at(&tree.knobs, tgt);
    if tune.enable() == 0 {
        return None;
    }
    let nax_hw =
        tree.tensor_ops && tree.msl_bfloat && i32::try_from(depth.saturating_mul(24)).is_ok();
    let raw_fast = tune.prp_fast() as u8;
    let req_fast = if raw_fast == 4 || post.rows <= PRP_FAST_MAX_ROWS {
        raw_fast
    } else {
        0
    };
    let prp_fast = if req_fast == 3 && !nax_hw {
        2
    } else {
        req_fast
    };
    let (use_nax, ks, scratch_len) = if prp_fast > 0 {
        prp_fast_plan(prp_fast, post.rows, post.dim, tree.units, tune.split_k())
    } else {
        let nax_ok = nax_hw && post.rows >= tune.nax_min_rows();
        let chunks = (post.dim / 64).max(1);
        let ks = if nax_ok && post.rows >= tune.nax_single_rows() && tune.split_k().is_none() {
            1
        } else {
            let tile = if nax_ok { 16 } else { 8 };
            let rtiles = post.rows.div_ceil(tile).max(1);
            let auto = tune.split_goal().div_ceil(rtiles).clamp(1, chunks);
            tune.split_k().map_or(auto, |v| v.clamp(1, chunks))
        };
        (nax_ok, ks, post.rows * 26 * ks)
    };
    let reads = [
        post.hyper,
        post.y,
        post.post_src,
        post.comb_src,
        rms.w_id,
        rms.scale,
        rms.base,
        pn.pre.src,
        pn.norm_w,
    ];
    let mask = u16::try_from(pack_bf16(tree, &reads, &[at, proj_id, post_id])?).ok()?;
    let k = MhcPostRmsPre {
        rows: post.rows,
        dim: post.dim,
        ks,
        use_nax,
        prp_fast,
        mask,
        rms_eps: rms.eps,
        gate: GateCfg::from_sites(&post, &pn.pre, pn.norm_eps),
    };
    let mut draft = Draft::new(k, reads, post.rows * post.dim)
        .also(proj_id, post.rows * 24)
        .also(post_id, post.rows * depth)
        .choice(2);
    if k.is_split() {
        draft = draft.scratch(scratch_len);
    }
    Some(draft)
}
