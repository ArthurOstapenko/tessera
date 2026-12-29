//! CUDA fused Hy4 Engram gating and injection rule.

use crate::engram::{
    ENGRAM_LOCAL, EngMeta, build_launch, build_load, form_bf16, match_gate_chain, match_rms_mul,
    pack_flags, peel_expand, peel_expand_any, peel_row_slice, pick_source, shape_matches,
};
use crate::rope_tail::lead_extent;
use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Order, Stage};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Read, Step, T, Term, Tree, load_key,
    plan_target,
};

const HY4_ENGRAM_SRC: &str = include_str!("hy4_engram.cu");
const FAST_THREADS: usize = 384;
const FAST_MAX_HIDDEN: usize = FAST_THREADS * 8;
const DEFAULT_OUT_CS: usize = 64;

const F_H_BF16: u32 = 1 << 0;
const F_V_BF16: u32 = 1 << 1;
const F_K_BF16: u32 = 1 << 2;
const F_PG_BF16: u32 = 1 << 3;
const F_NK_BF16: u32 = 1 << 4;
const F_NQ_BF16: u32 = 1 << 5;
const F_HS_BF16: u32 = 1 << 6;
const F_OUT_BF16: u32 = 1 << 7;
const F_HAS_VB: u32 = 1 << 8;
const F_VB_BF16: u32 = 1 << 9;
const F_HAS_KB: u32 = 1 << 10;
const F_KB_BF16: u32 = 1 << 11;
const F_HAS_MASK: u32 = 1 << 12;
const F_MASK_BF16: u32 = 1 << 13;
const F_MASK_ROW: u32 = 1 << 14;

tessera_device::device_module!(
    hy4_engram_mod = Cuda("hy4_engram.cu", HY4_ENGRAM_SRC, ENGRAM_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_hy4_engram" as Hy4EngramTune;
    enabled = 1, knob 0..=1;
    out_cs = DEFAULT_OUT_CS, knob 0..=(u32::MAX as u64);
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hy4_engram",
    sizes = [self.rows.most(), self.hc, self.hidden],
    work = self.rows.most() * self.hc * self.hidden,
    guess = GUESS * 0.05,
    accepts = hy4_accepts,
    emits = hy4_emits,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    order = Order::PerConfig,
    source = pick_source(
        hy4_engram_mod(),
        self.fast(),
        ["tessera_hy4_engram_bf16", "tessera_hy4_engram_generic"],
    ),
    launches = hy4_launches,
    load = hy4_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.mask_off, self.out_cs)),
    pdl,
)]
struct Hy4Engram {
    rows: Extent,
    hc: usize,
    hidden: usize,
    eps_v: f32,
    eps_q: f32,
    eps_k: f32,
    scale: f32,
    flags: u32,
    mask_off: usize,
    out_cs: u32,
}

impl Hy4Engram {
    fn has(&self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }

    fn fast(&self) -> bool {
        self.has(F_H_BF16)
            && self.has(F_V_BF16)
            && self.has(F_K_BF16)
            && self.has(F_OUT_BF16)
            && self.hidden.is_multiple_of(8)
            && self.hidden <= FAST_MAX_HIDDEN
    }

    fn threads(&self) -> usize {
        if self.fast() { FAST_THREADS } else { 256 }
    }

    fn smem(&self) -> usize {
        (self.threads() / 32) * 12 + 4
    }

    fn opt_idx(&self, has_mask: u32, prev: [u32; 2]) -> Option<usize> {
        self.has(has_mask)
            .then(|| 7 + prev.into_iter().filter(|&m| m != 0 && self.has(m)).count())
    }

    fn meta(&self) -> EngMeta {
        EngMeta {
            rows: self.rows,
            hc: self.hc,
            hidden: self.hidden,
            flags: self.flags,
            threads: self.threads(),
            smem: self.smem(),
        }
    }
}

fn hy4_accepts(k: &Hy4Engram, input: usize, form: &dyn Stored) -> bool {
    const FIXED: [u32; 7] = [
        F_H_BF16, F_V_BF16, F_K_BF16, F_PG_BF16, F_NK_BF16, F_NQ_BF16, F_HS_BF16,
    ];
    if let Some(&bit) = FIXED.get(input) {
        return io_match(k.has(bit), form);
    }
    if k.opt_idx(F_HAS_VB, [0, 0]) == Some(input) {
        return io_match(k.has(F_VB_BF16), form);
    }
    if k.opt_idx(F_HAS_KB, [F_HAS_VB, 0]) == Some(input) {
        return io_match(k.has(F_KB_BF16), form);
    }
    if k.opt_idx(F_HAS_MASK, [F_HAS_VB, F_HAS_KB]) == Some(input) {
        return io_match(k.has(F_MASK_BF16), form);
    }
    false
}

fn hy4_emits(k: &Hy4Engram, form: &dyn Stored) -> bool {
    io_match(k.has(F_OUT_BF16), form)
}

fn hy4_launches(k: &Hy4Engram, step: &Step) -> Vec<Launch> {
    let vb = k
        .opt_idx(F_HAS_VB, [0, 0])
        .map_or_else(|| step.read(0), |i| step.read(i));
    let kb = k
        .opt_idx(F_HAS_KB, [F_HAS_VB, 0])
        .map_or_else(|| step.read(0), |i| step.read(i));
    let mask = match k.opt_idx(F_HAS_MASK, [F_HAS_VB, F_HAS_KB]) {
        Some(i) if k.mask_off == 0 => step.read(i),
        Some(i) => Arg::at(step.reads[i], k.mask_off),
        None => step.read(0),
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        vb,
        kb,
        mask,
        step.out(),
        Arg::value(&k.eps_v),
        Arg::value(&k.eps_q),
        Arg::value(&k.eps_k),
        Arg::value(&k.scale),
    ];
    build_launch(args, k.meta(), Some(k.out_cs))
}

fn hy4_load(k: &Hy4Engram, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let b = |m| if k.has(m) { 2usize } else { 4 };
    let h_elems = rows * k.hc * k.hidden;
    let v_elems = rows * k.hidden;
    let w_elems = k.hc * k.hidden;
    let mut reads = vec![
        (h_elems * b(F_H_BF16)) as f64,
        (v_elems * b(F_V_BF16)) as f64,
        (h_elems * b(F_K_BF16)) as f64,
        (k.hidden * b(F_PG_BF16)) as f64,
        (w_elems * b(F_NK_BF16)) as f64,
        (w_elems * b(F_NQ_BF16)) as f64,
        (w_elems * b(F_HS_BF16)) as f64,
    ];
    if k.has(F_HAS_VB) {
        reads.push((k.hidden * b(F_VB_BF16)) as f64);
    }
    if k.has(F_HAS_KB) {
        reads.push((w_elems * b(F_KB_BF16)) as f64);
    }
    if k.has(F_HAS_MASK) {
        let m_elems = if k.has(F_MASK_ROW) { rows } else { v_elems };
        reads.push((m_elems * b(F_MASK_BF16)) as f64);
    }
    build_load(k.meta(), reads, (h_elems * b(F_OUT_BF16)) as f64)
}

fn peel_bias(tree: &Tree, t: T, want_shape: &[usize], bias_shape: &[usize]) -> Option<(T, T)> {
    let &[a, b] = tree.inner(t, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let rank = want_shape.len();
    for strict in [true, false] {
        for (act, bias) in [(a, b), (b, a)] {
            let (an, bn) = (tree.node(act), tree.node(bias));
            if an.shape != want_shape || !shape_matches(&bn.shape, bias_shape) {
                continue;
            }
            if bn.extents.iter().any(Extent::runtime) {
                continue;
            }
            if strict && bn.shape.len() >= rank {
                continue;
            }
            return Some((act, bias));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct MaskSite {
    node: T,
    off: usize,
    row_only: bool,
}

fn peel_hy4_mask(
    tree: &Tree,
    m_exp: T,
    hc_ax: u32,
    hshape: &[usize],
    row_cnt: usize,
) -> Option<MaskSite> {
    let m_hid = peel_expand(tree, m_exp, hc_ax, hshape)?;
    let hidden = *hshape.last()?;
    if tree.elements(m_hid) != row_cnt * hidden {
        return None;
    }
    let m_sh = tree.node(m_hid).shape.clone();
    if let Some(mut m_row) = peel_expand_any(tree, m_hid, hc_ax, &m_sh)
        && tree.elements(m_row) == row_cnt
    {
        let mut off = 0usize;
        if let Some((inner, st)) = peel_row_slice(tree, m_row, 0)
            && st + row_cnt <= tree.elements(inner)
        {
            (m_row, off) = (inner, st);
        }
        return Some(MaskSite {
            node: m_row,
            off,
            row_only: true,
        });
    }
    Some(MaskSite {
        node: m_hid,
        off: 0,
        row_only: false,
    })
}

#[derive(Clone, Copy)]
struct Hy4Site {
    h: T,
    v: T,
    k: T,
    pg: T,
    nk: T,
    nq: T,
    hs: T,
    vb: Option<T>,
    kb: Option<T>,
    mask: Option<MaskSite>,
    rows: Extent,
    hc: usize,
    hidden: usize,
    eps_v: f32,
    eps_q: f32,
    eps_k: f32,
    scale: f32,
    out_bf: bool,
    out_cs: u32,
}

fn build_draft(tree: &Tree, s: &Hy4Site) -> Option<Draft> {
    let h_bf = form_bf16(tree, s.h)?;
    let v_bf = form_bf16(tree, s.v)?;
    let k_bf = form_bf16(tree, s.k)?;
    let pg_bf = form_bf16(tree, s.pg)?;
    let nk_bf = form_bf16(tree, s.nk)?;
    let nq_bf = form_bf16(tree, s.nq)?;
    let hs_bf = form_bf16(tree, s.hs)?;
    let (has_vb, vb_bf) = match s.vb {
        Some(b) => (true, form_bf16(tree, b)?),
        None => (false, false),
    };
    let (has_kb, kb_bf) = match s.kb {
        Some(b) => (true, form_bf16(tree, b)?),
        None => (false, false),
    };
    let (has_mask, mask_bf, mask_row, mask_off) = match s.mask {
        Some(m) => (true, form_bf16(tree, m.node)?, m.row_only, m.off),
        None => (false, false, false, 0),
    };
    let flags = pack_flags([
        h_bf, v_bf, k_bf, pg_bf, nk_bf, nq_bf, hs_bf, s.out_bf, has_vb, vb_bf, has_kb, kb_bf,
        has_mask, mask_bf, mask_row,
    ]);
    let mut reads = vec![
        Read::Node(s.h),
        Read::Node(s.v),
        Read::Node(s.k),
        Read::Node(s.pg),
        Read::Node(s.nk),
        Read::Node(s.nq),
        Read::Node(s.hs),
    ];
    if let Some(b) = s.vb {
        reads.push(Read::Node(b));
    }
    if let Some(b) = s.kb {
        reads.push(Read::Node(b));
    }
    if let Some(m) = s.mask {
        reads.push(Read::Node(m.node));
    }
    let kernel = Hy4Engram {
        rows: s.rows,
        hc: s.hc,
        hidden: s.hidden,
        eps_v: s.eps_v,
        eps_q: s.eps_q,
        eps_k: s.eps_k,
        scale: s.scale,
        flags,
        mask_off,
        out_cs: s.out_cs,
    };
    Some(Draft::new(kernel, reads, s.rows.most() * s.hc * s.hidden))
}

fn match_delta(
    tree: &Tree,
    h: T,
    delta: T,
    mask: Option<MaskSite>,
    hshape: &[usize],
    rows: Extent,
    (out_bf, out_cs): (bool, u32),
) -> Option<Draft> {
    let &[da, db] = tree.inner(delta, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if tree.node(delta).shape != hshape {
        return None;
    }
    let rank = hshape.len();
    let (hc, hidden) = (hshape[rank - 2], hshape[rank - 1]);
    let (hc_ax, hid_ax, row_cnt) = ((rank - 2) as u32, (rank - 1) as u32, rows.most());

    for (mg_id, br_id) in [(da, db), (db, da)] {
        let Some(&[m0, m1]) = tree.inner(mg_id, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        let Some(&[b0, b1]) = tree.inner(br_id, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        for (main_a, g_exp) in [(m0, m1), (m1, m0)] {
            let Some(main_sig) = peel_expand_any(tree, main_a, hc_ax, hshape) else {
                continue;
            };
            if tree.elements(main_sig) != row_cnt * hidden {
                continue;
            }
            let Some(hs) = [(b0, b1), (b1, b0)].into_iter().find_map(|(mb, sc)| {
                let same =
                    mb == main_a || peel_expand_any(tree, mb, hc_ax, hshape) == Some(main_sig);
                (same && shape_matches(&tree.node(sc).shape, &[hc, hidden])).then_some(sc)
            }) else {
                continue;
            };
            let Some((val_top, pg, eps_v)) = match_rms_mul(tree, main_sig, &[hidden]) else {
                continue;
            };
            if tree.elements(val_top) != row_cnt * hidden {
                continue;
            }
            let Some(gate_hc) = peel_expand(tree, g_exp, hid_ax, hshape) else {
                continue;
            };
            let gate_sh = &tree.node(gate_hc).shape;
            if gate_sh.len() != rank - 1 || gate_sh[rank - 2] != hc {
                continue;
            }
            let Some((p0, p1, scale)) = match_gate_chain(tree, gate_hc, hid_ax) else {
                continue;
            };
            let Some((key_top, nk, nq, eps_q, eps_k)) =
                [(p0, p1), (p1, p0)].into_iter().find_map(|(qb, kb)| {
                    let (q_in, nq, eps_q) = match_rms_mul(tree, qb, &[hc, hidden])?;
                    if q_in != h {
                        return None;
                    }
                    let (k_top, nk, eps_k) = match_rms_mul(tree, kb, &[hc, hidden])?;
                    (tree.elements(k_top) == row_cnt * hc * hidden)
                        .then_some((k_top, nk, nq, eps_q, eps_k))
                })
            else {
                continue;
            };
            let (k_in, kb) = match peel_bias(tree, key_top, hshape, &[hc, hidden]) {
                Some((raw_k, b)) => (tree.strip_reshapes(raw_k), Some(b)),
                None => (tree.strip_reshapes(key_top), None),
            };
            if tree.elements(k_in) != row_cnt * hc * hidden {
                continue;
            }
            let val_sh = tree.node(val_top).shape.clone();
            let (v_in, vb) = match peel_bias(tree, val_top, &val_sh, &[hidden]) {
                Some((raw_v, b)) => {
                    let v_mm = tree.strip_reshapes(raw_v);
                    if tree.elements(v_mm) == row_cnt * hidden {
                        (v_mm, Some(b))
                    } else {
                        (tree.strip_reshapes(val_top), None)
                    }
                }
                None => (tree.strip_reshapes(val_top), None),
            };
            let site = Hy4Site {
                h,
                v: v_in,
                k: k_in,
                pg,
                nk,
                nq,
                hs,
                vb,
                kb,
                mask,
                rows,
                hc,
                hidden,
                eps_v,
                eps_q,
                eps_k,
                scale,
                out_bf,
                out_cs,
            };
            if let Some(draft) = build_draft(tree, &site) {
                return Some(draft);
            }
        }
    }
    None
}

fn check_hy4(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) || end.args.len() != 2 {
        return None;
    }
    let out_form = writable(end.form);
    if !plain_io(out_form) {
        return None;
    }
    let out_bf = out_form.name() == "bf16";
    let rank = end.shape.len();
    if rank < 2 {
        return None;
    }
    let (hc, hidden) = (end.shape[rank - 2], end.shape[rank - 1]);
    if hc == 0 || hidden == 0 {
        return None;
    }
    let rows = lead_extent(&end.extents[..rank - 2])?;
    let row_cnt = rows.most();
    if row_cnt == 0
        || row_cnt > i32::MAX as usize
        || u32::try_from(hc).is_err()
        || u32::try_from(hidden).is_err()
        || row_cnt
            .checked_mul(hc)?
            .checked_mul(hidden)?
            .checked_mul(4)
            .is_none()
    {
        return None;
    }
    let tune = Hy4EngramTune::at(&tree.knobs, plan_target(tree, row_cnt));
    if tune.enabled() == 0 {
        return None;
    }
    let out_cs = u32::try_from(tune.out_cs()).unwrap_or(u32::MAX);
    let hc_ax = (rank - 2) as u32;
    let [a, b] = [end.args[0], end.args[1]];
    for (h, rhs) in [(a, b), (b, a)] {
        if tree.node(h).shape != end.shape {
            continue;
        }
        if let Some(draft) = match_delta(tree, h, rhs, None, &end.shape, rows, (out_bf, out_cs)) {
            return Some(Ok(vec![draft]));
        }
        if let Some(&[ma, mb]) = tree.inner(rhs, &Term::Stage(Stage::Mul))
            && tree.node(rhs).shape == end.shape
        {
            for (delta, m_exp) in [(ma, mb), (mb, ma)] {
                let Some(mask) = peel_hy4_mask(tree, m_exp, hc_ax, &end.shape, row_cnt) else {
                    continue;
                };
                if let Some(draft) = match_delta(
                    tree,
                    h,
                    delta,
                    Some(mask),
                    &end.shape,
                    rows,
                    (out_bf, out_cs),
                ) {
                    return Some(Ok(vec![draft]));
                }
            }
        }
    }
    None
}

cuda_rule!("cuda_hy4_engram", check = check_hy4);
