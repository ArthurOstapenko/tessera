//! Fused CUDA `hc_post_norm` and narrow BF16 inject projection.

use crate::kit::plan_target;
use tessera_device::{cuda_rule, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key,
};

use super::{
    MAX_INJ, RocmNormCfg, RocmPostTune, RocmTune, base, flag_bf16, flag_bytes, flag_form,
    form_bf16, match_hc_post_norm, norm_needs, norm_setup, norm_smem, norm_source, norm_stream,
    norm_threads, peel_reshape, with_cuda_define,
};

/// Minimum rows where 1 block/row beats parallel small-M kernels.
pub(super) const INJECT_MIN_ROWS: usize = 33;

fn inject_entry(gated: bool, flags: u8, n_inj: usize) -> &'static str {
    match (gated, flags, n_inj <= 4) {
        (false, 0b11_1111, true) => "cuda_hc_post_norm_inject_bf16",
        (false, 0, true) => "cuda_hc_post_norm_inject_f32",
        (false, _, _) => "cuda_hc_post_norm_inject_mixed",
        (true, 0b1111_1111, true) => "cuda_hc_post_norm_inject_gated_bf16",
        (true, _, _) => "cuda_hc_post_norm_inject_gated_mixed",
    }
}

/// Fused `hc_post_norm` and narrow BF16 inject projection.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_hc_post_norm_inject" } else { "cuda_hc_post_norm_inject" },
    sizes = [self.rows, self.hc, self.hidden, self.n_inj],
    work = self.rows * self.hc * self.hidden * (1 + self.n_inj),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = pni_accepts,
    emits = pni_emits,
    emits_at = pni_emits_at,
    needs = norm_needs(self.hidden, self.rocm, self.rocm_tune.norm_256, true),
    source = pni_source(self),
    launches = pni_launches,
    load = pni_load,
    load_key = load_key((
        self.rows, self.hc, self.hidden, self.n_inj, self.flags, self.inj_flags,
        self.gated, self.s1.to_bits(), self.s2.to_bits(),
        (self.tune, self.rocm, self.rocm_waves, self.rocm_tune, self.slots, self.fold_i8g, self.skip_hn, self.write_inv_rms, self.hyp_cache),
    )),
    row_plan = pni_row_plan(self),
    slice_rows = pni_slice_rows(self, rows),
    pdl,
)]
struct HcPostNormInject {
    rows: usize,
    hc: usize,
    hidden: usize,
    n_inj: usize,
    eps: f32,
    s1: f32,
    s2: f32,
    flags: u8,
    inj_flags: u8,
    gated: bool,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
    rocm_tune: RocmPostTune,
    slots: usize,
    /// Whether output 0 is folded per-128 int8 prep.
    fold_i8g: bool,
    /// Whether `hn` has no external readers.
    skip_hn: bool,
    /// Stores per-row `inv_rms` into `hn` for `hc_up_mix`.
    write_inv_rms: bool,
    /// Keeps `hyper_next` L2-cached for stripped `hc_up_mix`.
    hyp_cache: bool,
}

fn pni_prep_a8_len(rows: usize, k: usize) -> usize {
    let k_pad = k.next_multiple_of(128);
    rows * (k_pad / 4) + rows * (k_pad / 128)
}

fn pni_row_plan(k: &HcPostNormInject) -> Option<tessera_lower::RowPlan> {
    if k.rows == 0 {
        return None;
    }
    let ns = norm_stream(k.hidden, k.slots, k.rocm, k.rocm_tune.norm_256, true);
    let stream_writes = if k.write_inv_rms {
        0
    } else {
        ns * if k.fold_i8g { 8 } else { 4 }
    };
    let packed_writes =
        u16::from(k.fold_i8g) | (u16::from(k.write_inv_rms) << (1 + usize::from(k.fold_i8g)));
    Some(tessera_lower::RowPlan {
        rows: k.rows,
        align: 1,
        min_rows: INJECT_MIN_ROWS,
        row_reads: 0b110_0111,
        packed_reads: 0,
        packed_writes,
        stream_reads: ns * 0b010_0011,
        stream_writes,
    })
}

fn pni_slice_rows(
    k: &HcPostNormInject,
    rows: usize,
) -> Option<(tessera_lower::KernelRef, Vec<usize>)> {
    (k.rows > 0 && rows >= INJECT_MIN_ROWS).then(|| {
        let packed = if k.write_inv_rms {
            let inv = rows * k.hc * if flag_bf16(k.flags, 4) { 2 } else { 1 };
            if k.fold_i8g {
                vec![pni_prep_a8_len(rows, k.hc * k.hidden), 0, inv]
            } else {
                vec![0, inv]
            }
        } else if k.fold_i8g {
            vec![pni_prep_a8_len(rows, k.hc * k.hidden)]
        } else {
            Vec::new()
        };
        (
            tessera_lower::KernelRef::new(HcPostNormInject {
                rows,
                hyp_cache: k.write_inv_rms,
                ..*k
            }),
            packed,
        )
    })
}

fn pni_source(k: &HcPostNormInject) -> tessera_lower::Source {
    let mut s = norm_source(
        k.tune,
        k.rocm_waves,
        inject_entry(k.gated, k.flags, k.n_inj),
        k.slots,
        k.hidden,
        k.flags,
        k.rocm.then_some(RocmNormCfg {
            tune: k.rocm_tune,
            hc: k.hc,
            n_inj: Some(k.n_inj),
        }),
    );
    if !k.rocm && k.hc == 4 && k.n_inj <= 4 {
        s = with_cuda_define(s, "HCP_HC", k.hc);
        s = with_cuda_define(s, "HCP_N_INJ", k.n_inj);
    }
    if k.fold_i8g {
        s = with_cuda_define(s, "HCP_FOLD_I8G", 1);
    }
    if k.skip_hn {
        s = with_cuda_define(s, "HCP_SKIP_HN", 1);
    }
    if k.write_inv_rms {
        s = with_cuda_define(s, "HCP_WRITE_INV_RMS", 1);
    }
    if k.hyp_cache {
        s = with_cuda_define(s, "HCP_CUDA_NT_HYP", 0);
    }
    s
}

fn pni_accepts(k: &HcPostNormInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0..=3 => flag_form(k.flags, i as u8, f),
        4 => f.name() == BF16_FORM.name(),
        5 | 6 if k.gated => flag_form(k.flags, i as u8 + 1, f),
        _ => false,
    }
}

fn pni_emits(k: &HcPostNormInject, f: &dyn Stored) -> bool {
    if k.fold_i8g {
        return f.name() == "f32";
    }
    form_bf16(f) == Some((k.inj_flags & 1) != 0)
}

fn pni_emits_at(k: &HcPostNormInject, out: usize, f: &dyn Stored) -> bool {
    let want = match out.checked_sub(usize::from(k.fold_i8g)) {
        None => return f.name() == "f32",
        Some(0) => (k.inj_flags & 1) != 0,
        Some(1) => flag_bf16(k.flags, 4),
        Some(2) => flag_bf16(k.flags, 5),
        _ => return false,
    };
    form_bf16(f) == Some(want)
}

fn pni_launches(k: &HcPostNormInject, step: &Step) -> Vec<Launch> {
    let n_in = if k.gated { 7 } else { 5 };
    let mut args: Vec<Arg> = (0..n_in).map(|i| step.read(i)).collect();
    if k.fold_i8g {
        args.push(step.out_at(0));
    }
    let o0 = usize::from(k.fold_i8g);
    args.extend([
        step.out_at(o0),
        step.out_at(o0 + 1),
        step.out_at(o0 + 2),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::count(k.n_inj),
        Arg::value(&k.eps),
        Arg::value(&k.s1),
        Arg::value(&k.s2),
        Arg::count(usize::from(k.flags)),
        Arg::count(usize::from(k.inj_flags)),
    ]);
    let nt = norm_threads(k.hidden, k.rocm, k.rocm_tune.norm_256, true);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows,
            down: 1,
            threads: nt,
        },
    }]
}

fn pni_load(k: &HcPostNormInject, _: usize) -> Option<Load> {
    let (h_el, k_dim) = (k.rows * k.hc * k.hidden, k.hc * k.hidden);
    let mut reads = vec![
        flag_bytes(k.flags, 0, h_el),
        flag_bytes(k.flags, 1, k.rows * k.hidden),
        flag_bytes(k.flags, 2, k.rows * k.hc),
        flag_bytes(k.flags, 3, k_dim),
        (2 * k.n_inj * k_dim) as f64,
    ];
    if k.gated {
        reads.extend([
            flag_bytes(k.flags, 6, k.rows * k.hidden),
            flag_bytes(k.flags, 7, k.rows),
        ]);
    }
    let nt = norm_threads(k.hidden, k.rocm, k.rocm_tune.norm_256, true);
    let inj_b = if (k.inj_flags & 1) != 0 { 2 } else { 4 } * k.rows * k.n_inj;
    let hn_b = if k.skip_hn {
        0.0
    } else {
        flag_bytes(k.flags, 4, h_el)
    };
    let fold_b = if k.fold_i8g {
        (h_el + k.rows * (k_dim / 128) * 4) as f64
    } else {
        0.0
    };
    Some(Load {
        threads: k.rows * nt,
        group: nt,
        trips: (k.hc * k.hidden.div_ceil(nt * 8)) as f64,
        reads,
        written: hn_b + flag_bytes(k.flags, 5, h_el) + inj_b as f64 + fold_b,
        flight: nt as f64,
        group_bytes: norm_smem(nt, true) as f64,
        ..Load::default()
    })
}

fn peel_scale(tree: &Tree, id: T, form_inner: bool) -> Option<(T, f32, bool)> {
    let Term::Stage(Stage::Scale(s)) = tree.node(id).term else {
        return Some((id, 1.0, false));
    };
    let inner = tree.node(id).args[0];
    (!tree.root(inner)).then(|| {
        form_bf16(tree.node(if form_inner { inner } else { id }).form).map(|r| (inner, s, r))
    })?
}

struct PniSite {
    kernel: HcPostNormInject,
    reads: Vec<T>,
    mat_id: T,
    hn_id: T,
    post_id: T,
    total: usize,
}

fn match_pni_site(tree: &Tree, at: T, rocm: bool) -> Option<PniSite> {
    let inj_out_bf16 = form_bf16(tree.node(at).form)?;
    let (sig_id, s2, round_sig) = peel_scale(tree, at, true)?;
    if tree.node(sig_id).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let sc1_id = tree.node(sig_id).args[0];
    if tree.root(sc1_id) {
        return None;
    }
    let (mat_id, s1, round_sc1) = peel_scale(tree, sc1_id, false)?;
    let mat = tree.node(mat_id);
    if !s1.is_finite() || !s2.is_finite() || mat.term != Term::Op(Op::Matmul) {
        return None;
    }
    let round_mat = form_bf16(mat.form)?;
    let (hn_id, w_id) = (mat.args[0], mat.args[1]);
    if !tree.root(hn_id)
        || hn_id.0 >= at.0
        || !tree.leaf(w_id)
        || tree.node(w_id).form.name() != BF16_FORM.name()
    {
        return None;
    }
    let [n_inj, k_dim] = tree.node(w_id).shape[..] else {
        return None;
    };
    if !(1..=MAX_INJ).contains(&n_inj)
        || tree.node(hn_id).shape.last() != Some(&k_dim)
        || tree.node(at).shape.last() != Some(&n_inj)
    {
        return None;
    }
    let m = match_hc_post_norm(tree, hn_id)?;
    let target = plan_target(tree, m.pm.rows);
    let min_rows = if rocm {
        RocmTune::at(&tree.knobs, target).inject_min_rows()
    } else {
        INJECT_MIN_ROWS
    };
    if m.pm.rows < min_rows
        || m.pm.hc.checked_mul(m.pm.hidden) != Some(k_dim)
        || u32::try_from(k_dim).is_err()
        || n_inj.checked_mul(k_dim).is_none()
        || m.pm.rows.checked_mul(n_inj) != Some(tree.elements(at))
        || i32::try_from(m.pm.rows).is_err()
    {
        return None;
    }
    // Bail if intermediate nodes read `post_id` or `hn_id`.
    let leaked = |lo: u32, skip: T, target: T| {
        (lo..at.0)
            .map(T)
            .any(|u| u != skip && tree.node(u).args.contains(&target))
    };
    if leaked(m.post_id.0 + 1, m.rms_id, m.post_id) || leaked(hn_id.0 + 1, mat_id, hn_id) {
        return None;
    }
    let inj_flags = u8::from(inj_out_bf16)
        | (u8::from(round_mat) << 1)
        | (u8::from(round_sc1) << 2)
        | (u8::from(round_sig) << 3);
    let mut reads = vec![m.pm.hyper, m.pm.y, m.pm.inj, m.gain_id, w_id];
    if let Some((y2, gate, _, _)) = m.pm.gated {
        reads.extend([y2, gate]);
    }
    let (tune, rocm_waves, rocm_tune, slots) = norm_setup(tree, m.pm.rows, m.pm.hidden, rocm, true);
    let kernel = HcPostNormInject {
        rows: m.pm.rows,
        hc: m.pm.hc,
        hidden: m.pm.hidden,
        n_inj,
        eps: m.eps,
        s1,
        s2,
        flags: m.flags,
        inj_flags,
        gated: m.gated,
        tune,
        rocm,
        rocm_waves,
        rocm_tune,
        slots,
        fold_i8g: false,
        skip_hn: false,
        write_inv_rms: false,
        hyp_cache: false,
    };
    Some(PniSite {
        kernel,
        reads,
        mat_id,
        hn_id,
        post_id: m.post_id,
        total: m.pm.total,
    })
}

fn check_pni_with(tree: &Tree, at: T, rocm: bool) -> Option<Result<Vec<Draft>, String>> {
    let s = match_pni_site(tree, at, rocm)?;
    Some(Ok(vec![
        Draft::new(s.kernel, s.reads, s.kernel.rows * s.kernel.n_inj)
            .also(s.hn_id, s.total)
            .also(s.post_id, s.total),
    ]))
}

/// Folds `hc_post_norm_inject` with per-128 int8 prep.
pub fn hc_inject_i8g_fold(
    tree: &Tree,
    x_t: T,
    dn_at: T,
    (m, k, len): (usize, usize, usize),
) -> Option<Draft> {
    let hn_id = peel_reshape(tree, x_t);
    if !tree.root(hn_id) {
        return None;
    }
    for &u in tree.users(hn_id) {
        let node = tree.node(u);
        if node.term != Term::Op(Op::Matmul) || node.args[0] != hn_id {
            continue;
        }
        // Walk to the outermost inject match.
        let mut cur = u;
        let mut matched = None;
        for _ in 0..=6 {
            if let Some(site) = match_pni_site(tree, cur, false) {
                matched = Some((cur, site));
            }
            let &[next] = tree.users(cur) else {
                break;
            };
            cur = next;
        }
        let Some((inj_id, mut s)) = matched else {
            continue;
        };
        if !tree.root(inj_id)
            && !tree
                .users(inj_id)
                .iter()
                .all(|&usr| matches!(tree.node(usr).term, Term::Op(_)))
        {
            continue;
        }
        let max_fast_hidden =
            norm_threads(s.kernel.hidden, false, false, true) * s.kernel.slots * 8;
        if s.hn_id != hn_id
            || s.kernel.rows != m
            || s.kernel.hc * s.kernel.hidden != k
            || !s.kernel.hidden.is_multiple_of(128)
            || s.kernel.hidden > max_fast_hidden
        {
            continue;
        }
        let mut dn_branch = dn_at;
        let mut c = x_t;
        let mut branch_ok = true;
        while c != hn_id {
            if tree.output(c) || tree.users(c) != [dn_branch] {
                branch_ok = false;
                break;
            }
            dn_branch = c;
            c = tree.node(c).args[0];
        }
        let early = inj_id.0 >= dn_at.0
            || [inj_id, hn_id, s.post_id].into_iter().any(|w| {
                tree.users(w)
                    .iter()
                    .any(|&u| u != dn_branch && inj_id.0 < u.0 && u.0 < dn_at.0)
            });
        if early {
            continue;
        }
        s.kernel.fold_i8g = true;
        s.kernel.skip_hn = s.kernel.n_inj <= 4
            && branch_ok
            && !tree.output(hn_id)
            && tree
                .users(hn_id)
                .iter()
                .all(|&usr| usr == s.mat_id || usr == dn_branch);
        let mut draft = Draft::new(s.kernel, s.reads, len)
            .also(inj_id, s.kernel.rows * s.kernel.n_inj)
            .also(s.hn_id, s.total)
            .also(s.post_id, s.total);
        if !s.kernel.skip_hn
            && s.kernel.n_inj <= 4
            && branch_ok
            && !tree.output(hn_id)
            && flag_bf16(s.kernel.flags, 4)
            && let Some(up_id) = crate::hc_mix::find_up_mix(
                tree,
                [hn_id, dn_at, s.mat_id, dn_branch],
                [s.kernel.rows, s.kernel.hc, s.kernel.hidden],
            )
        {
            let fast = HcPostNormInject {
                skip_hn: true,
                write_inv_rms: true,
                hyp_cache: s.kernel.rows * s.kernel.hc * s.kernel.hidden <= 6 * 1024 * 1024,
                ..s.kernel
            };
            draft = draft.when_chosen_form((up_id, "cuda_hc_up_mix", F32_FORM, true), fast);
        }
        return Some(draft);
    }
    None
}

fn check_post_inject(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_pni_with(tree, at, false)
}

fn check_pni_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_pni_with(tree, at, true)
}

cuda_rule!("cuda_hc_post_norm_inject", check = check_post_inject);
rocm_rule!("rocm_hc_post_norm_inject", check = check_pni_rocm);
