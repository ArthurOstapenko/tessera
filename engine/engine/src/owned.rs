//! Owned attention graphs and their staged weights.

use crate::ranks::{bucket_ranks, graph_row_cap, row_bucket_capped};
use crate::{Engine, Error, Row, launch_of, ranks};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::DimName::{Context, Picks, Rows, Segments};
use tessera_graph::{DimName, Graph, Role};
use tessera_lower::module::Target;
use tessera_lower::{Cache, Device, Plan, Wants, WeightShare};
use tessera_run::{Run, sizer};

/// Staging knobs for a target alongside a drafter.
pub fn draft_knobs(
    ranked: bool,
    budgeted: bool,
    max_batch_rows: Option<usize>,
    verify_rows: usize,
    held_bytes: u64,
    peak: impl FnOnce(Option<usize>) -> u64,
) -> tessera_lower::Knobs {
    let mut defaults = tessera_lower::Knobs::default();
    let pre = max_batch_rows.is_none().then_some(FAST_MAX_ROWS);
    if let Some(rows) = pre {
        let _ = defaults.set("batch:probe_rows", rows as u64);
    }
    if verify_rows > 0 {
        let _ = defaults.set("batch:verify_rows", verify_rows as u64);
    }
    if ranked && budgeted {
        let reserve = peak(pre.or(max_batch_rows)).div_ceil(1 << 20);
        let held = held_bytes / (1 << 20);
        if reserve > 0 {
            let _ = defaults.set("batch:reserve_mib", reserve);
            if held > 0 {
                let _ = defaults.set("batch:held_mib", held.min(reserve));
            }
        }
    }
    defaults
}

/// Prefill/verify row bounds and reserve bytes for staging admission.
fn probe_shapes(
    g: &Graph,
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
) -> ((usize, usize), (u64, u64)) {
    let chip = &device.platform.arch;
    let at = |r, name| {
        device.knobs.at(
            "batch",
            name,
            &Target {
                rows: r as u64,
                chip,
            },
        )
    };
    let max_k = |name| (0..=slots).filter_map(|r| at(r, name)).max().unwrap_or(0);
    let batch = (0..=slots)
        .map(|r| {
            let rows = at(r, "rows").unwrap_or(FAST_MAX_ROWS);
            let fold = at(r, "tail_fold").unwrap_or(25);
            let hi = rows.saturating_add(rows.saturating_mul(fold) / 100);
            rows.max(hi.min(FAST_MAX_ROWS))
        })
        .max()
        .unwrap_or(FAST_MAX_ROWS);
    let tapped = g.entries[full].outputs.iter().any(|o| o.role == Role::Taps);
    let verify = match max_k("verify_rows") {
        0 if tapped => slots.saturating_mul(65),
        0 => slots,
        kv => kv,
    };
    let reserve = (max_k("reserve_mib") as u64).saturating_mul(1 << 20);
    let held_reserve = (max_k("held_mib") as u64).saturating_mul(1 << 20);
    let ranks = bucket_ranks(device);
    let cap = graph_row_cap(g, slots, context, crate::schedule::ring_chunk(g));
    let bucket_clamped = |raw: usize| {
        let clamped = raw.clamp(1, cap.max(1));
        let bucket = row_bucket_capped(clamped, ranks, cap);
        if bucket <= cap { bucket } else { clamped }
    };
    let prefill = bucket_clamped(batch.max(max_k("probe_rows")));
    ((prefill, bucket_clamped(verify)), (reserve, held_reserve))
}

/// Builds owned graph and stages (or defers) whole attention weights.
pub(crate) fn stage_owned(
    (runtime_base, base, split): (&Graph, &Graph, &ranks::Variant),
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    defer: bool,
) -> Result<(ranks::Variant, bool, Option<Plan>, u64), Error> {
    let fb = || Ok((ranks::build_owned(base, min, false), false, None, 0));
    let p = device.division();
    let ranks = p.ranks();
    let is_even = |r: usize| {
        let e = if ranks > 1 { p.rows(r, 0).1 } else { 0 };
        e > 0 && (1..ranks).all(|k| p.rows(r, k).1 == e)
    };
    let r0 = min.max(ranks).next_multiple_of(ranks.max(1));
    if min == 0 || !is_even(r0) {
        return fb();
    }
    let Some((g, min)) = ranks::build_owned(base, min, true) else {
        return Ok((None, false, None, 0));
    };
    if !g
        .weights
        .iter()
        .zip(&base.weights)
        .any(|(w, b)| w.ty.placement != b.ty.placement)
    {
        return Ok((Some((g, min)), false, None, 0));
    }
    let split_own = split
        .as_ref()
        .and_then(|(sg, smin)| ranks::build_owned(sg, *smin, true));
    // Probe full KV capacity without initial dynamic-pool capping.
    let probe_dev = device.clone().with_kept_alloc(None);
    let stateful = g.nodes.iter().any(|n| n.op.recurrent()) || crate::schedule::ring_chunk(&g) > 0;
    let ((prefill, verify), reserve) = probe_shapes(&g, full, (slots, context), device);
    let hi = prefill.max(verify);
    if hi < r0 {
        return fb();
    }
    let pos = context.saturating_sub(1) as u32;
    let make_rows = |n: usize| -> Vec<Row> {
        let m = slots.max(1);
        (0..n)
            .map(|i| Row {
                slot: (i % m) as u32,
                token: 0,
                position: pos,
            })
            .collect()
    };
    let upto = &[Context, Segments];
    let bctx = (
        bucket_ranks(device),
        graph_row_cap(&g, slots, context, crate::schedule::ring_chunk(&g)),
    );
    let (mut seed_sz, _) = launch_of(&make_rows(r0), &[0], slots, context, bctx);
    seed_sz.iter_mut().for_each(|(k, v)| match *k {
        Rows => *v = r0 as u64,
        Picks => *v = (*v).min(r0 as u64),
        _ => {}
    });
    let Ok(plan) = Cache::default()
        .wanting(&g, full, Wants::ALL, &seed_sz, upto, &probe_dev)
        .map(|(p, _)| p.clone())
    else {
        return fb();
    };
    let delta = if runner.held().total() > 0 {
        runner.held().stage_delta(&plan)
    } else {
        sizer::stage_plan_delta(runner.plan(), &plan)
    };
    let stats = (
        delta,
        sizer::largest_full_weight(base, runner.plan(), &plan, ranks),
    );
    let (mut high, mut need) = ((0u64, 0u64, 0u64), 0u64);
    let mut admit = |p: &Plan| {
        let (_, pk, pc, pp) = sizer::plan_parts(p);
        high = (high.0.max(pk), high.1.max(pc), high.2.max(pp));
        let Some(n) = sizer::stage_fits(runner, stats, high, reserve) else {
            return false;
        };
        need = need.max(n);
        true
    };
    if !admit(&plan) {
        return fb();
    }
    let owned_var = Some((g, min));
    let variants = (runtime_base, &owned_var, split, &split_own);
    let fb_variants = (runtime_base, &None, split, &None);
    let mut check = |gr: &Graph, sz: &[(DimName, u64)]| {
        Cache::default()
            .wanting(gr, full, Wants::ALL, sz, upto, &probe_dev)
            .is_ok_and(|(p, _)| admit(p))
    };
    let mut r = 1usize;
    while r <= hi {
        let filled = row_bucket_capped(r, bctx.0, bctx.1);
        r = filled.saturating_add(1);
        let picks: Vec<u32> = (0..filled as u32).collect();
        let rows = make_rows(filled);
        let (mut sizes, _) = launch_of(&rows, &picks, slots, context, bctx);
        let gr = ranks::pick_graph(variants, device, true, filled, &mut sizes);
        if !check(gr, &sizes) {
            return fb();
        }
        // Agreed threshold can rise, falling back to base or split.
        let (mut fb_sz, _) = launch_of(&rows, &picks, slots, context, bctx);
        let fb_gr = ranks::pick_graph(fb_variants, device, true, filled, &mut fb_sz);
        if !std::ptr::eq(fb_gr, gr) && !check(fb_gr, &fb_sz) {
            return fb();
        }
        if stateful && filled <= row_bucket_capped(verify, bctx.0, bctx.1) {
            let (mut sizes, _) = launch_of(&rows, &picks, slots, context, bctx);
            sizes.push((tessera_lower::PEEK, 1));
            let gr = ranks::pick_graph(variants, device, false, filled, &mut sizes);
            if !check(gr, &sizes) {
                return fb();
            }
            let (mut fb_sz, _) = launch_of(&rows, &picks, slots, context, bctx);
            fb_sz.push((tessera_lower::PEEK, 1));
            let fb_gr = ranks::pick_graph(fb_variants, device, false, filled, &mut fb_sz);
            if !std::ptr::eq(fb_gr, gr) && !check(fb_gr, &fb_sz) {
                return fb();
            }
        }
    }
    if defer {
        return match runner.base().validate_stage(&plan) {
            Ok(()) => Ok((
                owned_var,
                true,
                Some(plan),
                need.saturating_sub(runner.held().total()),
            )),
            Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_)) => fb(),
            Err(e) => Err(e.into()),
        };
    }
    match runner.stage_weights(&plan) {
        Ok(()) => Ok((
            owned_var,
            true,
            None,
            need.saturating_sub(runner.held().total()),
        )),
        Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_)) => fb(),
        Err(e) => Err(e.into()),
    }
}

/// Builds non-attention fallbacks when extra weights exist.
pub(crate) fn fallback_pair(
    own_src: &Graph,
    split: &ranks::Variant,
    own_rows: usize,
    used_attn: bool,
    pending: Option<Plan>,
    host_need: u64,
) -> Option<(ranks::Variant, ranks::Variant, Option<Plan>, u64)> {
    let has_extra = ranks::build_owned(own_src, own_rows.max(1), true).is_some_and(|(g, _)| {
        g.weights
            .iter()
            .zip(&own_src.weights)
            .any(|(w, b)| w.ty.placement != b.ty.placement)
    });
    if !has_extra {
        return None;
    }
    let ofb = used_attn
        .then(|| ranks::build_owned(own_src, own_rows, false))
        .flatten();
    let sfb = split
        .as_ref()
        .zip(ofb.as_ref())
        .and_then(|((sg, smin), _)| ranks::build_owned(sg, *smin, false));
    Some((ofb, sfb, pending, host_need))
}

impl Engine {
    /// This rank's slice of `at`, if split.
    pub fn share(&self, at: u32) -> Option<WeightShare> {
        let extra = self.runner.base().has_extra_weight(at)
            || self
                .owned_sync
                .as_ref()
                .and_then(|s| s.2.as_ref())
                .is_some_and(|p| {
                    p.weights
                        .iter()
                        .any(|l| l.weight == at && l.share.is_none())
                });
        (!extra).then(|| self.runner.plan().share(at)).flatten()
    }

    /// Drops staged extra weights back to the base plan.
    fn drop_staged_weights(&mut self) -> Result<(), Error> {
        let row = Row {
            slot: 0,
            token: 0,
            position: 0,
        };
        let (sizes, _) = launch_of(
            &[row],
            &[0],
            self.slots,
            self.context,
            self.row_bucket_ctx(),
        );
        let (base, _) = self.plans.wanting(
            &self.graph,
            self.full,
            Wants::ALL,
            &sizes,
            &[Context, Segments],
            &self.device,
        )?;
        Ok(self.runner.drop_extra_weights(base)?)
    }

    /// Declines deferred staging if weights load before `ready()`.
    pub(crate) fn cancel_pending_stage(&mut self) {
        if let Some((owned_fb, split_fb, pending, host_need)) = self.owned_sync.as_mut()
            && pending.take().is_some()
        {
            self.used_attn = false;
            self.owned = owned_fb.take();
            self.split_owned = split_fb.take();
            *host_need = 0;
            self.plans.clear();
        }
    }

    /// Agrees across ranks on owned-attention variant and row threshold.
    pub(crate) fn sync_owned_attn(&mut self) -> Result<(), Error> {
        let Some((owned_fb, split_fb, pending, host_need)) = self.owned_sync.take() else {
            return Ok(());
        };
        let Some(control) = self.control.as_mut() else {
            return Ok(());
        };
        let min = self.owned.as_ref().map_or(0, |(_, m)| *m);
        let host = sizer::host_id();
        let msg = sizer::encode_owned_vote(self.used_attn, min, host, host_need);
        let votes = control.exchange(&msg).map_err(tessera_run::Error::from)?;
        let (mut all_attn, agreed_min, any_shared, fit) = sizer::merge_owned_votes(&votes, host);
        if all_attn && any_shared {
            let ok = control
                .exchange(&[u8::from(fit)])
                .map_err(tessera_run::Error::from)?;
            all_attn = ok.iter().all(|v| v.first().copied() == Some(1));
        }
        let fail = |why| {
            Error::from(tessera_run::Error::fatal(
                why,
                tessera_run::Error::Inconsistent,
            ))
        };
        let (mut drop_staged, mut any_drop) = (false, false);
        if all_attn {
            let mut fatal = None;
            let status = match pending.map(|p| self.runner.stage_weights(&p)) {
                None | Some(Ok(())) => 1u8,
                Some(Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_))) => 0,
                Some(Err(e)) => {
                    fatal = Some(e.into());
                    2
                }
            };
            let ok = control
                .exchange(&[status])
                .map_err(tessera_run::Error::from)?;
            if let Some(err) = fatal {
                return Err(err);
            }
            if ok.iter().any(|v| v.first().copied() == Some(2)) {
                return Err(fail("peer failed staging"));
            }
            all_attn = ok.iter().all(|v| v.first().copied() == Some(1));
            any_drop = !all_attn && ok.iter().any(|v| v.first().copied() == Some(1));
            drop_staged = !all_attn && !self.runner.base().extra_weights.is_empty();
        } else if self.used_attn {
            drop_staged = !self.runner.base().extra_weights.is_empty();
        }
        let mut drop_err = None;
        if self.used_attn && !all_attn {
            (self.used_attn, self.owned, self.split_owned) = (false, owned_fb, split_fb);
            self.plans.clear();
            if drop_staged {
                drop_err = self.drop_staged_weights().err();
            }
        }
        if any_drop {
            let ctl = self.control.as_mut().expect("control");
            let ok = ctl
                .exchange(&[u8::from(drop_err.is_none())])
                .map_err(tessera_run::Error::from)?;
            if let Some(err) = drop_err {
                return Err(err);
            }
            if !ok.iter().all(|v| v.first().copied() == Some(1)) {
                return Err(fail("peer failed cleanup"));
            }
        } else if let Some(err) = drop_err {
            return Err(err);
        }
        if let Some((_, m)) = &mut self.owned
            && *m != agreed_min
        {
            *m = agreed_min;
            self.plans.clear();
        }
        Ok(())
    }
}
