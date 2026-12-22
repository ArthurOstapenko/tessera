use crate::testing::{host_settings, open_engine, row};
use crate::{Allowed, Steps};
use tessera_graph::Role;
use tessera_lower::{Recipe, Wants};
use tessera_models::decoder::{Config, stepper};
use tessera_models::inkling2::{self, Plain};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

#[test]
fn device_needs_argmax() {
    let mut g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    assert!(Wants::top_of_logits(&g, 0));
    let ink = inkling2::stepper::<Plain>(&inkling2::Config::small());
    assert!(Wants::top_of_logits(&ink, 0));
    // Two token outputs, or two logits outputs.
    for at in [0, 1] {
        let mut two = g.clone();
        let extra = g.entries[0].outputs[at].clone();
        two.entries[0].outputs.push(extra);
        assert!(!Wants::top_of_logits(&two, 0));
    }
    // Token ids that are not the logits' argmax.
    g.entries[0].outputs[0].node = g.entries[0].outputs[1].node;
    assert!(!Wants::top_of_logits(&g, 0));
    g.entries[0].outputs.retain(|o| o.role != Role::Tokens);
    assert!(!Wants::top_of_logits(&g, 0));
}

#[test]
fn tight_budget_picks() {
    let mut c = Config::toy(2, 16);
    c.stack.steps = Steps::Scored;
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(29));
    let mut engine = open_engine(&g, &w, 16, &Recipe::default(), &host_settings());
    let rows = [row(0, 3, 0), row(1, 9, 0)];
    let sets = [0, 0].map(|id| Allowed::Except(vec![id]));
    let want = engine.last_guided(&rows, &sets).unwrap();
    assert_eq!(engine.runner.base().plan.outputs.len(), 2);
    // Only the logits plan, now in place, fits the budget.
    engine.last_logits(&rows).unwrap();
    let base = engine.runner.base_mut();
    base.budget = Some(base.plan.buffers.iter().map(|&b| b as u64).sum());
    assert_eq!(engine.last_guided(&rows, &sets).unwrap(), want);
    assert_eq!(engine.runner.base().plan.outputs.len(), 1);
}

#[test]
fn launch_short_ids() {
    use crate::testing::{loopback_links, open_on};
    use crate::{Engine, Error, Head, Slot, target::tap_fits};
    use tessera_engine_hooks::Pick;
    use tessera_graph::{DimExpr, Node, NodeId, Op, Shape, TensorType, View};
    use tessera_models::hy4::{Config as Hy4, PlainLatent, stepper as hy4_stepper};
    use tessera_run::{SampleRow, VerifyRow};
    for (r, w) in [(2, 4), (usize::MAX, 2)] {
        assert!(matches!(
            tap_fits(Slot::floats(0, 1), r, w),
            Err(Error::Rows)
        ));
    }
    assert!(matches!(tap_fits(Slot::floats(0, 8), 2, 4), Ok((8, true))));
    let mut cfg = Hy4::hy4_small();
    cfg.stack.taps = vec![1];
    let g = hy4_stepper::<PlainLatent>(&cfg);
    let (rows, picks) = ([row(0, 1, 0), row(0, 2, 1)], [Pick::Top; 2]);
    let open = |g, s, c| {
        open_on(
            g,
            Some([s, c]),
            (32, &Recipe::default(), &host_settings()),
            (19, false),
        )
    };
    let run = move |e: &mut Engine, role: Role, fail_cb: bool| match role {
        Role::Tokens => e.verify_picks(&rows, &picks, None).map(drop),
        Role::Logits => {
            let d = VerifyRow::new(SampleRow::new(1.0, 1.0, 0.0, 0.5, 0), 0, 0);
            e.verify_picks(&rows, &[Pick::Draw(d), Pick::Host], None)
                .map(drop)
        }
        _ => {
            let mut cb = |_: u64, _: usize| if fail_cb { panic!("short tap") } else { Ok(()) };
            let head = (Head::Full(None), false);
            e.tapped(
                &rows,
                &[0, 1],
                head,
                &[Role::Tokens],
                (true, false),
                Some(&mut cb),
            )
            .map(drop)
        }
    };
    for role in [Role::Tokens, Role::Taps, Role::Logits] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let g1 = g.clone();
        let f = std::thread::spawn(move || {
            let mut te = open(g1, s1, c1);
            let outs = &te.graph.entries[te.full].outputs;
            let at = outs.iter().position(|p| p.role == role).unwrap();
            let (src, n) = (outs[at].node, te.graph.node(outs[at].node));
            let mut dims = n.ty.shape.0.clone();
            dims[0] = DimExpr::Const(1);
            let ty = TensorType {
                shape: Shape(dims),
                ..n.ty.clone()
            };
            let op = Op::View(View::Slice {
                axis: 0,
                start: 0.into(),
                len: 1.into(),
            });
            let (id, numerics) = (NodeId(te.graph.nodes.len() as u32), n.numerics);
            te.graph.nodes.push(Node {
                op,
                args: vec![src],
                ty,
                numerics,
            });
            te.graph.entries[te.full].outputs[at].node = id;
            let want = if role == Role::Logits {
                Error::Scores
            } else {
                Error::Rows
            };
            matches!(run(&mut te, role, true), Err(e) if std::mem::discriminant(&e) == std::mem::discriminant(&want))
        });
        let mut lead = open(g.clone(), s0, c0);
        let r = run(&mut lead, role, false);
        assert!(f.join().unwrap() && matches!(r, Err(Error::Run(tessera_run::Error::RankOrder))));
    }
}

/// Sampled prefill anchors read the last row.
#[test]
fn sampled_anchor_last() {
    use crate::testing::open_target;
    use tessera_engine_hooks::Hooks;
    use tessera_engine_hooks::sample::{Sampler, Sampling};
    let mut c = Config::toy(2, 32);
    c.stack.taps = vec![1];
    let g = stepper::<Norm, Swiglu>(&c);
    let w = weights(&g, &mut Noise(41));
    let rows: Vec<_> = [3, 9, 4, 7, 1, 5]
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect();
    let last = [rows.len() as u32 - 1];
    let mut same = 0;
    for seed in 0..24 {
        let cfg = Sampling {
            temperature: 1.0,
            top_k: 0,
            seed: Some(seed),
            ..Sampling::default()
        };
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (got, _) = Hooks::prefill_pick(&mut e, &rows, &mut Sampler::new(cfg)).unwrap();
        let mut e = open_target(&g, &w, 32, &host_settings());
        let (mut logits, _, _) = Hooks::logits_local(&mut e, &rows, &last, false, false).unwrap();
        let (want, _) = Sampler::new(cfg).draw_lp(&mut logits, None, &[], None);
        same += usize::from(got == want);
    }
    assert_eq!(same, 24);
}

/// Masked head uses actual token width and declines unprovable masks.
#[test]
fn sparse_vocab_width_guard() {
    use crate::pick::{has_allowed_bit as ok, safe_edits as se};
    use crate::{Allowed::*, Edit, Error, Pins, Site, form::BF16_FORM, form::FP8_FORM};
    use tessera_graph::{DType, NodeId, Op};
    assert!(!ok(&[1 << 31], 31) && ok(&[1 << 30], 31) && ok(&[1 << 31], 32) && !ok(&[0], 32));
    assert!(!ok(&[0, !1], 33) && ok(&[0, 1], 33) && !ok(&[0], 33) && !ok(&[u32::MAX], 0));
    assert!(!ok(&[0, !((1u32 << 28) - 1)], 60) && ok(&[0, 1 << 27], 60));
    let (rows, r, s) = ([row(0, 3, 0)], Recipe::default(), host_settings());
    let mk = |id, add, rep| Edit { id, add, rep };
    let (ed, ovf) = ([mk(2, 100.0, 1.0)], [mk(18, 0.0, 2e38)]);
    let nan_last = |mut w: Vec<crate::Tensor>| {
        let ln = w.last_mut().unwrap();
        *ln = crate::Tensor::f32(ln.shape.clone(), vec![f32::NAN; ln.len()]);
        w
    };
    let (mut ink, mut c) = (inkling2::Config::small(), Config::toy(2, 16));
    (ink.stack.steps, c.stack.steps) = (Steps::Masked, Steps::Masked);
    let mut ink_g = inkling2::stepper::<Plain>(&ink);
    for e in &mut ink_g.entries {
        e.outputs.retain(|o| o.role != Role::Logits);
    }
    tessera_graph::verify(&ink_g).unwrap();
    let ink_w = weights(&ink_g, &mut Noise(41));
    let mut e = open_engine(&ink_g, &ink_w, 16, &r, &s);
    let want = e.last(&rows).unwrap();
    assert!(e.vocab.is_none() && e.mask_vocab() == Some(60) && want[0] < 60);
    for m in [[Few(vec![60])], [Except((0..60).collect())]] {
        assert_eq!(e.last_guided(&rows, &m).unwrap(), want);
        assert_eq!(e.last_edited(&rows, &m, &[&ed]).unwrap(), [2]);
    }
    let mut e = open_engine(&ink_g, &nan_last(ink_w), 16, &r, &s);
    assert_eq!(e.last(&rows).unwrap(), [0]);
    let mut g = stepper::<Norm, Swiglu>(&c);
    let outs = &g.entries[0].outputs;
    let at = outs.iter().position(|o| o.role == Role::Tokens).unwrap();
    let src = outs[at].node;
    let mut n = g.node(src).clone();
    (n.op, n.args) = (Op::Cast(DType::U32), vec![src]);
    g.entries[0].outputs[at].node = NodeId(g.nodes.len() as u32);
    g.nodes.push(n);
    for e in &mut g.entries {
        e.outputs.retain(|o| o.role != Role::Logits);
    }
    tessera_graph::verify(&g).unwrap();
    let gw = weights(&g, &mut Noise(41));
    let mut e = open_engine(&g, &gw, 16, &r, &s);
    let bad = |r: Result<Vec<u32>, Error>| matches!(r, Err(Error::Mask));
    assert!(e.vocab.is_none() && e.mask_vocab().is_none() && bad(e.last(&rows)));
    for m in [[Any], [Few(vec![5])], [One(999_999)], [Bits(vec![0])]] {
        assert!(bad(e.last_guided(&rows, &m)) && bad(e.last_edited(&rows, &m, &[&ed])));
    }
    let mut en = open_engine(&g, &nan_last(gw), 16, &r, &s);
    assert!(bad(en.last(&rows)) && bad(en.last_guided(&rows, &[Any])));
    assert!(bad(en.last_edited(&rows, &[Any], &[&ed])));
    let m18 = |add, rep| mk(18, add, rep);
    assert!(se(&[]) && se(&[m18(-0.5, 1.2), m18(100.0, 1.0)]) && !se(&[m18(-2e38, 1.0); 2]));
    assert!(!se(&[m18(-f32::INFINITY, 1.0)]) && !se(&[m18(f32::NAN, 1.0)]) && !se(&ovf));
    assert!(!se(&[m18(0.0, 1e-38)]) && !se(&[m18(0.0, 0.0)]) && !se(&[m18(0.0, -1.0)]));
    c = Config::toy(4, 32);
    (c.stack.steps, c.stack.vocab) = (Steps::Masked, 32);
    let g = stepper::<Norm, Swiglu>(&c);
    let w0 = weights(&g, &mut Noise(41));
    let mut e = open_engine(&g, &w0, 32, &r, &s);
    let got = e.last_edited(&rows, &[Few(vec![18])], &[&ovf]).unwrap();
    assert!(got[0] < 32 && got == e.last(&rows).unwrap());
    let mut e_nan = open_engine(&g, &nan_last(w0.clone()), 32, &r, &s);
    assert_eq!(e_nan.last(&rows).unwrap(), [0]);
    e_nan.stateful = true;
    assert_eq!(e_nan.last(&rows).unwrap(), [0]);
    let (mut m, mut fv) = (w0.clone(), w0[0].floats().unwrap().to_vec());
    let idx = 8 * m[0].shape[1];
    fv[idx] = -f32::INFINITY;
    m[0] = crate::Tensor::f32(m[0].shape.clone(), fv.clone());
    let mut e_inf = open_engine(&g, &m, 32, &r, &s);
    let four = [row(0, 3, 0), row(1, 9, 0), row(2, 3, 0), row(3, 9, 0)];
    let m4 = [One(8), Few(vec![5]), One(8), Few(vec![5])];
    let got4 = e_inf.last_guided(&four, &m4).unwrap();
    e_inf.stateful = true;
    let g1 = e_inf.last_guided(&rows, &[Few(vec![8])]).unwrap();
    let g2 = e_inf.last_edited(&rows, &[Few(vec![8])], &[&ed]).unwrap();
    assert!(g1[0] < 32 && g1[0] != 8 && g2[0] == 2 && got4 == [g1[0], 5, g1[0], 5]);
    let (mut rf, f38, f58) = (r.clone(), [Few(vec![3, 8])], [Few(vec![5, 8])]);
    rf.pins = Pins::default().site(Site::Logits, BF16_FORM);
    let mut eb = open_engine(&g, &w0, 32, &rf, &s);
    assert!(eb.last_checked(&rows).unwrap() == [3] && eb.last_guided(&rows, &f38).unwrap() == [3]);
    let be = [mk(8, -2.505, 1.0)];
    assert_eq!(eb.last_edited(&rows, &f58, &[&be]).unwrap(), [5]);
    eb.stateful = true;
    assert_eq!(eb.last_guided(&rows, &f38).unwrap(), [3]);
    (fv[idx], rf.pins) = (f32::NAN, Pins::default().site(Site::Logits, FP8_FORM));
    m[0] = crate::Tensor::f32(m[0].shape.clone(), fv);
    let mut ef = open_engine(&g, &m, 32, &rf, &s);
    assert_eq!(ef.last_guided(&rows, &[Bits(vec![256])]).unwrap(), [3]);
    assert_eq!(ef.last_edited(&rows, &[Few(vec![8])], &[&ed]).unwrap(), [2]);
}

#[test]
fn bias_sync_guards() {
    use crate::{BoundedKvConfig, BoundedKvMode, Engine, Error, Slot, Weight};
    use std::sync::Arc;
    use tessera_mem::Buffer;
    use tessera_run::Error as RunError;

    let mut cfg = Config::toy(2, 512);
    (cfg.stack.layers, cfg.stack.heads, cfg.kv_heads) = (1, 4, 2);
    let g = stepper::<Norm, Swiglu>(&cfg);
    let mut bcfg = BoundedKvConfig::default();
    (bcfg.mode, bcfg.sinks, bcfg.merged, bcfg.window, bcfg.slack) =
        (BoundedKvMode::Merge, 64, 64, 64, 64);
    let mut eng =
        Engine::open_bounded(g.clone(), 512, &Recipe::default(), &host_settings(), bcfg).unwrap();
    let ws: Vec<_> = weights(&g, &mut Noise(77))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    eng.load(&ws).unwrap();
    eng.step(&[row(0, 1, 0)]).unwrap();
    let bi = eng.graph.entries[eng.full]
        .inputs
        .iter()
        .position(|p| p.role == Role::SlotBias)
        .unwrap();
    let (pid, orig) = (eng.runner.plan().id, eng.runner.plan().inputs[bi]);
    // Non-SlotBias feed invalidates cache. Generation bump forces full upload.
    let _ = eng.feed_with_ple(&[], &[], pid, &[], 0, None, None, &mut []);
    assert!(eng.bounded.as_ref().unwrap().bias_upload().is_none());
    eng.sync_slot_bias(pid, &[bi]).unwrap();
    let (cur, g0) = (eng.runner.plan().clone(), eng.runner.held().generation());
    let mut big = cur.clone();
    big.buffers[0] += 4096;
    let host = |z, n, _| Ok(Buffer::host(z, n));
    eng.runner.held_mut().bind(&big, host).unwrap();
    eng.runner.held_mut().bind(&cur, host).unwrap();
    assert_ne!(eng.runner.held().generation(), g0);
    eng.sync_slot_bias(pid, &[bi]).unwrap();
    assert_eq!(
        eng.bounded
            .as_ref()
            .unwrap()
            .bias_upload()
            .unwrap()
            .held_gen,
        eng.runner.held().generation()
    );
    // Shape and dtype mismatches reject with InputShape.
    assert!(matches!(
        eng.sync_slot_bias(pid, &[999]),
        Err(Error::Run(RunError::InputShape(999)))
    ));
    Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi].len = orig.len - 1;
    assert!(
        matches!(eng.sync_slot_bias(pid, &[bi]), Err(Error::Run(RunError::InputShape(i))) if i == bi)
    );
    for form in [
        tessera_lower::form::BF16_FORM,
        tessera_lower::form::U32_FORM,
    ] {
        Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi] = Slot { form, ..orig };
        eng.invalidate_bias_upload();
        assert!(
            matches!(eng.sync_slot_bias(pid, &[bi]), Err(Error::Run(RunError::InputShape(i))) if i == bi)
        );
    }
    Arc::make_mut(&mut eng.runner.base_mut().plan).inputs[bi] = orig;
}
