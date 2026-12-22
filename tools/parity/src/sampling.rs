//! Batch sampling scoping and RNG parity checks.

use std::sync::mpsc;
use tessera_engine::testing::{collect_ids, gen_ids, req};
use tessera_engine::{
    Allowed, Batch, Edit, Engine, Event, Fair, Fault, Guide, Request, Sampling, Steps,
};

fn seeded(seed: u64) -> Sampling {
    Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// Allows a small fixed token set.
struct Few(Vec<u32>);

impl Guide for Few {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Few(self.0.clone()))
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }
}

/// Applies fixed logit edits on every pick.
struct Edits(Vec<Edit>);

impl Guide for Edits {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }

    fn edits(&mut self) -> Vec<Edit> {
        self.0.clone()
    }
}

/// Fixed allowed mask with optional logit edits.
struct MaskGuide {
    allowed: Allowed,
    edits: Vec<Edit>,
}

impl Guide for MaskGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(self.allowed.clone())
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }

    fn edits(&mut self) -> Vec<Edit> {
        self.edits.clone()
    }
}

/// Submits `request` and returns its collected event receiver.
fn submit_rx(batch: &mut Batch<'_>, request: Request) -> mpsc::Receiver<Event> {
    let (tx, rx) = mpsc::channel();
    batch.submit(request, Box::new(move |e| tx.send(e).is_ok()));
    rx
}

/// Runs a pair for `limit` steps, or until completion.
fn run_pair(
    engine: &mut Engine,
    budget: Option<usize>,
    first: Request,
    second: Request,
    limit: Option<usize>,
) -> (Vec<u32>, Vec<u32>) {
    let mut batch = Batch::new(engine, Box::new(Fair));
    if let Some(b) = budget {
        batch.budget(b);
    }
    let rx0 = submit_rx(&mut batch, first);
    let rx1 = submit_rx(&mut batch, second);
    match limit {
        Some(n) => {
            for _ in 0..n {
                assert!(batch.step().unwrap());
            }
        }
        None => while batch.step().unwrap() {},
    }
    drop(batch);
    let e0: Vec<Event> = rx0.try_iter().collect();
    let e1: Vec<Event> = rx1.try_iter().collect();
    (collect_ids(&e0), collect_ids(&e1))
}

type GuideFn = fn() -> Option<Box<dyn Guide>>;
type Case = (&'static str, Steps, GuideFn);

/// Checks greedy decodes stay on `Role::Tokens` for each case.
fn check_cases(
    open: &dyn Fn(Steps, &[&str]) -> Engine,
    knobs: &[&str],
    budget: Option<usize>,
    seed: u64,
    cases: &[Case],
    verify_hold: bool,
) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    for &(label, steps, mk_guide) in cases {
        let mut engine = open(steps, knobs);
        let mk_g = || Request {
            guide: mk_guide(),
            ..req(&[3], 5)
        };
        let mk_s = || Request {
            sampling: seeded(seed),
            ..req(prompt, 4)
        };
        let (got_g, got_s) = run_pair(&mut engine, budget, mk_g(), mk_s(), Some(2));
        assert_eq!(got_g.len(), 2, "{label}: greedy should decode 2 tokens");
        assert!(got_s.is_empty(), "{label}: sampled should still prefill");
        let kernels = engine.kernels();
        assert!(
            kernels.contains_key("argmax"),
            "{label}: greedy step left Role::Tokens path: {kernels:?}"
        );
        if verify_hold {
            // Hold delays sampling past step 4.
            let (g4, s4) = run_pair(&mut engine, budget, mk_g(), mk_s(), Some(4));
            assert_eq!(g4.len(), 4, "{label}: greedy should decode 4 tokens");
            assert!(s4.is_empty(), "{label}: Hold should still hold sampling");
        }
    }
}

/// Verifies greedy decodes stay on `Role::Tokens` during mixed prefill.
pub fn batch_mixed_fast(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let cases: [Case; 3] = [
        ("plain", Steps::Plain, || None),
        ("guided", Steps::Masked, || {
            Some(Box::new(Few(vec![0, 1, 2, 3, 4, 5])))
        }),
        ("edited", Steps::Masked, || {
            Some(Box::new(Edits(vec![Edit {
                id: 0,
                add: -0.5,
                rep: 1.2,
            }])))
        }),
    ];
    check_cases(open, &[], Some(3), 7, &cases, false);
}

/// Verifies `Hold` decode steps stay on `Role::Tokens`.
pub fn batch_hold_fast(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let cases: [Case; 2] = [
        ("plain", Steps::Plain, || None),
        ("guided", Steps::Masked, || {
            Some(Box::new(Few(vec![0, 1, 2, 3, 4, 5])))
        }),
    ];
    let knobs = &["batch:prefill_rows=2", "batch:decode_steps=2"];
    check_cases(open, knobs, None, 11, &cases, true);
}

/// Verifies mixed batches match solo under `spec:exact_sampled=1`.
pub fn batch_exact_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let configs: [&[&str]; 2] = [
        &["spec:exact_sampled=1"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    for knobs in configs {
        let mut engine = open(Steps::Masked, knobs);
        let budget = (knobs.len() == 1).then_some(3);
        let mk_g = || Request {
            guide: Some(Box::new(Few(vec![0, 1, 2, 3, 4, 5]))),
            ..req(&[3], 6)
        };
        let solo_g = gen_ids(&mut engine, req(&[3], 6));
        let solo_guided = gen_ids(&mut engine, mk_g());
        for seed in 0..6 {
            let mk_s = || Request {
                sampling: seeded(seed),
                ..req(prompt, 6)
            };
            let solo_s = gen_ids(&mut engine, mk_s());
            let (got_g, got_s) = run_pair(&mut engine, budget, req(&[3], 6), mk_s(), None);
            assert_eq!(got_g, solo_g, "greedy mismatch seed={seed} knobs={knobs:?}");
            assert_eq!(
                got_s, solo_s,
                "sampled mismatch seed={seed} knobs={knobs:?}"
            );
            let (got_gg, got_gs) = run_pair(&mut engine, budget, mk_g(), mk_s(), None);
            assert_eq!(got_gg, solo_guided, "guided mismatch seed={seed}");
            assert_eq!(got_gs, solo_s, "guided sampled mismatch seed={seed}");
        }
    }
}

/// Verifies unsorted `Allowed::Few` breaks ties by lowest id.
pub fn batch_hold_sparse_tie(open_tied: &dyn Fn(Steps, &[&str]) -> Engine) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    for knobs in configs {
        let mut engine = open_tied(Steps::Masked, knobs);
        let mk_g = || Request {
            guide: Some(Box::new(Few(vec![5, 1]))),
            ..req(&[3], 5)
        };
        let mk_s = || Request {
            sampling: seeded(11),
            ..req(prompt, 4)
        };
        let (got_g, got_s) = run_pair(&mut engine, None, mk_g(), mk_s(), Some(4));
        assert!(got_s.is_empty(), "Hold should delay sampling: {knobs:?}");
        let kernels = engine.kernels();
        assert!(
            kernels.contains_key("argmax"),
            "Hold guided greedy left Role::Tokens path ({knobs:?}): {kernels:?}"
        );
        let ref_req = Request {
            logprobs: Some(0),
            ..mk_g()
        };
        let (ref_g, ref_s) = run_pair(&mut engine, None, ref_req, mk_s(), Some(4));
        assert!(
            ref_s.is_empty(),
            "Hold ref should delay sampling: {knobs:?}"
        );
        assert_eq!(got_g, vec![1, 1, 1, 1], "knobs={knobs:?}");
        assert_eq!(got_g, ref_g, "sparse tie-break diverged ({knobs:?})");
    }
}

/// Verifies `spec:exact_sampled=0` RNG parity without double draws.
pub fn batch_off_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let mut engine = open(Steps::Masked, &[]);
    for seed in 0..6 {
        let mk_s = || Request {
            sampling: seeded(seed),
            ..req(prompt, 6)
        };
        // Two mixed fast-path steps, then one pure Filled step.
        let (_, fast) = run_pair(&mut engine, Some(3), req(&[3], 2), mk_s(), None);
        // Three mixed host-logit steps, zero Filled steps.
        let host_g = Request {
            logprobs: Some(0),
            ..req(&[3], 4)
        };
        let (_, with_lp) = run_pair(&mut engine, Some(3), host_g, mk_s(), None);
        let other_s = Request {
            sampling: seeded(99),
            ..req(&[3], 4)
        };
        let (_, both_s) = run_pair(&mut engine, Some(3), other_s, mk_s(), None);
        assert_eq!(
            fast, with_lp,
            "seed={seed}: fast path diverged from logprobs"
        );
        assert_eq!(with_lp, both_s, "seed={seed}: logprobs double-drew RNG");
    }
}

/// Runs one `Hold` mask case against `logprobs`.
fn check_hold_mask(
    engine: &mut Engine,
    knobs: &[&str],
    label: &str,
    vocab: u32,
    allowed: &Allowed,
    edits: &[Edit],
) -> Vec<u32> {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let mk_g = || Request {
        guide: Some(Box::new(MaskGuide {
            allowed: allowed.clone(),
            edits: edits.to_vec(),
        })),
        ..req(&[3], 5)
    };
    let mk_s = || Request {
        sampling: seeded(11),
        ..req(prompt, 4)
    };
    let (got_g, got_s) = run_pair(engine, None, mk_g(), mk_s(), Some(4));
    assert!(got_s.is_empty(), "{label}: Hold should delay ({knobs:?})");
    let kernels = engine.kernels();
    assert!(
        kernels.contains_key("argmax"),
        "{label}: fast path left Role::Tokens ({knobs:?}): {kernels:?}"
    );
    let ref_req = Request {
        logprobs: Some(0),
        ..mk_g()
    };
    let (ref_g, ref_s) = run_pair(engine, None, ref_req, mk_s(), Some(4));
    assert!(
        ref_s.is_empty(),
        "{label}: Hold ref should delay ({knobs:?})"
    );
    assert_eq!(got_g.len(), 4, "{label}: expected 4 tokens ({knobs:?})");
    assert!(
        got_g.iter().all(|&id| id < vocab),
        "{label}: emitted OOV id in {got_g:?} (vocab={vocab}, {knobs:?})"
    );
    assert_eq!(got_g, ref_g, "{label}: diverged from logprobs ({knobs:?})");
    got_g
}

/// Verifies empty effective masks fall back to unrestricted argmax.
pub fn batch_empty_mask_parity(open: &dyn Fn(Steps, &[&str]) -> Engine, vocab: u32) {
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    let mut empty_cases: Vec<(&'static str, Allowed)> = vec![
        ("all_oov_few", Allowed::Few(vec![999_999])),
        ("empty_few", Allowed::Few(vec![])),
        ("zero_bits", Allowed::Bits(vec![0])),
        ("except_all", Allowed::Except((0..vocab).collect())),
    ];
    if vocab < 32 {
        empty_cases.push(("pad_bit_few", Allowed::Few(vec![vocab])));
    }
    let boost = [Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    for knobs in configs {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed) in &empty_cases {
            check_hold_mask(&mut engine, knobs, label, vocab, allowed, &[]);
            let got = check_hold_mask(&mut engine, knobs, label, vocab, allowed, &boost);
            assert_eq!(got, vec![2, 2, 2, 2], "{label}: edit lost ({knobs:?})");
        }
        let partial = Allowed::Few(vec![5, 999_999]);
        let got = check_hold_mask(&mut engine, knobs, "partial_oov", vocab, &partial, &[]);
        assert_eq!(got, vec![5, 5, 5, 5], "partial OOV mismatch ({knobs:?})");
    }
}

/// Verifies graphs without `Role::Logits` still guard sparse.
pub fn batch_no_logits_guard(
    open_no_logits: &dyn Fn(Steps, &[&str]) -> Engine,
    open_ref: &dyn Fn(Steps, &[&str]) -> Engine,
    vocab: u32,
) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let knobs = &["batch:prefill_rows=2", "batch:decode_steps=2"];
    let mut engine = open_no_logits(Steps::Masked, knobs);
    let mut reference = open_ref(Steps::Masked, knobs);
    let allowed = Allowed::Few(vec![999_999]);
    let mk_g = || Request {
        guide: Some(Box::new(MaskGuide {
            allowed: allowed.clone(),
            edits: Vec::new(),
        })),
        ..req(&[3], 5)
    };
    let mk_s = || Request {
        sampling: seeded(11),
        ..req(prompt, 4)
    };
    let (got_g, got_s) = run_pair(&mut engine, None, mk_g(), mk_s(), Some(4));
    let ref_req = Request {
        logprobs: Some(0),
        ..mk_g()
    };
    let (ref_g, ref_s) = run_pair(&mut reference, None, ref_req, mk_s(), Some(4));
    assert!(got_s.is_empty() && ref_s.is_empty());
    assert!(
        got_g.iter().all(|&id| id < vocab),
        "OOV id without Role::Logits: {got_g:?}"
    );
    assert_eq!(got_g, ref_g, "diverged without Role::Logits");
}

/// Verifies stripped-logits masked Hold matches unstripped reference.
pub fn batch_stripped_mask_parity(
    open_stripped: &dyn Fn(Steps, &[&str]) -> Engine,
    open_ref: &dyn Fn(Steps, &[&str]) -> Engine,
    vocab: u32,
    masks: &[(&str, Allowed)],
) {
    let prompt = &[1, 2, 3, 4, 5, 6, 7, 8];
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    let boost = [Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    for knobs in configs {
        let mut stripped = open_stripped(Steps::Masked, knobs);
        let mut reference = open_ref(Steps::Masked, knobs);
        for (label, allowed) in masks {
            for edits in [&[][..], &boost[..]] {
                let mk_g = || Request {
                    guide: Some(Box::new(MaskGuide {
                        allowed: allowed.clone(),
                        edits: edits.to_vec(),
                    })),
                    ..req(&[3], 5)
                };
                let mk_s = || Request {
                    sampling: seeded(11),
                    ..req(prompt, 4)
                };
                let (got_g, got_s) = run_pair(&mut stripped, None, mk_g(), mk_s(), Some(4));
                assert!(got_s.is_empty(), "{label}: Hold should delay ({knobs:?})");
                let kernels = stripped.kernels();
                assert!(
                    kernels.contains_key("argmax"),
                    "{label}: stripped left Role::Tokens ({knobs:?}): {kernels:?}"
                );
                assert_eq!(got_g.len(), 4, "{label}: expected 4 tokens ({knobs:?})");
                assert!(
                    got_g.iter().all(|&id| id < vocab),
                    "{label}: stripped emitted OOV {got_g:?} (vocab={vocab}, {knobs:?})"
                );
                let (ref_fast, ref_s) = run_pair(&mut reference, None, mk_g(), mk_s(), Some(4));
                assert!(ref_s.is_empty());
                let ref_lp_req = Request {
                    logprobs: Some(0),
                    ..mk_g()
                };
                let (ref_lp, ref_lp_s) =
                    run_pair(&mut reference, None, ref_lp_req, mk_s(), Some(4));
                assert!(ref_lp_s.is_empty());
                assert_eq!(got_g, ref_fast, "{label}: stripped != ref fast ({knobs:?})");
                assert_eq!(
                    got_g, ref_lp,
                    "{label}: stripped != ref logprobs ({knobs:?})"
                );
                if !edits.is_empty() {
                    assert_eq!(got_g, vec![2, 2, 2, 2], "{label}: edit lost ({knobs:?})");
                }
            }
        }
    }
}

/// Runs dropped, kept, and logprobs owner variants for one request.
fn check_owner_triple(
    engine: &mut Engine,
    knobs: &[&str],
    label: &str,
    steps: usize,
    require_argmax: bool,
    mk_g: impl Fn() -> Request,
) -> Vec<u32> {
    let mk_drop = || Request {
        sampling: seeded(11),
        ..req(&[1, 2, 3, 4, 5, 6, 7, 8], 4)
    };
    let mk_kept = || Request {
        sampling: seeded(11),
        ..req(&[1], 5)
    };
    let (drop_g, drop_s) = run_pair(engine, None, mk_g(), mk_drop(), Some(steps));
    assert!(drop_s.is_empty(), "{label}: Hold should drop ({knobs:?})");
    if require_argmax {
        assert!(
            engine.kernels().contains_key("argmax"),
            "{label}: dropped path left argmax ({knobs:?})"
        );
    }
    let (kept_g, kept_s) = run_pair(engine, None, mk_g(), mk_kept(), Some(steps));
    assert_eq!(
        kept_s.len(),
        steps,
        "{label}: sampled partner not kept ({knobs:?})"
    );
    let lp_req = Request {
        logprobs: Some(0),
        ..mk_g()
    };
    let (lp_g, lp_s) = run_pair(engine, None, lp_req, mk_drop(), Some(steps));
    assert!(lp_s.is_empty(), "{label}: lp Hold should drop ({knobs:?})");
    assert_eq!(
        drop_g.len(),
        steps,
        "{label}: expected {steps} tokens ({knobs:?})"
    );
    assert_eq!(drop_g, kept_g, "{label}: dropped != kept ({knobs:?})");
    assert_eq!(drop_g, lp_g, "{label}: dropped != logprobs ({knobs:?})");
    drop_g
}

/// Verifies short `Allowed::Bits` parity across owner states.
pub fn batch_short_bits_parity(open: &dyn Fn(Steps, &[&str]) -> Engine, tied: bool) {
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    let cases: [(&str, Allowed, [u32; 3]); 3] = [
        ("bits_zero", Allowed::Bits(vec![0]), [32, 32, 34]),
        ("bits_bit5", Allowed::Bits(vec![1 << 5]), [5, 5, 34]),
        ("bits_empty", Allowed::Bits(vec![]), [0, 2, 34]),
    ];
    let ed_ban = [Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    let ed_tail = [Edit {
        id: 34,
        add: 100.0,
        rep: 1.0,
    }];
    let edit_sets: [(&str, &[Edit]); 3] = [
        ("none", &[]),
        ("boost_banned", &ed_ban),
        ("boost_tail", &ed_tail),
    ];
    for knobs in configs {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed, tied_want) in &cases {
            let explicit = Allowed::Bits(allowed.bits(2));
            for (ei, (elabel, edits)) in edit_sets.iter().enumerate() {
                let mk_g = |a: &Allowed| Request {
                    guide: Some(Box::new(MaskGuide {
                        allowed: a.clone(),
                        edits: edits.to_vec(),
                    })),
                    ..req(&[3], 5)
                };
                let tag = format!("{label}/{elabel}");
                let drop_g =
                    check_owner_triple(&mut engine, knobs, &tag, 4, true, || mk_g(allowed));
                let mk_drop = Request {
                    sampling: seeded(11),
                    ..req(&[1, 2, 3, 4, 5, 6, 7, 8], 4)
                };
                let (exp_g, exp_s) = run_pair(&mut engine, None, mk_g(&explicit), mk_drop, Some(4));
                assert!(exp_s.is_empty());
                assert_eq!(drop_g, exp_g, "{tag}: dropped != explicit ({knobs:?})");
                if tied {
                    assert_eq!(
                        drop_g,
                        vec![tied_want[ei]; 4],
                        "{tag}: tied expected {} ({knobs:?})",
                        tied_want[ei]
                    );
                }
            }
        }
    }
}

/// Verifies stop-banned OOV `Allowed::One` stays in bounds.
pub fn batch_stop_oov_parity(
    open: &dyn Fn(Steps, &[&str]) -> Engine,
    vocab: u32,
    allowed: &Allowed,
    stop: &[u32],
    tied: bool,
) {
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    let boost = [Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    for knobs in configs {
        let mut engine = open(Steps::Masked, knobs);
        for edits in [&[][..], &boost[..]] {
            let mk_g = || Request {
                guide: Some(Box::new(MaskGuide {
                    allowed: allowed.clone(),
                    edits: edits.to_vec(),
                })),
                min_tokens: 2,
                stop: stop.to_vec(),
                ..req(&[3], 5)
            };
            let drop_g = check_owner_triple(&mut engine, knobs, "stop_oov", 2, true, mk_g);
            assert!(
                drop_g.iter().all(|&id| id < vocab),
                "OOV id in {drop_g:?} (vocab={vocab}, {knobs:?})"
            );
            if !edits.is_empty() {
                assert_eq!(drop_g, vec![2, 2], "edit lost ({knobs:?})");
            } else if tied {
                assert_eq!(drop_g, vec![0, 0], "tied expected 0 ({knobs:?})");
            }
        }
    }
}

/// Verifies unsafe edits match host across owners.
pub fn batch_edit_overflow_parity(open: &dyn Fn(Steps, &[&str]) -> Engine, vocab: u32) {
    use tessera_engine::testing::row;
    let configs: [&[&str]; 2] = [
        &["batch:prefill_rows=2", "batch:decode_steps=2"],
        &[
            "spec:exact_sampled=1",
            "batch:prefill_rows=2",
            "batch:decode_steps=2",
        ],
    ];
    let ed = |id, add, rep| Edit { id, add, rep };
    let cases: Vec<(&str, Allowed, Vec<Edit>, Option<u32>)> = vec![
        (
            "rep_overflow",
            Allowed::Few(vec![18]),
            vec![ed(18, 0.0, 2e38)],
            None,
        ),
        (
            "add_neg_inf",
            Allowed::Few(vec![18]),
            vec![ed(18, f32::NEG_INFINITY, 1.0)],
            None,
        ),
        (
            "merged_add_overflow",
            Allowed::Few(vec![18]),
            vec![ed(18, -2e38, 1.0), ed(18, -2e38, 1.0)],
            None,
        ),
        (
            "neg_rep_no_unmask",
            Allowed::Few(vec![5]),
            vec![ed(18, 0.0, -1.0)],
            Some(5),
        ),
        (
            "tiny_rep_overflow",
            Allowed::Any,
            vec![ed(18, 0.0, 1e-38)],
            None,
        ),
        (
            "tiny_rep_pos_overflow",
            Allowed::Any,
            vec![ed(8, 0.0, 1e-38)],
            None,
        ),
    ];
    for knobs in configs {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed, edits, want_const) in &cases {
            let mk_g = || Request {
                guide: Some(Box::new(MaskGuide {
                    allowed: allowed.clone(),
                    edits: edits.clone(),
                })),
                ..req(&[3], 5)
            };
            let drop_g = check_owner_triple(&mut engine, knobs, label, 4, false, mk_g);
            assert!(
                drop_g.iter().all(|&id| id < vocab),
                "{label}: OOV sentinel in {drop_g:?} (vocab={vocab}, {knobs:?})"
            );
            if let Some(id) = want_const {
                assert_eq!(drop_g, vec![*id; 4], "{label}: expected {id} ({knobs:?})");
            }
        }
        // `ban([5])` narrows `Few([5, 18])` to `Allowed::One(18)` on host.
        let mk_one = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![5, 18]),
                edits: vec![ed(18, 0.0, 2e38)],
            })),
            min_tokens: 2,
            stop: vec![5],
            ..req(&[3], 5)
        };
        let drop_g = check_owner_triple(&mut engine, knobs, "one_overflow", 2, false, mk_one);
        assert!(
            drop_g.iter().all(|&id| id < vocab && id != 18),
            "one_overflow: bad pick {drop_g:?} ({knobs:?})"
        );
    }
    let mut engine = open(Steps::Masked, &[]);
    let rows = [row(0, 3, 0)];
    let ovf = [ed(18, 0.0, 2e38)];
    let want = engine.last(&rows).unwrap()[0];
    let direct = engine
        .last_edited(&rows, &[Allowed::One(18)], &[&ovf])
        .unwrap()[0];
    assert_ne!(want, 18);
    assert!(direct < vocab);
    assert_eq!(direct, want, "direct last_edited One(18) overflow mismatch");
}

/// Computes finite-only host argmax after `edits` and `allowed`.
fn host_pick(
    engine: &mut Engine,
    rows: &[tessera_engine::Row],
    allowed: &[Allowed],
    edits: &[&[Edit]],
) -> Vec<u32> {
    let (mut logits, v) = engine.last_logits(rows).unwrap();
    let argmax = |row: &[f32], allow: Option<&Allowed>| {
        let mut best: Option<(u32, f32)> = None;
        for (i, &val) in row.iter().enumerate() {
            let id = i as u32;
            let ok = allow.is_none_or(|al| al.allows(id));
            if ok
                && val.is_finite()
                && best.is_none_or(|(bi, bv)| val > bv || (val == bv && id < bi))
            {
                best = Some((id, val));
            }
        }
        best.map(|(id, _)| id)
    };
    (0..allowed.len())
        .map(|k| {
            let r = &mut logits[k * v..(k + 1) * v];
            for ed in edits[k] {
                if let Some(x) = r.get_mut(ed.id as usize) {
                    *x = if *x >= 0.0 { *x / ed.rep } else { *x * ed.rep } + ed.add;
                }
            }
            argmax(r, Some(&allowed[k]))
                .or_else(|| argmax(r, None))
                .unwrap_or(0)
        })
        .collect()
}

/// Verifies safe edits overflowing to `+inf` match host.
pub fn batch_scaled_inf_parity(open_scaled: &dyn Fn(Steps, &[&str]) -> Engine) {
    use tessera_engine::testing::row;
    let r0 = [row(0, 3, 0)];
    let ed_tiny = [Edit {
        id: 8,
        add: 0.0,
        rep: 1e-6,
    }];
    for knobs in HOLD_CFGS {
        let mut e = open_scaled(Steps::Masked, knobs);
        let mk_c0 = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![5, 8]),
                edits: ed_tiny.to_vec(),
            })),
            ..req(&[3], 5)
        };
        let got0 = check_owner_triple(&mut e, knobs, "scaled_edit_inf", 4, true, mk_c0);
        let want0 = host_pick(&mut e, &r0, &[Allowed::Few(vec![5, 8])], &[&ed_tiny]);
        assert_eq!(got0[0], 5, "scaled_edit_inf step 0 ({knobs:?})");
        assert_eq!(want0, vec![5]);
        assert_eq!(
            e.last_edited(&r0, &[Allowed::Few(vec![5, 8])], &[&ed_tiny])
                .unwrap(),
            want0
        );
    }
}

/// Verifies raw `+inf` logits and selective 2-row recovery match host.
pub fn batch_raw_inf_parity(open_inf: &dyn Fn(Steps, &[&str]) -> Engine) {
    use tessera_engine::testing::row;
    let r0 = [row(0, 3, 0)];
    for knobs in HOLD_CFGS {
        let mut e = open_inf(Steps::Masked, knobs);
        let mk_few = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![5, 8]),
                edits: Vec::new(),
            })),
            ..req(&[3], 5)
        };
        let got1 = check_owner_triple(&mut e, knobs, "raw_inf_few", 4, true, mk_few);
        assert_eq!(got1[0], 5, "raw_inf_few step 0 ({knobs:?})");
        assert_eq!(
            e.last_guided(&r0, &[Allowed::Few(vec![5, 8])]).unwrap(),
            vec![5]
        );
        let mk_stop = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![5, 8]),
                edits: Vec::new(),
            })),
            min_tokens: 2,
            stop: vec![5],
            ..req(&[3], 5)
        };
        let got2 = check_owner_triple(&mut e, knobs, "raw_inf_stop", 2, false, mk_stop);
        let want_one = host_pick(&mut e, &r0, &[Allowed::One(8)], &[&[]]);
        assert_eq!(got2[0], want_one[0], "raw_inf_stop step 0 ({knobs:?})");
        assert_ne!(got2[0], 8);
        assert_eq!(e.last_guided(&r0, &[Allowed::One(8)]).unwrap(), want_one);
        let got3 = check_owner_triple(&mut e, knobs, "raw_inf_plain", 4, true, || req(&[3], 5));
        let want_plain = host_pick(&mut e, &r0, &[Allowed::Any], &[&[]]);
        assert_eq!(got3[0], want_plain[0], "raw_inf_plain step 0 ({knobs:?})");
        assert_ne!(got3[0], 8);
    }
    // Selective recovery: row 0 normal finite, row 1 all-allowed non-finite.
    let mut e = open_inf(Steps::Masked, &[]);
    let two = [row(0, 3, 0), row(1, 9, 0)];
    for masks in [
        [Allowed::Few(vec![5]), Allowed::One(8)],
        [Allowed::Few(vec![5]), Allowed::Bits(vec![1 << 8])],
    ] {
        let want = host_pick(&mut e, &two, &masks, &[&[], &[]]);
        assert_eq!(want[0], 5);
        assert_ne!(want[1], 8);
        assert_eq!(e.last_guided(&two, &masks).unwrap(), want);
        assert_eq!(e.last_edited(&two, &masks, &[&[], &[]]).unwrap(), want);
    }
}

/// Verifies all-`NaN` weights never emit the width sentinel.
pub fn batch_all_nan_parity(open_nan: &dyn Fn(Steps, &[&str]) -> Engine, vocab: u32) {
    use tessera_engine::testing::row;
    let r0 = [row(0, 3, 0)];
    for knobs in HOLD_CFGS {
        let mut e = open_nan(Steps::Masked, knobs);
        let got = check_owner_triple(&mut e, knobs, "all_nan_plain", 4, true, || req(&[3], 5));
        assert_eq!(
            got,
            vec![0; 4],
            "all_nan_plain emitted sentinel ({knobs:?})"
        );
        assert!(got.iter().all(|&id| id < vocab));
        assert_eq!(e.last(&r0).unwrap(), vec![0]);
    }
    // Pure greedy pair with all-NaN weights uses Engine::last sentinel guard.
    let mut e = open_nan(Steps::Plain, &[]);
    let (g0, g1) = run_pair(&mut e, None, req(&[3], 2), req(&[9], 2), Some(2));
    assert_eq!(g0, vec![0, 0]);
    assert_eq!(g1, vec![0, 0]);
}

/// Verifies bounded KV parity for non-finite masks and all-`NaN` `last`.
pub fn batch_bounded_inf_parity(
    open_inf: &dyn Fn(Steps, &[&str]) -> Engine,
    open_nan: &dyn Fn(Steps, &[&str]) -> Engine,
    vocab: u32,
) {
    use tessera_engine::testing::row;
    let boost = vec![Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    for knobs in HOLD_CFGS {
        let mut e = open_inf(Steps::Masked, knobs);
        let mk_few = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![8]),
                edits: Vec::new(),
            })),
            ..req(&[3], 5)
        };
        let got_g = check_owner_triple(&mut e, knobs, "bounded_inf_few", 3, false, mk_few);
        assert!(got_g.iter().all(|&id| id < vocab && id != 8));
        let mk_ed = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![8]),
                edits: boost.clone(),
            })),
            ..req(&[3], 5)
        };
        let got_e = check_owner_triple(&mut e, knobs, "bounded_inf_edit", 3, false, mk_ed);
        assert_eq!(got_e, vec![2; 3], "bounded_inf_edit lost edit ({knobs:?})");
    }
    let mut e_nan = open_nan(Steps::Masked, &[]);
    assert_eq!(e_nan.last(&[row(0, 3, 0)]).unwrap(), vec![0]);
    let (g0, g1) = run_pair(&mut e_nan, None, req(&[3], 2), req(&[9], 2), Some(2));
    assert_eq!((g0, g1), (vec![0, 0], vec![0, 0]));
}

const HOLD_CFGS: [&[&str]; 2] = [
    &["batch:prefill_rows=2", "batch:decode_steps=2"],
    &[
        "spec:exact_sampled=1",
        "batch:prefill_rows=2",
        "batch:decode_steps=2",
    ],
];

type OpenFn<'a> = &'a dyn Fn(Steps, &[&str]) -> Engine;

/// Verifies owner parity across plain, guided, and edited forms.
pub fn batch_form_owner_parity(
    open: OpenFn<'_>,
    open_bounded: Option<OpenFn<'_>>,
    require_argmax: bool,
) {
    let ed = vec![Edit {
        id: 8,
        add: -2.505,
        rep: 1.0,
    }];
    for knobs in HOLD_CFGS {
        let mut e = open(Steps::Masked, knobs);
        check_owner_triple(&mut e, knobs, "form_plain", 2, require_argmax, || {
            req(&[3], 5)
        });
        let mk_few = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![3, 8]),
                edits: Vec::new(),
            })),
            ..req(&[3], 5)
        };
        check_owner_triple(&mut e, knobs, "form_few", 2, require_argmax, mk_few);
        let mk_ed = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![5, 8]),
                edits: ed.clone(),
            })),
            ..req(&[3], 5)
        };
        check_owner_triple(&mut e, knobs, "form_edit", 2, require_argmax, mk_ed);
        if let Some(open_b) = open_bounded {
            let mut eb = open_b(Steps::Masked, knobs);
            check_owner_triple(&mut eb, knobs, "form_bounded", 2, require_argmax, mk_few);
        }
    }
}

/// Verifies FP8 masked logits skip saturated banned entries.
pub fn batch_fp8_nan_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let boost = vec![Edit {
        id: 2,
        add: 100.0,
        rep: 1.0,
    }];
    for knobs in HOLD_CFGS {
        let mut e = open(Steps::Masked, knobs);
        let mk_bits = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Bits(vec![256]),
                edits: Vec::new(),
            })),
            ..req(&[3], 5)
        };
        let got_b = check_owner_triple(&mut e, knobs, "fp8_bits", 2, false, mk_bits);
        assert_eq!(got_b[0], 3, "fp8_bits expected fallback 3 ({knobs:?})");
        let mk_ed = || Request {
            guide: Some(Box::new(MaskGuide {
                allowed: Allowed::Few(vec![8]),
                edits: boost.clone(),
            })),
            ..req(&[3], 5)
        };
        let got_e = check_owner_triple(&mut e, knobs, "fp8_edit", 2, false, mk_ed);
        assert_eq!(got_e[0], 2, "fp8_edit expected boost 2 ({knobs:?})");
    }
}
