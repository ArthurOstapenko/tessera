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

const PROMPT: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 8];

/// Adds 100 to token 2.
const BOOST: [Edit; 1] = [Edit {
    id: 2,
    add: 100.0,
    rep: 1.0,
}];

const HOLD_CFGS: [&[&str]; 2] = [
    &["batch:prefill_rows=2", "batch:decode_steps=2"],
    &[
        "spec:exact_sampled=1",
        "batch:prefill_rows=2",
        "batch:decode_steps=2",
    ],
];

fn guide(allowed: Allowed, edits: &[Edit]) -> Option<Box<dyn Guide>> {
    let edits = edits.to_vec();
    Some(Box::new(MaskGuide { allowed, edits }))
}

/// A guided greedy request for 5 tokens after `[3]`.
fn masked(allowed: Allowed, edits: &[Edit]) -> Request {
    Request {
        guide: guide(allowed, edits),
        ..req(&[3], 5)
    }
}

/// A seeded sampled request.
fn sampled(seed: u64, tokens: &[u32], max_tokens: usize) -> Request {
    Request {
        sampling: seeded(seed),
        ..req(tokens, max_tokens)
    }
}

/// `request` with host logprobs.
fn with_lp(request: Request) -> Request {
    Request {
        logprobs: Some(0),
        ..request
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
    for &(label, steps, mk_guide) in cases {
        let mut engine = open(steps, knobs);
        let mk_g = || Request {
            guide: mk_guide(),
            ..req(&[3], 5)
        };
        let mk_s = || sampled(seed, PROMPT, 4);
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
            guide(Allowed::Few(vec![0, 1, 2, 3, 4, 5]), &[])
        }),
        ("edited", Steps::Masked, || {
            let edit = Edit {
                id: 0,
                add: -0.5,
                rep: 1.2,
            };
            guide(Allowed::Any, &[edit])
        }),
    ];
    check_cases(open, &[], Some(3), 7, &cases, false);
}

/// Verifies `Hold` decode steps stay on `Role::Tokens`.
pub fn batch_hold_fast(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let cases: [Case; 2] = [
        ("plain", Steps::Plain, || None),
        ("guided", Steps::Masked, || {
            guide(Allowed::Few(vec![0, 1, 2, 3, 4, 5]), &[])
        }),
    ];
    check_cases(open, HOLD_CFGS[0], None, 11, &cases, true);
}

/// Verifies mixed batches match solo under `spec:exact_sampled=1`.
pub fn batch_exact_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    for knobs in [&["spec:exact_sampled=1"][..], HOLD_CFGS[1]] {
        let mut engine = open(Steps::Masked, knobs);
        let budget = (knobs.len() == 1).then_some(3);
        let mk_g = || Request {
            guide: guide(Allowed::Few(vec![0, 1, 2, 3, 4, 5]), &[]),
            ..req(&[3], 6)
        };
        let solo_g = gen_ids(&mut engine, req(&[3], 6));
        let solo_guided = gen_ids(&mut engine, mk_g());
        for seed in 0..6 {
            let mk_s = || sampled(seed, PROMPT, 6);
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
    for knobs in HOLD_CFGS {
        let mut engine = open_tied(Steps::Masked, knobs);
        let few = Allowed::Few(vec![5, 1]);
        let got = check_hold_mask(&mut engine, knobs, "sparse_tie", 32, &few, &[]);
        assert_eq!(got, vec![1, 1, 1, 1], "knobs={knobs:?}");
    }
}

/// Verifies `spec:exact_sampled=0` RNG parity without double draws.
pub fn batch_off_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    let mut engine = open(Steps::Masked, &[]);
    for seed in 0..6 {
        let mk_s = || sampled(seed, PROMPT, 6);
        // Two mixed fast-path steps, then one pure Filled step.
        let (_, fast) = run_pair(&mut engine, Some(3), req(&[3], 2), mk_s(), None);
        // Three mixed host-logit steps, zero Filled steps.
        let host_g = with_lp(req(&[3], 4));
        let (_, with_lp) = run_pair(&mut engine, Some(3), host_g, mk_s(), None);
        let other_s = sampled(99, &[3], 4);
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
    let mk_g = || masked(allowed.clone(), edits);
    let mk_s = || sampled(11, PROMPT, 4);
    let (got_g, got_s) = run_pair(engine, None, mk_g(), mk_s(), Some(4));
    assert!(got_s.is_empty(), "{label}: Hold should delay ({knobs:?})");
    let kernels = engine.kernels();
    assert!(
        kernels.contains_key("argmax"),
        "{label}: fast path left Role::Tokens ({knobs:?}): {kernels:?}"
    );
    let (ref_g, ref_s) = run_pair(engine, None, with_lp(mk_g()), mk_s(), Some(4));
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
    let mut empty_cases: Vec<(&'static str, Allowed)> = vec![
        ("all_oov_few", Allowed::Few(vec![999_999])),
        ("empty_few", Allowed::Few(vec![])),
        ("zero_bits", Allowed::Bits(vec![0])),
        ("except_all", Allowed::Except((0..vocab).collect())),
    ];
    if vocab < 32 {
        empty_cases.push(("pad_bit_few", Allowed::Few(vec![vocab])));
    }
    for knobs in HOLD_CFGS {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed) in &empty_cases {
            check_hold_mask(&mut engine, knobs, label, vocab, allowed, &[]);
            let got = check_hold_mask(&mut engine, knobs, label, vocab, allowed, &BOOST);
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
    let knobs = HOLD_CFGS[0];
    let mut engine = open_no_logits(Steps::Masked, knobs);
    let mut reference = open_ref(Steps::Masked, knobs);
    let mk_g = || masked(Allowed::Few(vec![999_999]), &[]);
    let mk_s = || sampled(11, PROMPT, 4);
    let (got_g, got_s) = run_pair(&mut engine, None, mk_g(), mk_s(), Some(4));
    let (ref_g, ref_s) = run_pair(&mut reference, None, with_lp(mk_g()), mk_s(), Some(4));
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
    for knobs in HOLD_CFGS {
        let mut stripped = open_stripped(Steps::Masked, knobs);
        let mut reference = open_ref(Steps::Masked, knobs);
        for (label, allowed) in masks {
            for edits in [&[][..], &BOOST[..]] {
                let mk_g = || masked(allowed.clone(), edits);
                let mk_s = || sampled(11, PROMPT, 4);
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
                let (ref_lp, ref_lp_s) =
                    run_pair(&mut reference, None, with_lp(mk_g()), mk_s(), Some(4));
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
    let mk_drop = || sampled(11, PROMPT, 4);
    let (drop_g, drop_s) = run_pair(engine, None, mk_g(), mk_drop(), Some(steps));
    assert!(drop_s.is_empty(), "{label}: Hold should drop ({knobs:?})");
    if require_argmax {
        assert!(
            engine.kernels().contains_key("argmax"),
            "{label}: dropped path left argmax ({knobs:?})"
        );
    }
    let kept = sampled(11, &[1], 5);
    let (kept_g, kept_s) = run_pair(engine, None, mk_g(), kept, Some(steps));
    assert_eq!(
        kept_s.len(),
        steps,
        "{label}: sampled partner not kept ({knobs:?})"
    );
    let (lp_g, lp_s) = run_pair(engine, None, with_lp(mk_g()), mk_drop(), Some(steps));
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
    let cases: [(&str, Allowed, [u32; 3]); 3] = [
        ("bits_zero", Allowed::Bits(vec![0]), [32, 32, 34]),
        ("bits_bit5", Allowed::Bits(vec![1 << 5]), [5, 5, 34]),
        ("bits_empty", Allowed::Bits(vec![]), [0, 2, 34]),
    ];
    let ed_tail = [Edit { id: 34, ..BOOST[0] }];
    let edit_sets: [(&str, &[Edit]); 3] = [
        ("none", &[]),
        ("boost_banned", &BOOST),
        ("boost_tail", &ed_tail),
    ];
    for knobs in HOLD_CFGS {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed, tied_want) in &cases {
            let explicit = Allowed::Bits(allowed.bits(2));
            for (ei, (elabel, edits)) in edit_sets.iter().enumerate() {
                let tag = format!("{label}/{elabel}");
                let mk_g = || masked(allowed.clone(), edits);
                let drop_g = check_owner_triple(&mut engine, knobs, &tag, 4, true, mk_g);
                let mk_drop = sampled(11, PROMPT, 4);
                let exp = masked(explicit.clone(), edits);
                let (exp_g, exp_s) = run_pair(&mut engine, None, exp, mk_drop, Some(4));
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

/// A guided request that bans `stop` until 2 tokens.
fn stopping(allowed: Allowed, edits: &[Edit], stop: &[u32]) -> Request {
    Request {
        min_tokens: 2,
        stop: stop.to_vec(),
        ..masked(allowed, edits)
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
    for knobs in HOLD_CFGS {
        let mut engine = open(Steps::Masked, knobs);
        for edits in [&[][..], &BOOST[..]] {
            let mk_g = || stopping(allowed.clone(), edits, stop);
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
    let ed = |id, add, rep| Edit { id, add, rep };
    let few = |id| Allowed::Few(vec![id]);
    let cases: [(&str, Allowed, Vec<Edit>, Option<u32>); 6] = [
        ("rep_overflow", few(18), vec![ed(18, 0.0, 2e38)], None),
        (
            "add_neg_inf",
            few(18),
            vec![ed(18, f32::NEG_INFINITY, 1.0)],
            None,
        ),
        (
            "merged_add_overflow",
            few(18),
            vec![ed(18, -2e38, 1.0), ed(18, -2e38, 1.0)],
            None,
        ),
        (
            "neg_rep_no_unmask",
            few(5),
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
    for knobs in HOLD_CFGS {
        let mut engine = open(Steps::Masked, knobs);
        for (label, allowed, edits, want_const) in &cases {
            let mk_g = || masked(allowed.clone(), edits);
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
        let mk_one = || stopping(Allowed::Few(vec![5, 18]), &[ed(18, 0.0, 2e38)], &[5]);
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
        assert_eq!(
            e.last_guided(&r0, &[Allowed::Few(vec![5, 8])]).unwrap(),
            vec![5]
        );
        assert_eq!(
            e.last_guided(&r0, &[Allowed::Bits(vec![1 << 8])]).unwrap(),
            vec![0]
        );
        assert_eq!(
            e.last_edited(&r0, &[Allowed::Few(vec![8])], &[&BOOST])
                .unwrap(),
            vec![0]
        );
    }
    // Pure greedy pair with all-NaN weights uses Engine::last sentinel guard.
    let mut e = open_nan(Steps::Plain, &[]);
    let (g0, g1) = run_pair(&mut e, None, req(&[3], 2), req(&[9], 2), Some(2));
    assert_eq!(g0, vec![0, 0]);
    assert_eq!(g1, vec![0, 0]);
}

/// Verifies bounded KV keeps device heads and clamps `NaN` sentinels.
pub fn batch_bounded_heads_parity(
    open_ok: &dyn Fn(Steps, &[&str]) -> Engine,
    open_nan: &dyn Fn(Steps, &[&str]) -> Engine,
    vocab: u32,
) {
    use tessera_engine::testing::row;
    let r0 = [row(0, 3, 0)];
    for knobs in HOLD_CFGS {
        let mut e = open_ok(Steps::Masked, knobs);
        let mk_bits = || masked(Allowed::Bits(vec![(1 << 3) | (1 << 5) | (1 << 8)]), &[]);
        let got_g = check_owner_triple(&mut e, knobs, "bounded_bits", 3, true, mk_bits);
        assert!(got_g.iter().all(|&id| id < vocab));
        let mk_ed = || masked(Allowed::Few(vec![2, 5, 8]), &BOOST);
        let got_e = check_owner_triple(&mut e, knobs, "bounded_edit", 3, true, mk_ed);
        assert_eq!(got_e, vec![2; 3], "bounded_edit lost edit ({knobs:?})");
    }
    let mut e_nan = open_nan(Steps::Masked, &[]);
    assert_eq!(e_nan.last(&r0).unwrap(), vec![0]);
    let (g0, g1) = run_pair(&mut e_nan, None, req(&[3], 2), req(&[9], 2), Some(2));
    assert_eq!((g0, g1), (vec![0, 0], vec![0, 0]));
}

type OpenFn<'a> = &'a dyn Fn(Steps, &[&str]) -> Engine;

/// Verifies owner parity across plain, guided, and edited forms.
pub fn batch_form_owner_parity(
    open: OpenFn<'_>,
    open_bounded: Option<OpenFn<'_>>,
    require_argmax: bool,
) {
    let ed = [Edit {
        id: 8,
        add: -2.505,
        rep: 1.0,
    }];
    for knobs in HOLD_CFGS {
        let mut e = open(Steps::Masked, knobs);
        check_owner_triple(&mut e, knobs, "form_plain", 2, require_argmax, || {
            req(&[3], 5)
        });
        let mk_few = || masked(Allowed::Few(vec![3, 8]), &[]);
        check_owner_triple(&mut e, knobs, "form_few", 2, require_argmax, mk_few);
        let mk_ed = || masked(Allowed::Few(vec![5, 8]), &ed);
        check_owner_triple(&mut e, knobs, "form_edit", 2, require_argmax, mk_ed);
        if let Some(open_b) = open_bounded {
            let mut eb = open_b(Steps::Masked, knobs);
            check_owner_triple(&mut eb, knobs, "form_bounded", 2, require_argmax, mk_few);
        }
    }
}

/// Verifies FP8 masked logits skip saturated banned entries.
pub fn batch_fp8_nan_parity(open: &dyn Fn(Steps, &[&str]) -> Engine) {
    for knobs in HOLD_CFGS {
        let mut e = open(Steps::Masked, knobs);
        let mk_bits = || masked(Allowed::Bits(vec![256]), &[]);
        let got_b = check_owner_triple(&mut e, knobs, "fp8_bits", 2, false, mk_bits);
        assert_eq!(got_b[0], 3, "fp8_bits expected fallback 3 ({knobs:?})");
        let mk_ed = || masked(Allowed::Few(vec![8]), &BOOST);
        let got_e = check_owner_triple(&mut e, knobs, "fp8_edit", 2, false, mk_ed);
        assert_eq!(got_e[0], 2, "fp8_edit expected boost 2 ({knobs:?})");
    }
}

/// Verifies cast-wrapped stripped token outputs return `Error::Mask`.
pub fn batch_cast_mask_err(mut g: tessera_graph::Graph, w: &[tessera_interp::Tensor]) {
    use tessera_engine::testing::{host_settings, open_engine, row};
    use tessera_engine::{Error, Recipe, Role};
    use tessera_graph::{DType, NodeId, Op};
    let at = g.entries[0]
        .outputs
        .iter()
        .position(|o| o.role == Role::Tokens)
        .unwrap();
    let src = g.entries[0].outputs[at].node;
    let mut n = g.node(src).clone();
    (n.op, n.args) = (Op::Cast(DType::U32), vec![src]);
    (g.entries[0].outputs[at].node, _) = (NodeId(g.nodes.len() as u32), g.nodes.push(n));
    for entry in &mut g.entries {
        entry.outputs.retain(|o| o.role != Role::Logits);
    }
    tessera_graph::verify(&g).unwrap();
    let mut e = open_engine(&g, w, 16, &Recipe::default(), &host_settings());
    let rows = [row(0, 3, 0)];
    let bad = |res: Result<Vec<u32>, Error>| matches!(res, Err(Error::Mask));
    assert!(bad(e.last(&rows)));
    assert!(bad(e.last_guided(&rows, &[Allowed::Any])));
    assert!(bad(e.last_edited(&rows, &[Allowed::Any], &[&BOOST])));
}

/// Verifies GPU sparse, masked, and edited heads match host logits.
pub fn batch_gpu_heads(e: &mut Engine, label: &str) {
    let rows = [tessera_engine::testing::row(0, 3, 0)];
    let (logits, vocab) = e.last_logits(&rows).unwrap();
    let count = |e: &Engine, ks: &[&str]| -> usize {
        let m = e.kernels();
        ks.iter().map(|k| m.get(k).copied().unwrap_or(0)).sum()
    };
    let (b_top, b_allow) = (
        count(e, &["argmax", "cuda_topk_small"]),
        count(e, &["allow"]),
    );
    let best_in = |skip: Option<u32>| -> u32 {
        logits
            .iter()
            .enumerate()
            .filter(|&(i, v)| v.is_finite() && skip != Some(i as u32))
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32)
    };
    let top = best_in(None);
    let alt = (0..vocab as u32)
        .find(|&c| c != top && (logits[top as usize] - logits[c as usize]).abs() > 0.05)
        .unwrap_or((top + 1) % (vocab as u32));
    let want_pair = if logits[top as usize] >= logits[alt as usize] {
        top
    } else {
        alt
    };
    let check_sparse = |e: &Engine, tag: &str| {
        assert!(
            count(e, &["argmax", "cuda_topk_small"]) > b_top && count(e, &["allow"]) < b_allow,
            "{label}/{tag} left device sparse head: {:?}",
            e.kernels()
        );
    };
    let check_masked = |e: &Engine, tag: &str| {
        assert!(
            count(e, &["argmax", "cuda_topk_small"]) > b_top,
            "{label}/{tag} left device masked head: {:?}",
            e.kernels()
        );
    };
    assert_eq!(e.last_guided(&rows, &[Allowed::One(alt)]).unwrap(), [alt]);
    check_sparse(e, "sparse_one");
    let few = e
        .last_guided(&rows, &[Allowed::Few(vec![top, alt])])
        .unwrap();
    assert_eq!(few, [want_pair], "{label}: sparse Few mismatch");
    check_sparse(e, "sparse_few");
    let mut bits = vec![0u32; vocab.div_ceil(32)];
    for id in [top, alt] {
        bits[id as usize / 32] |= 1u32 << (id as usize % 32);
    }
    assert_eq!(
        e.last_guided(&rows, &[Allowed::Bits(bits)]).unwrap(),
        [want_pair],
        "{label}: Bits mismatch"
    );
    check_masked(e, "bits");
    assert_eq!(
        e.last_guided(&rows, &[Allowed::Except(vec![top])]).unwrap(),
        [best_in(Some(top))],
        "{label}: Except mismatch"
    );
    check_masked(e, "except");
    let boost = [Edit {
        id: alt,
        add: 100.0,
        rep: 1.0,
    }];
    assert_eq!(
        e.last_edited(&rows, &[Allowed::Few(vec![top, alt])], &[&boost])
            .unwrap(),
        [alt],
        "{label}: Edited mismatch"
    );
    check_masked(e, "edited");
}

/// Verifies mixed batches keep CUDA `dualhead` top-1 and solo parity.
pub fn batch_gpu_dualhead(e: &mut Engine) {
    let solo_g = gen_ids(e, req(&[3], 4));
    let mk_s = || sampled(11, PROMPT, 4);
    let solo_s = gen_ids(e, mk_s());
    let (hold_g, hold_s) = run_pair(e, None, req(&[3], 4), mk_s(), Some(4));
    assert_eq!(hold_g, solo_g, "mixed dualhead greedy diverged from solo");
    assert!(hold_s.is_empty(), "Hold should delay sampled partner");
    assert!(
        e.kernels().contains_key("cuda_dh_screen"),
        "mixed batch lost cuda_dh_screen: {:?}",
        e.kernels()
    );
    let (got_g, got_s) = run_pair(e, None, req(&[3], 4), mk_s(), None);
    assert_eq!(got_g, solo_g, "mixed dualhead greedy full mismatch");
    assert_eq!(got_s, solo_s, "mixed dualhead sampled full mismatch");
}
