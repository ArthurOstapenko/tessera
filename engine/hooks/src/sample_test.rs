use crate::sample::{Sampler, Sampling, Target, Weights, accept};
use crate::{Allowed, Request, ThinkLimit, Thought};
use tessera_engine_comm::{Reader, Writer};

const LIMIT: ThinkLimit = ThinkLimit {
    open: 1,
    close: 2,
    budget: 3,
    inside: false,
};

/// One pick: the row's weights, then one uniform.
fn pick(s: &mut Sampler, logits: &mut [f32], allowed: Option<&Allowed>) -> u32 {
    let rows = [s.weights(logits, allowed, &[])];
    let units = [s.unit()];
    accept(&[], Target::Drawn(&rows, &units)).1
}

#[test]
fn greedy_matches_argmax() {
    let mut logits = [1.0, 3.0, 3.0, 2.0];
    let mut s = Sampler::new(Sampling::default());
    assert_eq!(pick(&mut s, &mut logits, None), 1);
    let few = Allowed::Few(vec![0, 3]);
    assert_eq!(pick(&mut s, &mut logits, Some(&few)), 3);
    assert_eq!(pick(&mut s, &mut logits, Some(&Allowed::One(0))), 0);
}

#[test]
fn seed_reproduces_stream() {
    let mut logits = [1.0, 1.5, 1.4, 0.8, 1.2];
    let cfg = Sampling {
        temperature: 0.8,
        seed: Some(42),
        ..Sampling::default()
    };
    let mut draw = |c| {
        let mut s = Sampler::new(c);
        let one = Allowed::One(0);
        // A forced pick draws too.
        pick(&mut s, &mut logits, Some(&one));
        let picks = (0..16).map(|_| pick(&mut s, &mut logits, None));
        (picks.collect::<Vec<_>>(), s.unit())
    };
    assert_eq!(draw(cfg), draw(cfg));
    let other = Sampling {
        seed: Some(7),
        ..cfg
    };
    assert_ne!(draw(cfg), draw(other));
}

#[test]
fn filters_restrict_support() {
    let mut logits = [10.0, 9.0, 1.0, 0.0];
    let cfg = Sampling {
        temperature: 1.0,
        top_k: 2,
        seed: Some(1),
        ..Sampling::default()
    };
    let mut s = Sampler::new(cfg);
    for _ in 0..64 {
        assert!(pick(&mut s, &mut logits, None) <= 1);
    }
    let min_p_cfg = Sampling {
        temperature: 1.0,
        min_p: 0.5,
        seed: Some(2),
        ..Sampling::default()
    };
    let mut s = Sampler::new(min_p_cfg);
    for _ in 0..64 {
        assert_eq!(pick(&mut s, &mut [10.0, 8.0, 0.0], None), 0);
    }
    let top_p_cfg = Sampling {
        temperature: 1.0,
        top_p: 0.6,
        seed: Some(3),
        ..Sampling::default()
    };
    let mut s = Sampler::new(top_p_cfg);
    for _ in 0..64 {
        assert_eq!(pick(&mut s, &mut [10.0, 8.0, 0.0], None), 0);
    }
}

#[test]
fn accept_rules() {
    let ids = |d: &[u32], t: &[u32]| accept(d, Target::Ids(t));
    assert_eq!(ids(&[1, 2, 3], &[1, 2, 3, 4]), (3, 4));
    assert_eq!(ids(&[1, 2, 3], &[1, 9, 3, 4]), (1, 9));
    assert_eq!(ids(&[], &[8]), (0, 8));
    let rows = [
        Weights::of(vec![(0, 0.5), (1, 0.4), (2, 0.1)]),
        Weights::of(vec![(0, 0.1), (1, 0.2), (2, 0.7)]),
    ];
    let drawn = |units: &[f32]| accept(&[1], Target::Drawn(&rows, units));
    // The draft holds 0.4 of row 0.
    assert_eq!(drawn(&[0.7, 0.9]), (0, 2));
    assert_eq!(drawn(&[0.3, 0.5]), (1, 2));
    assert_eq!(accept(&[], Target::Drawn(&rows[..1], &[0.6])), (0, 1));
}

/// Verify and draws obey the thinking limit.
#[test]
fn think_limit_holds() {
    let think = Some(ThinkLimit { budget: 2, ..LIMIT });
    let greedy = Request {
        think,
        ..Request::default()
    };
    assert!(!greedy.fast_greedy());
    let mut s = Sampler::of(&greedy);
    s.saw(&[1, 0, 3, 2]);
    let opens = [0.0, 5.0, 1.0, 3.0];
    assert_eq!(s.verify(&[1], &mut opens.repeat(2), 4, &[], 0), (0, 3));
    let rows = [0.0, 1.0, 2.0, 5.0].repeat(3);
    let stops = Request {
        think,
        stop: vec![3],
        ..Request::default()
    };
    for (reply, want) in [(&[1, 0, 3, 2][..], (0, 2)), (&[1, 0, 2], (1, 3))] {
        let mut s = Sampler::of(&stops);
        s.saw(reply);
        assert_eq!(s.verify(&[3], &mut rows.clone(), 4, &[], 0), want);
    }
    let sampling = Sampling {
        temperature: 1.0,
        seed: Some(5),
        ..Sampling::default()
    };
    for request in [
        greedy,
        Request {
            sampling,
            think,
            ..Request::default()
        },
    ] {
        let mut s = Sampler::of(&request);
        s.saw(&[1, 0]);
        if request.sampling.greedy() {
            assert_eq!(s.verify(&[3, 3], &mut rows.clone(), 4, &[], 0), (1, 2));
        }
        for _ in 0..32 {
            let (held, next) = s.verify(&[3, 3], &mut rows.clone(), 4, &[], 0);
            assert!(held == 0 || (held, next) == (1, 2), "{held} {next}");
        }
        s.saw(&[3]);
        assert!(s.bound() && s.draw_row(&mut rows.clone()[..4], None, &[]) == 2);
    }
}

#[test]
fn top_logprobs_sorted() {
    let logits = [1.0f32, 3.0, 2.0, f32::NEG_INFINITY];
    let (chosen, top) = crate::sample::top_logprobs(&logits, 2, 3);
    let max = 3.0f64;
    let lse = max + ((1.0 - max).exp() + 1.0 + (2.0 - max).exp()).ln();
    assert!((chosen - (2.0 - lse) as f32).abs() < 1e-5);
    assert_eq!(top.len(), 3);
    assert_eq!(top[0].0, 1);
    assert_eq!(top[1].0, 2);
    assert_eq!(top[2].0, 0);
}

/// Spent counts ids inside blocks, binding at the budget.
#[test]
fn think_limit_bounds() {
    let at = |inside, spent| Thought {
        inside,
        spent,
        cut: false,
    };
    assert_eq!(LIMIT.of(&[0, 2, 1, 0, 2, 0, 1, 1]), at(true, 2));
    let (mut open, mut zero) = (LIMIT, LIMIT);
    (open.inside, zero.budget) = (true, 0);
    assert_eq!(open.of(&[0, 2, 0]), at(false, 1));
    let (close, no_open) = (Some(Allowed::One(2)), Some(Allowed::Except(vec![1])));
    let cut = Some(Allowed::Except(vec![1, 9]));
    let few = Allowed::Few(vec![0, 3]);
    let cases: [(_, &[u32], _, _); 9] = [
        (LIMIT, &[1, 0, 0], None, None),
        (LIMIT, &[1, 0, 0, 0], None, close.clone()),
        (LIMIT, &[1, 0, 2, 0, 1, 0, 0], None, close.clone()),
        (LIMIT, &[1, 0, 0, 0, 2], None, cut.clone()),
        (LIMIT, &[1, 0, 0, 0, 2, 0], None, no_open.clone()),
        (LIMIT, &[1, 0, 2], None, None),
        (zero, &[], None, no_open),
        (zero, &[1, 2], None, cut),
        (LIMIT, &[1, 0, 0, 0], Some(&few), Some(few.clone())),
    ];
    for (limit, reply, allowed, want) in cases {
        assert_eq!(
            limit.narrow(limit.of(reply), allowed, None, &[9]),
            want,
            "{reply:?}"
        );
    }
}

/// Follower ranks decode the thinking limit.
#[test]
fn think_limit_crosses_ranks() {
    for think in [Some(LIMIT), None] {
        let mut w = Writer(Vec::new());
        let request = Request {
            think,
            ..Request::default()
        };
        request.encode(&mut w);
        assert_eq!(Request::decode(&mut Reader(&w.0)).unwrap().think, think);
    }
}
