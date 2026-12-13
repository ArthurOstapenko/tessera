//! Unit, property, and 100k-draw parity tests for SpecTree.

use tessera_engine_hooks::gumbel::{GumbelKey, decode_lattice};
use tessera_engine_hooks::sample::{Sampler, Sampling, ThinkLimit, Weights};
use tessera_engine_hooks::{Allowed, Edit, Request};
use tessera_speculate_tree::eval::{direct_chi2, eval_gain, gumbel_chi2, residual_chi2};
use tessera_speculate_tree::{
    DEFAULT_BUDGET, DEFAULT_DEPTH, DEFAULT_GUMBEL_TAU, DEFAULT_WIDTH, MAX_TREE_NODES, MarkovStep,
    ROOT_PARENT, ResidualTree, SampledVerify, SpecTree, TreeConfig, TreeError, TreeVerify,
    build_gumbel, build_logits, build_markov, build_markov_gumbel, verify_direct, verify_greedy,
    verify_gumbel, verify_residual, verify_sampled,
};

fn step(candidates: Vec<(u32, f32)>) -> MarkovStep {
    MarkovStep {
        candidates,
        is_logits: false,
        conf: None,
        transitions: None,
        backbone: None,
    }
}

fn samp(t: f32, p: f32, k: usize, m: f32, seed: u64) -> Sampling {
    Sampling {
        temperature: t,
        think_temperature: None,
        top_p: p,
        top_k: k,
        min_p: m,
        seed: Some(seed),
    }
}

#[test]
fn topology_cow_bound() {
    let probs = [0.45, 0.35, 0.12, 0.08];
    let steps: Vec<MarkovStep> = (0..DEFAULT_DEPTH)
        .map(|d| {
            step(
                (0..DEFAULT_WIDTH)
                    .map(|c| ((d * 8 + c + 1) as u32, probs[c]))
                    .collect(),
            )
        })
        .collect();
    for b in [4usize, 8, 12, DEFAULT_BUDGET, 32] {
        let tr = build_markov(0, &steps, &TreeConfig::budgeted(b, DEFAULT_WIDTH));
        tr.validate().unwrap();
        let bound = (usize::BITS - b.leading_zeros() - 1) as usize;
        assert!(tr.len() == b && tr.cow_slots() <= bound && tr.parent_u32()[0] == ROOT_PARENT);
        assert!(tr.edge_prob()[0] == 1.0 && tr.path_prob()[0] == 1.0 && tr.expected_acc() > 0.0);
    }
    let kcfg = TreeConfig::from_knobs(|k, n| match (k, n) {
        ("spec", "tree_budget") => Some(DEFAULT_BUDGET),
        ("spec", "tree_width") => Some(DEFAULT_WIDTH),
        _ => None,
    })
    .unwrap();
    assert_eq!(kcfg.gumbel_tau, DEFAULT_GUMBEL_TAU);
    assert!(matches!(
        SpecTree::linear(0, &[1; MAX_TREE_NODES]),
        Err(TreeError::TooLarge { .. })
    ));
    let root0 = SpecTree::root_only(0);
    assert_eq!(
        root0.mask_rows(isize::MAX as usize),
        Err(TreeError::Geometry)
    );
    assert_eq!(root0.dsa_keys(0, &[], usize::MAX), Err(TreeError::Geometry));
}

#[test]
fn mla_mask_compact() {
    let steps = [
        step(vec![(10, 0.5), (11, 0.4), (12, 0.1)]),
        step(vec![(20, 0.6), (21, 0.4)]),
    ];
    let tr = build_markov(1, &steps, &TreeConfig::budgeted(8, 3));
    let px = 5;
    for (i, row) in tr.mask_rows(px).unwrap().iter().enumerate() {
        assert!(row[..px].iter().all(|&b| b));
        assert!((0..tr.len()).all(|j| row[px + j] == (((tr.ancestor_mask()[i] >> j) & 1) != 0)));
    }
    for (i, row) in tr
        .dsa_keys(px, &[0, 0, 2, 4, 99], 8)
        .unwrap()
        .iter()
        .enumerate()
    {
        assert!(row.len() == 8 && row[0] == (px + i) as u32 && !row.contains(&99));
    }
    let leaf = (0..tr.len()).max_by_key(|&i| tr.depths()[i]).unwrap();
    let mut path = vec![leaf];
    while tr.parents()[*path.last().unwrap()] >= 0 {
        path.push(tr.parents()[*path.last().unwrap()] as usize);
    }
    path.reverse();
    let mut kv: Vec<u32> = (0..(px + tr.len()) as u32).collect();
    let want: Vec<u32> = path.iter().map(|&n| kv[px + n]).collect();
    for (src, dst) in tr.compact_moves(&path, px).unwrap() {
        kv[dst] = kv[src];
    }
    assert_eq!(&kv[px..px + path.len()], &want[..]);
    let deep = SpecTree::linear(0, &(1..35u32).collect::<Vec<_>>()).unwrap();
    let meta = deep.meta_u32(7);
    assert!(meta.len() == deep.len() * 3 && meta[34 * 3..35 * 3] == [7, u32::MAX, 0b111]);
}

#[test]
fn markov_conf_comb() {
    let logits = [
        2.0f32, 1.9, 1.0, 0.1, -1.0, -2.0, 2.5, 1.8, 0.5, 0.0, -1.0, -2.0, 2.4, 1.7, 0.4, 0.0,
        -1.0, -2.0,
    ];
    let cfg = TreeConfig::budgeted(8, 3);
    let hi = build_logits(0, &logits, 6, Some(&[0.95; 3]), false, &cfg);
    let lo = build_logits(0, &logits, 6, Some(&[0.35; 3]), false, &cfg);
    assert!(lo.children()[0].len() >= hi.children()[0].len() && hi.max_depth() >= lo.max_depth());
    let comb = build_logits(0, &logits, 6, Some(&[0.45, 0.5, 0.5]), true, &cfg);
    comb.validate().unwrap();
    for &c in &comb.children()[0] {
        if comb.tokens()[c] != 0 {
            assert!(comb.children()[c].is_empty());
        }
    }
    let ext_cfg = TreeConfig {
        temp: f32::MAX,
        ..TreeConfig::budgeted(3, 2)
    };
    assert_eq!(
        build_logits(0, &[f32::MAX, -f32::MAX], 2, None, false, &ext_cfg).len(),
        3
    );
}

#[test]
fn gumbel_exact_parity() {
    let vocab = 8;
    let draft = [
        2.2f32, 2.0, 1.2, 0.4, -0.2, -0.8, -1.2, -1.8, 1.8, 2.1, 1.4, 0.3, -0.4, -0.9, -1.3, -1.9,
        1.5, 1.9, 2.0, 0.5, -0.3, -0.7, -1.1, -1.7,
    ];
    let cfg = TreeConfig::budgeted(12, 3);
    let tr = build_logits(0, &draft, vocab, None, false, &cfg);
    let mut ids = vec![7u32; tr.len()];
    let c1 = tr.children()[0][0];
    (ids[0], ids[c1]) = (tr.tokens()[c1], 5);
    let g: TreeVerify = verify_greedy(&tr, &ids, 0).unwrap();
    assert_eq!((g.accepted_tokens, g.bonus), (vec![tr.tokens()[c1]], 5));
    let lin = SpecTree::linear(0, &[tr.tokens()[c1]]).unwrap();
    let w = vec![Weights::one(tr.tokens()[c1]), Weights::one(5)];
    assert_eq!(verify_direct(&lin, &w, &[0.1, 0.2]).unwrap().bonus, 5);
    assert_eq!(
        ResidualTree::single(0, 1, vec![0.2, 0.8])
            .unwrap()
            .tree()
            .len(),
        2
    );
    let (sub_q, sub_t) = (vec![1.0, 1.0, f64::from_bits(1)], vec![0.0, 0.0, 1.0]);
    let prop = ResidualTree::sample_wor(0, &sub_q, 3, &[0.1, 0.5, 0.0]).unwrap();
    let sub_r = verify_residual(&prop, &vec![sub_t; 4], &[0.5; 4]).unwrap();
    assert_eq!(sub_r.accepted_tokens, vec![2]);
    let gk = |sampling, seed, draft_temp_cap| GumbelKey {
        sampling,
        think_phase: None,
        seed,
        pos: 0,
        draft_temp_cap,
    };
    let k1 = gk(samp(1.0, 1.0, 1, 0.0, 0), 0, None);
    let c1 = TreeConfig::budgeted(2, 1);
    assert_eq!(
        build_gumbel(9, &[1.0, 0.99], 2, k1, Some(&[1]), &c1).tokens()[1],
        0
    );
    let s2 = samp(1.0, 1.0, 0, 0.0, 0);
    let (mut row2, cfg2) = ([0.0f32, -3.485_339], TreeConfig::budgeted(2, 2));
    let t2 = build_gumbel(9, &row2, 2, gk(s2, 0, None), None, &cfg2);
    let draw2 = Sampler::new(s2)
        .with_gumbel(true)
        .draw_row(&mut row2, None, &[]);
    assert_eq!(t2.tokens()[1], draw2);
    let sampling = samp(0.8, 0.95, 6, 0.02, 42);
    let trows = [
        [2.0f32, 2.1, 1.3, 0.5, -0.1, -0.6, -1.0, -1.5],
        [1.9, 2.0, 1.5, 0.2, -0.3, -0.8, -1.2, -1.6],
        [1.6, 1.8, 2.1, 0.4, -0.2, -0.7, -1.0, -1.4],
        [1.0, 1.1, 1.2, 1.3, 0.0, -0.5, -0.9, -1.3],
    ];
    for cap in [None, Some(0.5)] {
        let gtree = build_gumbel(0, &draft, vocab, gk(sampling, 42, cap), None, &cfg);
        let mut tlog: Vec<f32> = gtree
            .depths()
            .iter()
            .flat_map(|&d| trows[usize::from(d).min(3)])
            .collect();
        let (mut st, mut sa) = (
            Sampler::new(sampling)
                .with_gumbel(true)
                .with_draft_temp_cap(cap),
            Sampler::new(sampling).with_gumbel(true),
        );
        let res: SampledVerify =
            verify_gumbel(&gtree, &mut tlog, vocab, &mut st, &[], 0, Some(2)).unwrap();
        let mut emitted = res.verify.accepted_tokens;
        emitted.push(res.verify.bonus);
        assert_eq!(res.logprobs.len(), emitted.len());
        for (d, &tok) in emitted.iter().enumerate() {
            assert_eq!(tok, sa.draw_row(&mut trows[d.min(3)].clone(), None, &[]));
        }
        assert_eq!(
            st.gumbel_key(0).map(|k| k.pos),
            sa.gumbel_key(0).map(|k| k.pos)
        );
    }
    // Verify build_markov_gumbel matches decode_lattice and greedy fallback.
    let cands = [1u32, 2, 3, 4, 5, 6, 2, 3, 4];
    let sc = [
        1.2f32, 1.5, 0.4, 0.2, 0.9, 1.1, 0.8, 0.3, 1.0, 0.5, 1.4, 0.7, 1.3, 0.6, 0.9, 0.2, 0.4,
        1.6, 0.7, 0.3, 1.2, 1.1, 0.8, 0.5, 0.9, 1.0, 0.4,
    ];
    let ms: Vec<_> = (0..3)
        .map(|d| MarkovStep {
            candidates: cands[d * 3..d * 3 + 3]
                .iter()
                .map(|&id| (id, 0.0))
                .collect(),
            is_logits: true,
            conf: None,
            transitions: Some(
                (0..3)
                    .map(|p| sc[(d * 3 + p) * 3..(d * 3 + p) * 3 + 3].to_vec())
                    .collect(),
            ),
            backbone: None,
        })
        .collect();
    for cap in [None, Some(0.5)] {
        let (k, bc) = (gk(sampling, 99, cap), TreeConfig::budgeted(10, 3));
        let (lin, br) = (
            build_markov_gumbel(0, &ms, k, &TreeConfig::linear(4)),
            build_markov_gumbel(0, &ms, k, &bc),
        );
        let want = decode_lattice(&cands, &sc, 3, 3, &[Some(k)])[0].0.clone();
        assert!(lin.tokens()[1..] == want && br.validate().is_ok() && br.len() == 10);
    }
    let (z, bc) = (
        gk(samp(0.0, 1.0, 0, 0.0, 1), 1, None),
        TreeConfig::budgeted(8, 3),
    );
    assert_eq!(
        build_markov_gumbel(0, &ms, z, &bc),
        build_markov(0, &ms, &bc)
    );
}

#[test]
fn rules_fixed_prefix() {
    let tr = SpecTree::linear(0, &[1, 2]).unwrap();
    let think = Some(ThinkLimit {
        open: tessera_engine_hooks::TokenSeq::one(4),
        close: tessera_engine_hooks::TokenSeq::one(5),
        budget: 2,
        inside: true,
    });
    let req = Request {
        sampling: samp(0.9, 1.0, 0, 0.0, 77),
        think,
        ..Request::default()
    };
    let (mut st, mut sb) = (
        Sampler::of(&req).with_gumbel(true),
        Sampler::of(&req).with_gumbel(true),
    );
    st.saw(&[1]);
    sb.saw(&[1]);
    let base = [0.1f32, 2.0, 1.5, 1.8, 0.2, 0.3];
    let (mut lt, mut lb) = (base.repeat(3), base.repeat(3));
    let ed = vec![Edit {
        id: 2,
        add: 5.0,
        rep: 1.0,
    }];
    let rules = vec![
        (Allowed::Any, vec![]),
        (Allowed::One(2), ed),
        (Allowed::Except(vec![1, 2]), vec![]),
    ];
    let mut out = verify_sampled(&tr, &mut lt, 6, &mut st, &rules, 1, Some(2)).unwrap();
    let (acc, bonus) = sb.verify(&[1, 2], &mut lb, 6, &rules, 1);
    let (al, bl, ll) = (
        out.verify.accepted_tokens.len(),
        out.verify.bonus,
        out.logprobs.len(),
    );
    assert_eq!((al, bl, ll), (acc, bonus, 2));
    let r0 = SpecTree::root_only(0);
    let mut s0 = Sampler::new(req.sampling);
    let bad = [(Allowed::One(99), vec![])];
    assert!(matches!(
        verify_sampled(&r0, &mut [0.0], 1, &mut s0, &bad, 0, None),
        Err(TreeError::Geometry)
    ));
    out.logprobs.clear();
}

#[test]
fn kl_zero_chi2() {
    let logits = [2.1f32, 1.8, 1.2, 0.7, 0.3, -0.1, -0.5, -0.9];
    let adv = [
        step(vec![(7, 0.5), (6, 0.3), (5, 0.2)]),
        step(vec![(4, 0.6), (3, 0.4)]),
    ];
    let tr = build_markov(0, &adv, &TreeConfig::budgeted(10, 3));
    for (t, p, k, m) in [(0.6, 1.0, 0, 0.0), (0.8, 0.95, 6, 0.02), (1.0, 1.0, 0, 0.0)] {
        assert!(gumbel_chi2(100_000, samp(t, p, k, m, 1), &tr, &logits) < 24.32);
    }
    assert!(direct_chi2(100_000, samp(0.9, 1.0, 0, 0.0, 1), &tr, &logits) < 24.32);
    let tgt = [0.32, 0.24, 0.16, 0.11, 0.07, 0.05, 0.03, 0.02];
    let drf = [0.20, 0.30, 0.15, 0.12, 0.09, 0.06, 0.05, 0.03];
    assert!(residual_chi2(100_000, &tgt, &drf, 3) < 24.32);
    assert!(residual_chi2(1, &[1.0 / 64.0; 64], &[1.0; 64], 64).is_infinite());
}

#[test]
fn prose_acc_gain() {
    for temp in [0.0f32, 0.6, 0.8, 1.0] {
        let mut prev = 0.0;
        for b in [8usize, 12, DEFAULT_BUDGET] {
            let rep = eval_gain(1_500, b, temp, 0.55, 0x5EED_0001);
            assert!(rep.budget == b && rep.temp == temp && rep.tree_acc >= rep.linear_acc);
            assert!(rep.tree_acc + 0.05 >= prev);
            prev = rep.tree_acc;
            if b == DEFAULT_BUDGET {
                assert!(rep.rel_gain_pct >= 15.0);
            }
        }
    }
}
