//! Backend-agnostic graph matcher and guard tests for `dflash_markov`.

use tessera_composites::dflash_markov::{
    MatchOpts, Matched, is_markov_root, match_markov, match_markov_with,
};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Pins, T, Tree, kept::Dense};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

struct GuardBuilder {
    model: Model,
}

impl GuardBuilder {
    fn new(dims: Vec<Dim>) -> Self {
        Self {
            model: Model::new(dims),
        }
    }

    fn tensor_ty(shape: &[u64], dt: DType) -> TensorType {
        TensorType::new(
            shape.iter().copied().map(DimExpr::from).collect::<Vec<_>>(),
            dt,
        )
    }

    fn input(shape: &[u64], dt: DType) -> Port {
        Port {
            role: Role::Tokens,
            ty: Self::tensor_ty(shape, dt),
        }
    }

    fn param(&self, field: &str, shape: &[u64]) -> Tensor {
        self.model.weight(
            &[PathSeg::Field(field.into())],
            Self::tensor_ty(shape, DType::F32),
        )
    }

    fn reshape(t: &Tensor, shape: &[u64]) -> Tensor {
        t.reshape(shape.iter().copied().map(DimExpr::from).collect::<Vec<_>>())
    }
}

fn find_matches(g: &Graph, compute: Compute, max_steps: usize) -> Vec<Matched> {
    let pins = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    let mut tree = Tree::new(g, 0, &[], &pins, &Dense).unwrap();
    tree.compute = compute;
    let mut out = Vec::new();
    for i in 0..tree.len() {
        let at = T(i as u32);
        if is_markov_root(&tree, at)
            && let Some(m) = match_markov(&tree, at, max_steps)
        {
            out.push(m);
        }
    }
    out
}

#[test]
fn markov_matcher_guards() {
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    // Reshaped anchor output matches via `root_reshape`.
    let anch_r = {
        let b = GuardBuilder::new(vec![]);
        let [ids] = b.model.entry(ef, [GuardBuilder::input(&[2, 4], u)]);
        let g = GuardBuilder::reshape(&b.param("w1", &[32, 16]).gather(&ids), &[2, 4, 16]);
        b.model.finish([(
            Role::Taps,
            &GuardBuilder::reshape(&g.slice(1, 0u64, 1u64), &[2, 16]),
        )])
    };
    assert!(matches!(
        find_matches(&anch_r, Compute::Bf16, 16).as_slice(),
        [Matched::Anchor(a)] if (a.picks, a.block, a.rank) == (2, 4, 16)
    ));

    // Broadcast bias rejects fused step-add while argmax still matches.
    let bcast = {
        let b = GuardBuilder::new(vec![]);
        let [e, bias] = b.model.entry(
            ef,
            [
                GuardBuilder::input(&[2, 16], f),
                GuardBuilder::input(&[513], f),
            ],
        );
        let w = Linear::of(b.param("w2", &[513, 16]));
        b.model.finish([(
            Role::Tokens,
            &e.matmul(&w).add_vector(&Vector::of(bias)).top_k(1u64),
        )])
    };
    assert!(
        find_matches(&bcast, Compute::Bf16, 16)
            .iter()
            .all(|m| !matches!(m, Matched::Argmax(a) if a.step_add.is_some()))
    );

    // Step-add matches in Bf16, rejects Exact and extra output.
    let step_graph = |extra_out: bool| {
        let b = GuardBuilder::new(vec![Dim::fixed(Vocab, 512)]);
        let [emb, b3] = b.model.entry(
            ef,
            [
                GuardBuilder::input(&[2, 16], f),
                GuardBuilder::input(&[2, 3, 512], f),
            ],
        );
        let w2 = Linear::of(b.param("w2", &[512, 16]));
        let cur = GuardBuilder::reshape(&b3.slice(1, 1u64, 1u64), &[2, 512])
            .add(&emb.scale(1.0).matmul(&w2));
        let li = cur.top_k(1u64);
        let lif = li.cast(f);
        let pad = lif.shift(-511.0).max(0.0).min(1.0).scale(-1e30).scale(1e10);
        let lv = cur.take(&li).add(&pad);
        let pair =
            GuardBuilder::reshape(&lv, &[2, 1, 1]).concat(&GuardBuilder::reshape(&lif, &[2, 1, 1]));
        if extra_out {
            b.model
                .finish([(Role::Tokens, &pair.cast(u)), (Role::Logits, &cur)])
        } else {
            b.model.finish([(Role::Tokens, &pair.cast(u))])
        }
    };
    assert!(matches!(
        find_matches(&step_graph(false), Compute::Bf16, 16).as_slice(),
        [Matched::Argmax(a)] if a.pair && a.step_add.is_some()
    ));
    assert!(matches!(
        find_matches(&step_graph(false), Compute::Exact, 16).as_slice(),
        [Matched::Argmax(a)] if a.pair && a.step_add.is_none()
    ));
    assert!(matches!(
        find_matches(&step_graph(true), Compute::Bf16, 16).as_slice(),
        [Matched::Argmax(a)] if a.pair && !a.x_sole && a.step_add.is_none()
    ));

    // Confidence head rejects Exact compute.
    let conf = {
        let b = GuardBuilder::new(vec![Dim::fixed(Hidden, 32)]);
        let [dr] = b.model.entry(ef, [GuardBuilder::input(&[6, 32], f)]);
        let pr = Linear::of(b.param("pr", &[1, 32]));
        let bi = Vector::of(b.param("bi", &[1]));
        b.model.finish([(
            Role::Logits,
            &dr.scale(1.0).matmul(&pr).add_vector(&bi).act(Act::Sigmoid),
        )])
    };
    assert!(matches!(
        find_matches(&conf, Compute::Bf16, 16).as_slice(),
        [Matched::Conf(_)]
    ));
    assert!(find_matches(&conf, Compute::Exact, 16).is_empty());

    // Winner pad guard rejects non-zero scale or extra reader.
    for (sc, extra) in [(1.0f32, false), (0.0, true)] {
        let b = GuardBuilder::new(vec![]);
        let [gv, gi] = b.model.entry(
            ef,
            [
                GuardBuilder::input(&[2, 1, 4], f),
                GuardBuilder::input(&[2, 1, 4], u),
            ],
        );
        let g = gv
            .permute(&[0, 2, 1])
            .concat(&gi.cast(f).permute(&[0, 2, 1]))
            .permute(&[0, 2, 1]);
        let av = GuardBuilder::reshape(&g.slice(1, 0u64, 1u64), &[2, 4]);
        let ai = GuardBuilder::reshape(&g.slice(1, 1u64, 1u64), &[2, 4]);
        let p = ai.slice(1, 0u64, 1u64).scale(sc).shift(129_536.0);
        let y = ai.concat(&p).take(&av.top_k(1u64)).cast(u);
        let gr = if extra {
            b.model.finish([(Role::Tokens, &y), (Role::Logits, &ai)])
        } else {
            b.model.finish([(Role::Tokens, &y)])
        };
        assert!(
            !find_matches(&gr, Compute::Bf16, 16)
                .iter()
                .any(|m| matches!(m, Matched::Winner(_)))
        );
    }

    // Pack respects the caller-provided `max_steps` limit.
    let pack = {
        let b = GuardBuilder::new(vec![]);
        let [t0, t1, t2] = b
            .model
            .entry(ef, [(); 3].map(|_| GuardBuilder::input(&[2, 1], u)));
        let c = t0.cast(f).concat(&t1.cast(f)).concat(&t2.cast(f));
        b.model
            .finish([(Role::Tokens, &GuardBuilder::reshape(&c, &[6]).cast(u))])
    };
    assert!(matches!(
        find_matches(&pack, Compute::Bf16, 3).as_slice(),
        [Matched::Pack(p)] if (p.picks, p.steps) == (2, 3)
    ));
    assert!(find_matches(&pack, Compute::Bf16, 2).is_empty());

    // Opt-in options allow mixed F32 activations and sliced `w2`.
    let mixed_pins = Pins::all(BF16_FORM).activations(F32_FORM).outputs(F32_FORM);
    let scan = |g: &Graph, opts: MatchOpts| {
        let mut tree = Tree::new(g, 0, &[], &mixed_pins, &Dense).unwrap();
        tree.compute = Compute::Bf16;
        (0..tree.len())
            .filter_map(|i| {
                let at = T(i as u32);
                is_markov_root(&tree, at)
                    .then(|| match_markov_with(&tree, at, 16, opts))
                    .flatten()
            })
            .collect::<Vec<_>>()
    };
    assert!(scan(&conf, MatchOpts::default()).is_empty());
    let mixed = MatchOpts {
        allow_mixed_f32: true,
        peel_w2_slice0: false,
    };
    assert!(matches!(scan(&conf, mixed).as_slice(), [Matched::Conf(_)]));

    let sliced_step = {
        let b = GuardBuilder::new(vec![]);
        let [emb, base] = b.model.entry(
            ef,
            [
                GuardBuilder::input(&[2, 16], f),
                GuardBuilder::input(&[2, 513], f),
            ],
        );
        let w2 = Linear::of(b.param("w2", &[640, 16]).slice(0, 0u64, 513u64));
        b.model
            .finish([(Role::Tokens, &base.add(&emb.matmul(&w2)).top_k(1u64))])
    };
    assert!(scan(&sliced_step, MatchOpts::default()).is_empty());
    assert!(scan(&sliced_step, mixed).is_empty());
    let metal_opts = MatchOpts {
        allow_mixed_f32: true,
        peel_w2_slice0: true,
    };
    assert!(matches!(
        scan(&sliced_step, metal_opts).as_slice(),
        [Matched::Argmax(a)] if a.step_add.is_some()
    ));
}
