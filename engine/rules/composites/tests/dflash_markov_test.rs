//! Backend-agnostic graph matcher and guard tests for `dflash_markov`.

use tessera_composites::dflash_markov::{Matched, is_markov_root, match_markov};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Pins, T, Tree, kept::Dense};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

fn de(d: &[u64]) -> Vec<DimExpr> {
    d.iter().map(|&x| x.into()).collect()
}

fn port(d: &[u64], dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(de(d), dt),
    }
}

fn weight(m: &Model, k: &str, d: &[u64]) -> Tensor {
    m.weight(
        &[PathSeg::Field(k.into())],
        TensorType::new(de(d), DType::F32),
    )
}

fn join1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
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
        let m = Model::new(vec![]);
        let [ids] = m.entry(ef, [port(&[2, 4], u)]);
        let g = weight(&m, "w1", &[32, 16])
            .gather(&ids)
            .reshape(de(&[2, 4, 16]));
        m.finish([(Role::Taps, &g.slice(1, 0u64, 1u64).reshape(de(&[2, 16])))])
    };
    assert!(matches!(
        find_matches(&anch_r, Compute::Bf16, 16).as_slice(),
        [Matched::Anchor(a)] if (a.picks, a.block, a.rank) == (2, 4, 16)
    ));

    // Broadcast bias rejects fused step-add while argmax still matches.
    let bcast = {
        let m = Model::new(vec![]);
        let [e, b] = m.entry(ef, [port(&[2, 16], f), port(&[513], f)]);
        let w = Linear::of(weight(&m, "w2", &[513, 16]));
        m.finish([(
            Role::Tokens,
            &e.matmul(&w).add_vector(&Vector::of(b)).top_k(1u64),
        )])
    };
    assert!(
        find_matches(&bcast, Compute::Bf16, 16)
            .iter()
            .all(|m| !matches!(m, Matched::Argmax(a) if a.step_add.is_some()))
    );

    // Step-add matches in Bf16, rejects Exact and extra output.
    let step_graph = |extra_out: bool| {
        let m = Model::new(vec![Dim::fixed(Vocab, 512)]);
        let [emb, b3] = m.entry(ef, [port(&[2, 16], f), port(&[2, 3, 512], f)]);
        let w2 = Linear::of(weight(&m, "w2", &[512, 16]));
        let cur = b3
            .slice(1, 1u64, 1u64)
            .reshape(de(&[2, 512]))
            .add(&emb.scale(1.0).matmul(&w2));
        let li = cur.top_k(1u64);
        let lif = li.cast(f);
        let pad = lif.shift(-511.0).max(0.0).min(1.0).scale(-1e30).scale(1e10);
        let lv = cur.take(&li).add(&pad);
        let pair = lv
            .reshape(de(&[2, 1, 1]))
            .concat(&lif.reshape(de(&[2, 1, 1])));
        if extra_out {
            m.finish([(Role::Tokens, &pair.cast(u)), (Role::Logits, &cur)])
        } else {
            m.finish([(Role::Tokens, &pair.cast(u))])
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
        let m = Model::new(vec![Dim::fixed(Hidden, 32)]);
        let [dr] = m.entry(ef, [port(&[6, 32], f)]);
        let pr = Linear::of(weight(&m, "pr", &[1, 32]));
        let bi = Vector::of(weight(&m, "bi", &[1]));
        m.finish([(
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
        let m = Model::new(vec![]);
        let [gv, gi] = m.entry(ef, [port(&[2, 1, 4], f), port(&[2, 1, 4], u)]);
        let g = join1(&gv, &gi.cast(f));
        let av = g.slice(1, 0u64, 1u64).reshape(de(&[2, 4]));
        let ai = g.slice(1, 1u64, 1u64).reshape(de(&[2, 4]));
        let p = ai.slice(1, 0u64, 1u64).scale(sc).shift(129_536.0);
        let y = ai.concat(&p).take(&av.top_k(1u64)).cast(u);
        let gr = if extra {
            m.finish([(Role::Tokens, &y), (Role::Logits, &ai)])
        } else {
            m.finish([(Role::Tokens, &y)])
        };
        assert!(
            !find_matches(&gr, Compute::Bf16, 16)
                .iter()
                .any(|m| matches!(m, Matched::Winner(_)))
        );
    }

    // Pack respects the caller-provided `max_steps` limit.
    let pack = {
        let m = Model::new(vec![]);
        let [t0, t1, t2] = m.entry(ef, [(); 3].map(|_| port(&[2, 1], u)));
        let c = t0.cast(f).concat(&t1.cast(f)).concat(&t2.cast(f));
        m.finish([(Role::Tokens, &c.reshape(de(&[6])).cast(u))])
    };
    assert!(matches!(
        find_matches(&pack, Compute::Bf16, 3).as_slice(),
        [Matched::Pack(p)] if (p.picks, p.steps) == (2, 3)
    ));
    assert!(find_matches(&pack, Compute::Bf16, 2).is_empty());
}
