//! Backend-agnostic graph matcher and guard tests for `dflash_shortlist`.

use tessera_composites::dflash_shortlist::{
    Kind, Matched, flag_u16, is_shortlist_root, match_shortlist,
};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_lower::form::BF16_FORM;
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

fn find_matches(g: &Graph, compute: Compute, max_steps: usize) -> Vec<Matched> {
    let pins = Pins::default().activations(BF16_FORM);
    let mut tree = Tree::new(g, 0, &[], &pins, &Dense).unwrap();
    tree.compute = compute;
    let mut out = Vec::new();
    for i in 0..tree.len() {
        let at = T(i as u32);
        if is_shortlist_root(&tree, at)
            && let Some(m) = match_shortlist(&tree, at, max_steps)
        {
            out.push(m);
        }
    }
    out
}

#[test]
fn shortlist_matcher_guards() {
    let (ef, f, u) = (EntryKind::Forward, DType::F32, DType::U32);
    // Walk with fused w2 gather and optional Gumbel-Max input.
    let walk = {
        let (p, b, st, k, r, v) = (2u64, 4u64, 4u64, 32u64, 16u64, 128u64);
        let m = Model::new(vec![Dim::fixed(Vocab, v)]);
        let w1 = weight(&m, "w1", &[v, r]);
        let [bt, bi, cs, g] = m.entry(
            ef,
            [
                port(&[p * b], u),
                port(&[p * st, k], f),
                port(&[p * st, k], u),
                port(&[p, 8], u),
            ],
        );
        let w2s = weight(&m, "w2", &[v, r])
            .gather(&cs.reshape(de(&[p * st * k])))
            .reshape(de(&[p, st, k, r]));
        let (b3, cf3) = (
            bi.reshape(de(&[p, st, k])),
            cs.cast(f).reshape(de(&[p, st, k])),
        );
        let anc = w1
            .gather(&bt)
            .reshape(de(&[p, b, r]))
            .slice(1, 0u64, 1u64)
            .reshape(de(&[p, r]));
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let bs = b3.slice(1, s, 1u64).reshape(de(&[p, k]));
            let cs_s = cf3.slice(1, s, 1u64).reshape(de(&[p, k]));
            let ws = w2s.slice(1, s, 1u64).reshape(de(&[p, k, r]));
            let emb = prev
                .as_ref()
                .map_or_else(|| anc.clone(), |t| w1.gather(t).reshape(de(&[p, r])));
            let cur = bs.add(
                &emb.reshape(de(&[p, 1, r]))
                    .matmul_rows(&ws)
                    .reshape(de(&[p, k])),
            );
            let tf = cs_s.take(&cur.top_k(1u64));
            (prev, _) = (Some(tf.cast(u)), toks.push(tf));
        }
        let ids_f = toks
            .into_iter()
            .reduce(|a, b| a.concat(&b))
            .unwrap()
            .reshape(de(&[p * st]));
        let z0 = g
            .cast(f)
            .slice(1, 0u64, 1u64)
            .scale(0.0)
            .expand(1, st)
            .reshape(de(&[p * st]));
        m.finish([(Role::Tokens, &ids_f.add(&z0).cast(u))])
    };
    let wm: Vec<_> = find_matches(&walk, Compute::Bf16, 16)
        .into_iter()
        .filter(|m| m.kind == Kind::Walk)
        .collect();
    assert_eq!(wm.len(), 1);
    assert_eq!(wm[0].dims, [2, 4, 4, 32, 16, 128]);
    assert!(flag_u16(wm[0].flags, 9) && flag_u16(wm[0].flags, 10));
    assert!(
        find_matches(&walk, Compute::Bf16, 3)
            .iter()
            .all(|m| m.kind != Kind::Walk)
    );
    assert!(find_matches(&walk, Compute::Exact, 16).is_empty());

    // Confidence head matches single-step anchor form and rejects Exact.
    let conf = {
        let m = Model::new(vec![Dim::fixed(Vocab, 64), Dim::fixed(Hidden, 32)]);
        let [dr, bt] = m.entry(ef, [port(&[2, 32], f), port(&[8], u)]);
        let w1 = weight(&m, "w1", &[64, 16]);
        let proj = Linear::of(weight(&m, "proj", &[1, 48]));
        let bias = Vector::of(weight(&m, "bias", &[1]));
        let anc = bt
            .cast(f)
            .reshape(de(&[2, 4]))
            .slice(1, 0u64, 1u64)
            .reshape(de(&[2]))
            .cast(u);
        let y = dr.concat(&w1.gather(&anc)).matmul(&proj).add_vector(&bias);
        m.finish([(Role::Taps, &y.act(Act::Sigmoid).reshape(de(&[2])))])
    };
    let cm = find_matches(&conf, Compute::Bf16, 16);
    assert_eq!(cm.len(), 1);
    assert_eq!(
        (cm[0].kind, cm[0].dims),
        (Kind::Conf, [2, 4, 1, 32, 16, 64])
    );
    assert!(find_matches(&conf, Compute::Exact, 16).is_empty());

    // Branch scorer detects shared expanded stride=0 and rejects Exact.
    let branch = {
        let m = Model::new(vec![Dim::fixed(Vocab, 128)]);
        let [par, bi, w2i] = m.entry(
            ef,
            [port(&[4], u), port(&[1, 32], f), port(&[1, 32, 16], f)],
        );
        let w1 = weight(&m, "w1", &[128, 16]);
        let dot = w1
            .gather(&par)
            .reshape(de(&[4, 1, 16]))
            .matmul_rows(&w2i.expand(0, 4));
        m.finish([(
            Role::Logits,
            &bi.expand(0, 4).add(&dot.reshape(de(&[4, 32]))),
        )])
    };
    let bm = find_matches(&branch, Compute::Bf16, 16);
    assert_eq!(bm.len(), 1);
    assert_eq!((bm[0].kind, bm[0].strides), (Kind::Branch, [0, 0]));
    assert!(find_matches(&branch, Compute::Exact, 16).is_empty());
}
