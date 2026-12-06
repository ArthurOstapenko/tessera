//! Attention graphs for rule cases.

/// Attention over picked key ids: ragged steps or forwards.
mod listed {
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
    use tessera_graph::{DType, Dim, DimName, Graph, Mask, PathSeg, TensorType};
    use tessera_trace::{EntryKind, Model, Port, Role};

    /// Where query rows come from.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Queries {
        /// Ragged step rows, appended to kept keys and values.
        Step(u64),
        /// One query per key in each sequence.
        Whole,
        /// Query rows per sequence, ends aligned with the keys.
        Rows(u64),
    }

    /// One attention graph over picked key ids.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Listed {
        pub queries: Queries,
        pub seqs: u64,
        pub context: u64,
        pub heads: u64,
        pub kv_heads: u64,
        pub head_dim: u64,
        /// Key ids per query row.
        pub picks: u64,
        /// A per-head sink weight. Steps only.
        pub sinks: bool,
        pub scale: f32,
        pub mask: Mask,
    }

    fn port<const N: usize>(role: Role, shape: [DimName; N], dtype: DType) -> Port {
        Port {
            role,
            ty: TensorType::new(shape, dtype),
        }
    }

    /// The graph `spec` names.
    pub fn listed(spec: &Listed) -> Graph {
        let mut dims = vec![
            Dim::fixed(HeadDim, spec.head_dim),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(KvHeads, spec.kv_heads),
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
        ];
        if spec.picks > 0 {
            dims.push(Dim::fixed(Picks, spec.picks));
        }
        if let Queries::Step(rows) | Queries::Rows(rows) = spec.queries {
            dims.push(Dim::bounded(Rows, rows));
        }
        let m = Model::new(dims);
        let out = match spec.queries {
            Queries::Step(_) => step(spec, &m),
            Queries::Whole | Queries::Rows(_) => {
                assert!(!spec.sinks, "sinks need a step");
                assert!(spec.picks > 0, "forward listed needs picks");
                let q_dim = match spec.queries {
                    Queries::Rows(_) => Rows,
                    _ => Context,
                };
                let kv = || port(Role::Tokens, [Seqs, Context, KvHeads, HeadDim], DType::F32);
                let [q, k, v, ids] = m.entry(
                    EntryKind::Forward,
                    [
                        port(Role::Tokens, [Seqs, q_dim, Heads, HeadDim], DType::F32),
                        kv(),
                        kv(),
                        port(Role::Keys, [Seqs, q_dim, Picks], DType::U32),
                    ],
                );
                m.attend(spec.mask, spec.scale, [&q, &k, &v], Some(&ids))
            }
        };
        m.finish([(Role::Tokens, &out)])
    }

    fn step(spec: &Listed, m: &Model) -> tessera_trace::Tensor {
        let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (kk, vk) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
        let kv = || port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32);
        let mut ports = vec![
            port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
            kv(),
            kv(),
        ];
        if spec.picks > 0 {
            ports.push(port(Role::Keys, [Rows, Picks], DType::U32));
        }
        ports.push(port(Role::Slots, [Rows], DType::U32));
        ports.push(port(Role::Positions, [Rows], DType::U32));
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let (q, k, v) = (
            ins.next().expect("q"),
            ins.next().expect("k"),
            ins.next().expect("v"),
        );
        let ids = (spec.picks > 0).then(|| ins.next().expect("ids"));
        let (slots, pos) = (ins.next().expect("slots"), ins.next().expect("positions"));
        let by = [&slots, &pos];
        let qkv = [&q, &k.append(&kk, by), &v.append(&vk, by)];
        if !spec.sinks {
            return m.attend_rows(spec.mask, spec.scale, qkv, by, ids.as_ref());
        }
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(spec.mask, spec.scale, qkv, by, ids.as_ref(), &sinks)
    }
}

/// QSA indexer graphs: whole sequences or ragged step rows.
mod qsa {
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, Rows, Seqs};
    use tessera_graph::{DType, Dim, DimExpr, DimName, Graph, PathSeg, Qsa, QsaMrope, TensorType};
    use tessera_trace::{EntryKind, Model, Port, Role};

    const HEADS: DimName = DimName::named("IndexHeads");
    const DIM: DimName = DimName::named("IndexDim");

    /// One QSA indexer graph.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct QsaIndex {
        pub seqs: u64,
        pub context: u64,
        /// Ragged step rows. A null builds a whole forward.
        #[serde(deserialize_with = "Option::deserialize")]
        pub max_rows: Option<u64>,
        /// Ragged input rows per `Rows`.
        pub row_scale: u64,
        pub heads: u64,
        pub dim: u64,
        pub compress: u32,
        pub budget: u32,
        pub rotary: u32,
        pub theta: f32,
        pub eps: f32,
        #[serde(deserialize_with = "Option::deserialize")]
        pub mrope: Option<QsaMrope>,
        /// A kept cache of block keys. Ragged only.
        pub block_cache: bool,
    }

    fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
        Port {
            role,
            ty: TensorType::new(shape, dtype),
        }
    }

    /// The graph `spec` names.
    pub fn qsa_index(spec: &QsaIndex) -> Graph {
        let mut dims = vec![
            Dim::fixed(HEADS, spec.heads),
            Dim::fixed(DIM, spec.dim),
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
        ];
        if let Some(rows) = spec.max_rows {
            dims.push(Dim::bounded(Rows, rows));
        }
        let m = Model::new(dims);
        let k_norm = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([DIM], DType::F32),
        );
        let cfg = Qsa {
            compress: spec.compress,
            budget: spec.budget,
            rotary: spec.rotary,
            theta: spec.theta,
            eps: spec.eps,
            ragged: spec.max_rows.is_some(),
            mrope: spec.mrope,
            block_cache: None,
        };
        let picked = match spec.max_rows {
            None => whole(spec, &m, cfg, &k_norm),
            Some(_) => ragged(spec, &m, cfg, &k_norm),
        };
        m.finish([(Role::Keys, &picked)])
    }

    fn whole(
        spec: &QsaIndex,
        m: &Model,
        cfg: Qsa,
        k_norm: &tessera_trace::Tensor,
    ) -> tessera_trace::Tensor {
        assert!(!spec.block_cache, "a block cache needs ragged rows");
        assert_eq!(spec.row_scale, 1, "a row scale needs ragged rows");
        let seq = |rest: &[DimExpr]| [vec![Seqs.into(), Context.into()], rest.to_vec()].concat();
        let mut ports = vec![
            port(Role::Tokens, seq(&[HEADS.into(), DIM.into()]), DType::F32),
            port(Role::Tokens, seq(&[DIM.into()]), DType::F32),
        ];
        if spec.mrope.is_some() {
            ports.push(port(Role::Mrope, seq(&[3u64.into()]), DType::U32));
        }
        let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
        let (q, k) = (ins.next().expect("q"), ins.next().expect("k"));
        m.qsa_mrope(cfg, [&q, &k, k_norm], ins.next().as_ref())
    }

    fn ragged(
        spec: &QsaIndex,
        m: &Model,
        cfg: Qsa,
        k_norm: &tessera_trace::Tensor,
    ) -> tessera_trace::Tensor {
        let rows = match spec.row_scale {
            1 => DimExpr::from(Rows),
            n => DimExpr::Mul(Box::new(Rows.into()), Box::new(n.into())),
        };
        let mut ports = vec![
            port(
                Role::Tokens,
                vec![rows.clone(), HEADS.into(), DIM.into()],
                DType::F32,
            ),
            port(Role::Tokens, vec![rows.clone(), DIM.into()], DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
        ];
        if spec.mrope.is_some() {
            ports.push(port(Role::Mrope, vec![rows, 3u64.into()], DType::U32));
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let mut next = |what| ins.next().expect(what);
        let (q, k, slots, pos) = (next("q"), next("k"), next("slots"), next("positions"));
        let mr = ins.next();
        let by = [&slots, &pos];
        let k_all = k.append(
            &m.kept(TensorType::new([Seqs, Context, DIM], DType::F32)),
            by,
        );
        let mr_all = mr.map(|mr| {
            let shape: Vec<DimExpr> = vec![Seqs.into(), Context.into(), 3u64.into()];
            mr.append(&m.kept(TensorType::new(shape, DType::U32)), by)
        });
        let qkn = [&q, &k_all, k_norm];
        if !spec.block_cache {
            return m.qsa_rows_mrope(cfg, qkn, by, mr_all.as_ref());
        }
        let blocks = DimExpr::Const(spec.dim / u64::from(spec.compress));
        let cache = m.kept(TensorType::new(
            vec![Seqs.into(), Context.into(), blocks],
            DType::F32,
        ));
        m.qsa_rows_mrope_cached(cfg, qkn, by, mr_all.as_ref(), &cache)
    }
}

/// MLA steps whose query arrives as head-major nope and rope.
mod split_mla {
    use crate::graphs::push_node;
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
    use tessera_graph::{
        Attend, DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, Mask, Op, Output, Port,
        Role, Shape, TensorType, View,
    };

    /// One split-query MLA step graph.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SplitMla {
        pub seqs: u64,
        pub context: u64,
        pub max_rows: u64,
        pub heads: u64,
        /// Query lanes without rotation. The output keeps these.
        pub nope: u64,
        /// Rotated query lanes after `nope`.
        pub rope: u64,
        pub mask: Mask,
        pub scale: f32,
    }

    /// The graph `spec` names.
    pub fn split_mla(spec: &SplitMla) -> Graph {
        let width = spec.nope + spec.rope;
        let mut g = Graph::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Rows, spec.max_rows),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(KvHeads, 1),
            Dim::fixed(HeadDim, width),
        ]);
        let sh = |a: DimName, b: DimName, c: u64| {
            TensorType::new(
                Shape(vec![a.into(), b.into(), DimExpr::Const(c)]),
                DType::F32,
            )
        };
        let kv_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
        let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let id_ty = TensorType::new([Rows], DType::U32);
        let ports = [
            (Role::Tokens, sh(Heads, Rows, spec.nope)),
            (Role::Tokens, kv_ty),
            (Role::Slots, id_ty.clone()),
            (Role::Positions, id_ty),
            (Role::Tokens, sh(Heads, Rows, spec.rope)),
        ];
        let mut ins = Vec::new();
        for (port, (_, ty)) in ports.iter().enumerate() {
            let op = Op::Input {
                entry: 0,
                port: port as u32,
            };
            ins.push(push_node(&mut g, op, vec![], ty.clone()));
        }
        let [nope, k_in, slots, pos, rope] = ins[..] else {
            unreachable!("five ports above");
        };
        g.kept.push(kept_ty.clone());
        let k = push_node(&mut g, Op::Append(0), vec![k_in, slots, pos], kept_ty);
        let swap = || Op::View(View::Permute(vec![1, 0, 2]));
        let nope = push_node(&mut g, swap(), vec![nope], sh(Rows, Heads, spec.nope));
        let rope = push_node(&mut g, swap(), vec![rope], sh(Rows, Heads, spec.rope));
        let q_ty = sh(Rows, Heads, width);
        let q = push_node(
            &mut g,
            Op::View(View::Concat),
            vec![nope, rope],
            q_ty.clone(),
        );
        let attend = Op::Attend(Attend {
            mask: spec.mask,
            scale: spec.scale,
            picked: false,
            ragged: true,
            sinks: false,
            rel_bias: false,
        });
        let att = push_node(&mut g, attend, vec![q, k, k, slots, pos], q_ty);
        let slice = Op::View(View::Slice {
            axis: 2,
            start: 0u64.into(),
            len: spec.nope.into(),
        });
        let out = push_node(&mut g, slice, vec![att], sh(Rows, Heads, spec.nope));
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: ports.map(|(role, ty)| Port { role, ty }).into(),
            outputs: vec![Output {
                role: Role::Logits,
                node: out,
            }],
        });
        g
    }
}

pub use listed::{Listed, listed};
pub use qsa::{QsaIndex, qsa_index};
pub use split_mla::{SplitMla, split_mla};
