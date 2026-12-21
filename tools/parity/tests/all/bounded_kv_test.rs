//! End-to-end bounded KV engine, compaction, and batch tests.

use tessera_engine::comm::{Sockets, Transport};
use tessera_engine::testing::{host_settings, loopback_links, row, two_place};
use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, Recipe, Row, Weight};
use tessera_graph::{
    Composite, DimName, EntryKind, Graph, Node, NodeId, Op, Pairs, Region, Shape, TensorType,
    name_region, verify,
};
use tessera_models::decoder::{self, Scales};
use tessera_models::rope_scale::Scaled;
use tessera_models::shared::{Stack, Swiglu};
use tessera_models::{gemma4, glm53f, inkling2, mla, qwen4_exp};
use tessera_parity::{
    bounded_bias_gate, bounded_check_mla_plan, bounded_check_presets, bounded_check_rewrite_guards,
    bounded_compact_batch, bounded_compact_nope, bounded_reuse_prefix, frame,
};
use tessera_testkit::{Noise, max_abs_diff, weights};

type Setup = (tessera_graph::Graph, Vec<Weight>);

/// A small decoder with `seqs` slots and its noise weights.
fn model(seqs: u64, head_dim: u64) -> Setup {
    let mut stack = Stack::small(4 * head_dim, head_dim, 4 * head_dim);
    (stack.vocab, stack.max_seqs, stack.max_context) = (128, seqs, 2048);
    (stack.layers, stack.heads) = (2, 4);
    let cfg = decoder::Config {
        stack,
        kv_heads: 2,
        rope_theta: 10_000.0,
        rope_scale: None,
        eps: 1e-6,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: false,
    };
    let g = decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&cfg);
    let ws = weights(&g, &mut Noise(11))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    (g, ws)
}

#[test]
fn compact_batch() {
    bounded_compact_batch(model(1, 64));
}

fn small_mla_cfg() -> mla::Config {
    let mut cfg = mla::Config::deepseek_small();
    cfg.stack = Stack::sized([128, 32, 2, 2, 16, 32], 1, 2048);
    (cfg.dense_layers, cfg.q_latent, cfg.dense_ffn) = (1, 16, 32);
    (cfg.nope, cfg.rope, cfg.latent, cfg.experts) = (8, 8, 16, 4);
    cfg
}

#[test]
fn compact_mla() {
    let mut cfg = small_mla_cfg();
    let g = mla::stepper::<mla::Moe>(&cfg);
    bounded_check_mla_plan(&g, (16, 8, 4, Pairs::Adjacent));
    let ws = weights(&g, &mut Noise(19))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    bounded_compact_batch((g.clone(), ws));

    cfg.rope_scale = Some(mla::RopeScale {
        scaled: Scaled {
            inv_freq: vec![1.0, 0.5, 0.25, 0.125],
            attention: 1.0,
        },
        score: 1.0,
    });
    let mut ds = Stack::small(64, 16, 64);
    (ds.vocab, ds.max_seqs, ds.max_context, ds.layers, ds.heads) = (128, 1, 2048, 2, 4);
    let dcfg = decoder::Config {
        stack: ds,
        kv_heads: 2,
        rope_scale: Some(Scaled {
            inv_freq: vec![1.0; 8],
            attention: 1.0,
        }),
        ..decoder::Config::qwen2_small()
    };
    let mut icfg = inkling2::Config::small();
    icfg.stack.max_context = 2048;
    bounded_check_rewrite_guards(
        &g,
        &[
            mla::stepper::<mla::Moe>(&cfg),
            decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg),
        ],
        &inkling2::stepper::<inkling2::Plain>(&icfg),
    );

    let mut gcfg = glm53f::Config::glm53f_small();
    gcfg.stack = Stack::sized([128, 16, 2, 2, 8, 8], 1, 2048);
    let gg = glm53f::stepper::<glm53f::Plain>(&gcfg);
    let gws = weights(&gg, &mut Noise(23))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    bounded_compact_nope((gg, gws));

    let presets: Vec<(&str, tessera_graph::Graph)> = tessera_models::preset::PRESETS
        .iter()
        .filter_map(|e| {
            let g = (e.value.small?)();
            g.entries
                .iter()
                .any(|en| en.kind == EntryKind::Step)
                .then(|| (e.keys[0], g))
        })
        .collect();
    bounded_check_presets(&presets);
}

#[test]
fn reuse_prefix() {
    bounded_reuse_prefix(model(2, 16));
}

/// A rank over `links`, or the engine alone.
fn opened(links: Option<[Sockets; 2]>, cfg: BoundedKvConfig) -> Engine {
    let (g, stored) = model(1, 16);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let mut engine = match links {
        Some([sums, control]) => {
            let control: Box<dyn Transport> = Box::new(control);
            let place = two_place(false);
            let at = (&recipe, &settings);
            Engine::open_ranked_bounded(g, 2048, at, place, sums, control, cfg).unwrap()
        }
        None => Engine::open_bounded(g, 2048, &recipe, &settings, cfg).unwrap(),
    };
    engine.load(&stored).unwrap();
    engine
}

/// Ranks compact their own heads in step with the lead.
#[test]
fn bounded_ranks() {
    let rows: Vec<Row> = (0..600)
        .map(|i| row(0, ((i * 7 + 3) % 60 + 1) as u32, i as u32))
        .collect();
    let zero = BoundedKvConfig {
        bias_scale: 0.0,
        ..frame(BoundedKvMode::Merge)
    };
    for cfg in [
        frame(BoundedKvMode::Streaming),
        zero,
        frame(BoundedKvMode::Merge),
    ] {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let follower = std::thread::spawn(move || {
            opened(Some([s1, c1]), cfg).follow().unwrap();
        });
        let mut lead = opened(Some([s0, c0]), cfg);
        let mut alone = opened(None, cfg);
        // The second pass starts from a reset slot.
        for _ in 0..2 {
            let (got, _) = lead.last_logits(&rows).unwrap();
            let (want, _) = alone.last_logits(&rows).unwrap();
            let top = want.iter().fold(1.0f32, |m, x| m.max(x.abs()));
            assert!(max_abs_diff(&got, &want) / top < 1e-2);
            let cursors = |e: &Engine| {
                let s = e.bounded_stats(0).unwrap();
                (s.t_true, s.t_frame, s.compactions)
            };
            assert_eq!(cursors(&lead), cursors(&alone));
            assert!(cursors(&lead).2 >= 5);
            lead.reset_slot(0);
            alone.reset_slot(0);
        }
        assert!(lead.global_kv_bytes() < alone.global_kv_bytes());
        lead.dismiss().unwrap();
        follower.join().unwrap();
    }
}

#[test]
fn bias_fast_attend() {
    let mut ds = Stack::small(256, 128, 256);
    (ds.max_seqs, ds.max_context, ds.layers, ds.heads) = (1, 2560, 1, 8);
    let dcfg = decoder::Config {
        stack: ds,
        kv_heads: 2,
        ..decoder::Config::qwen2_small()
    };
    let mut gcfg = gemma4::small();
    (gcfg.stack.max_seqs, gcfg.stack.max_context, gcfg.per_layer) = (1, 2560, 0);
    (gcfg.stack.layers, gcfg.first_shared) = (2, 2);
    (gcfg.full_head_dim, gcfg.full_turned) = (512, 64);
    let mut mcfg = mla::Config::deepseek_small();
    mcfg.stack = Stack::sized([64, 128, 1, 16, 128, 128], 1, 2560);
    (mcfg.dense_layers, mcfg.q_latent) = (1, 128);
    (mcfg.nope, mcfg.rope, mcfg.latent) = (128, 64, 512);
    bounded_bias_gate([
        (
            "gqa128",
            decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg),
        ),
        ("gemma4", gemma4::stepper::<tessera_trace::Linear>(&gcfg)),
        ("mla", mla::stepper::<mla::Moe>(&mcfg)),
    ]);
}

/// Inserts `node` at `at` and shifts later node indices.
fn insert_node_at(g: &mut Graph, at: u32, node: Node) {
    let bump = |id: &mut NodeId| {
        if id.0 >= at {
            id.0 += 1;
        }
    };
    g.nodes.insert(at as usize, node);
    for n in &mut g.nodes {
        n.args.iter_mut().for_each(bump);
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            bump(&mut o.node);
        }
    }
    for r in &mut g.regions {
        bump(&mut r.start);
        bump(&mut r.end);
        r.outputs.iter_mut().for_each(bump);
    }
    for k in 0..g.regions.len() {
        let (s, e) = (g.regions[k].start, g.regions[k].end);
        g.regions[k].inputs = g.reads(s, e);
    }
}

/// Opens `g` in both modes and checks QSA pruning.
fn open_pruned_qsa(g: &Graph, orig_kept: usize) -> [Graph; 2] {
    [BoundedKvMode::Streaming, BoundedKvMode::Merge].map(|mode| {
        let eng = Engine::open_bounded(
            g.clone(),
            2048,
            &Recipe::default(),
            &host_settings(),
            frame(mode),
        )
        .unwrap();
        let plan = eng.bounded_plan().unwrap();
        assert_eq!(plan.layers.len(), 1);
        assert!(plan.qsa_bypassed >= 1);
        let out = eng.probe().graph().clone();
        assert!(!out.nodes.iter().any(|n| matches!(n.op, Op::Qsa(_))));
        assert!(out.kept.len() < orig_kept);
        verify(&out).unwrap();
        out
    })
}

/// Names `r` with sequential port and output labels.
fn label_named(g: &Graph, r: &mut Region, name: &str) {
    let in_names: Vec<String> = (0..r.inputs.len()).map(|i| format!("i{i}")).collect();
    let out_names: Vec<String> = (0..r.outputs.len()).map(|i| format!("o{i}")).collect();
    let ports: Vec<(&str, NodeId)> = in_names
        .iter()
        .map(String::as_str)
        .zip(r.inputs.iter().copied())
        .collect();
    let outs: Vec<&str> = out_names.iter().map(String::as_str).collect();
    name_region(g, r, name, &ports, &outs, &[], &[]).unwrap();
}

#[test]
fn prune_qsa_regions() {
    let mut cfg = qwen4_exp::Config::dense_tiny();
    cfg.multimodal = true;
    cfg.stack.max_context = 2048;
    let base = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&cfg);
    let orig_kept = base.kept.len();

    let layer_idx = base
        .regions
        .iter()
        .position(|r| r.kind == Composite::Layer)
        .unwrap();
    let layer0 = base.regions[layer_idx].clone();
    let mrope_app = NodeId(layer0.start.0 - 1);
    assert!(matches!(base.node(mrope_app).op, Op::Append(_)));
    let readers: Vec<&Op> = base
        .nodes
        .iter()
        .filter(|n| n.args.contains(&mrope_app))
        .map(|n| &n.op)
        .collect();
    assert!(!readers.is_empty() && readers.iter().all(|op| matches!(op, Op::Qsa(_))));

    // Control: unmodified graph opens cleanly in both modes.
    let ctrl = open_pruned_qsa(&base, orig_kept);

    // M1 repro: Layer exports pruned QSA Append.
    let mut m1 = base.clone();
    let r = &mut m1.regions[layer_idx];
    r.start = mrope_app;
    r.outputs.push(mrope_app);
    let (s, e) = (r.start, r.end);
    m1.regions[layer_idx].inputs = m1.reads(s, e);
    verify(&m1).unwrap();
    open_pruned_qsa(&m1, orig_kept);

    // Invalidated Composite::Named region wrapping pruned QSA Append.
    let mut named_g = base.clone();
    let mut nreg = Region {
        kind: Composite::Named,
        start: mrope_app,
        end: layer0.end,
        inputs: named_g.reads(mrope_app, layer0.end),
        outputs: [mrope_app]
            .into_iter()
            .chain(layer0.outputs.iter().copied())
            .collect(),
        named: None,
    };
    label_named(&named_g, &mut nreg, "qsa_mrope");
    named_g.regions.push(nreg);
    verify(&named_g).unwrap();
    for out in open_pruned_qsa(&named_g, orig_kept) {
        assert!(
            !out.regions
                .iter()
                .any(|r| r.named.as_ref().is_some_and(|n| n.name == "qsa_mrope"))
        );
    }

    // Nested region collapsing to identical span after pruning.
    let mut nested = base.clone();
    nested.regions.push(Region {
        kind: Composite::Model,
        start: mrope_app,
        end: layer0.end,
        inputs: nested.reads(mrope_app, layer0.end),
        outputs: [mrope_app]
            .into_iter()
            .chain(layer0.outputs.iter().copied())
            .collect(),
        named: None,
    });
    verify(&nested).unwrap();
    for (out, base_out) in open_pruned_qsa(&nested, orig_kept).iter().zip(&ctrl) {
        assert_eq!(out.regions.len(), base_out.regions.len());
    }

    // Surviving region body whose sole output is pruned.
    let mut empty_out = base.clone();
    let val_id = (0..mrope_app.0)
        .map(NodeId)
        .find(|&id| {
            let ty = &empty_out.node(id).ty;
            ty.rank() == 2 && ty.dtype.is_float() && ty.shape.0[0] == DimName::Rows.into()
        })
        .unwrap();
    let val_ty = empty_out.node(val_id).ty.clone();
    let extra_k = empty_out.kept.len() as u32;
    let kept_ty = TensorType::new(
        Shape(vec![
            DimName::Seqs.into(),
            DimName::Context.into(),
            val_ty.shape.0[1].clone(),
        ]),
        val_ty.dtype,
    );
    empty_out.kept.push(kept_ty.clone());
    let mut live_app = empty_out.node(mrope_app).clone();
    live_app.op = Op::Append(extra_k);
    live_app.args[0] = val_id;
    live_app.ty = kept_ty;
    insert_node_at(&mut empty_out, mrope_app.0, live_app);
    let shifted_mrope = NodeId(mrope_app.0 + 1);
    let end = NodeId(shifted_mrope.0 + 1);
    empty_out.regions.push(Region {
        kind: Composite::Attention,
        start: mrope_app,
        end,
        inputs: empty_out.reads(mrope_app, end),
        outputs: vec![shifted_mrope],
        named: None,
    });
    verify(&empty_out).unwrap();
    for (out, base_out) in open_pruned_qsa(&empty_out, empty_out.kept.len())
        .iter()
        .zip(&ctrl)
    {
        assert_eq!(out.regions.len(), base_out.regions.len());
    }

    // Step 5 rewire invalidates a surviving Named region cleanly.
    let (mut plain, _) = model(1, 16);
    let att_idx = plain
        .regions
        .iter()
        .position(|r| r.kind == Composite::Attention)
        .unwrap();
    let mut att_reg = plain.regions[att_idx].clone();
    label_named(&plain, &mut att_reg, "plain_att");
    plain.regions[att_idx] = att_reg;
    verify(&plain).unwrap();
    let eng = Engine::open_bounded(
        plain,
        2048,
        &Recipe::default(),
        &host_settings(),
        frame(BoundedKvMode::Merge),
    )
    .unwrap();
    let out = eng.probe().graph().clone();
    verify(&out).unwrap();
    assert!(
        !out.regions
            .iter()
            .any(|r| r.named.as_ref().is_some_and(|n| n.name == "plain_att"))
    );
}
