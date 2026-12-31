use super::{
    BridgeConfig, Config, MarkovConfig, TargetSpec, default_layers, stepper, stepper_host_embed,
};
use tessera_graph::{Op, Parts, Placement, Role, Stage};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_core::shared::dflash_shard;
use tessera_trace::{Norm, PathSeg};

const KIMI_DSPARK: &str = r#"{"architectures":["DSparkDraftModel"],"aux_hidden_state_layer_ids":[76,80,84,88,92],"block_size":7,"confidence_head_with_markov":true,"draft_vocab_size":163840,"enable_confidence_head":true,"full_attention_causal":true,"markov_head_type":"vanilla","markov_rank":512,"mask_token_id":163839,"sample_from_anchor":true,"sliding_window_non_causal":false,"speculators_model_type":"dspark","target_hidden_size":null,"tie_word_embeddings":false,"transformer_layer_config":{"attention_bias":false,"head_dim":64,"hidden_act":"silu","hidden_size":7168,"intermediate_size":14336,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"num_attention_heads":96,"num_hidden_layers":5,"num_key_value_heads":16,"rms_norm_eps":1e-05,"rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"sliding_window":2048,"tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":163840}}"#;

/// An untied drafter target.
fn target(vocab: u64, hidden: u64, layers: u64) -> TargetSpec {
    TargetSpec {
        vocab,
        hidden,
        layers,
        tied: false,
    }
}

fn parse(json: &str, target: &TargetSpec) -> Result<Config, String> {
    let offer = Offered::parse("config.json", json)?;
    let mut keys = Keys::new(std::slice::from_ref(&offer));
    let cfg = Config::read(&mut keys, target, 1, 65_536);
    keys.finish().map_err(|e| e.to_string())?;
    Ok(cfg)
}

#[test]
fn speculators_dspark() {
    assert!(default_layers(u64::MAX, u64::MAX).is_empty() && default_layers(4, 5).is_empty());
    assert_eq!(default_layers(36, 5), vec![1, 9, 17, 25, 33]);
    let kimi = target(163_840, 7168, 93);
    let cfg = parse(KIMI_DSPARK, &kimi).unwrap();
    assert_eq!(cfg.target_layers, vec![75, 79, 83, 87, 91]);
    assert_eq!(
        (cfg.tap_layers(), cfg.tap_width()),
        (vec![76, 80, 84, 88, 92], 35_840)
    );
    assert_eq!(
        (cfg.block_size, cfg.draft_len(), cfg.mask_token),
        (7, 7, 163_839)
    );
    assert_eq!(
        (
            cfg.stack.vocab,
            cfg.stack.hidden,
            cfg.stack.layers,
            cfg.stack.heads,
            cfg.stack.head_dim,
            cfg.stack.ffn,
            cfg.kv_heads,
        ),
        (163_840, 7168, 5, 96, 64, 14_336, 16)
    );
    assert_eq!(
        (cfg.sliding_window, cfg.causal, cfg.rope_theta, cfg.eps),
        (Some(2048), true, 10_000.0, 1e-5)
    );
    assert_eq!(
        cfg.markov,
        Some(MarkovConfig {
            rank: 512,
            confidence: Some(true),
        })
    );
    assert!(!cfg.tied && cfg.sample_from_anchor);

    let unsorted = parse(
        &KIMI_DSPARK.replace("[76,80,84,88,92]", "[92,80,76,88,84]"),
        &kimi,
    )
    .unwrap();
    assert_eq!(unsorted.tap_layers(), vec![76, 80, 84, 88, 92]);

    let full_c = parse(
        &KIMI_DSPARK
            .replace("\"sliding_attention\"", "\"full_attention\"")
            .replace(
                "\"use_sliding_window\":true",
                "\"use_sliding_window\":false",
            ),
        &kimi,
    )
    .unwrap();
    assert!(full_c.causal && full_c.sliding_window.is_none());

    let tied_override = parse(
        &KIMI_DSPARK.replace(
            "\"tie_word_embeddings\":false,\"use_sliding_window\"",
            "\"tie_word_embeddings\":true,\"use_sliding_window\"",
        ),
        &kimi,
    )
    .unwrap();
    assert!(!tied_override.tied);

    let recipe = Offered::parse(
        "recipe",
        r#"{"transformer_layer_config":{"tie_word_embeddings":true}}"#,
    )
    .unwrap();
    let base = Offered::parse("config.json", KIMI_DSPARK).unwrap();
    let offers = [recipe, base];
    let mut keys = Keys::new(&offers);
    let rcfg = Config::read(&mut keys, &kimi, 1, 65_536);
    keys.finish().unwrap();
    assert!(rcfg.tied);

    for bad in [
        KIMI_DSPARK.replace("[76,80,84,88,92]", "[0,80]"),
        KIMI_DSPARK.replace("[76,80,84,88,92]", "[76,76]"),
        KIMI_DSPARK.replace("[76,80,84,88,92]", "[94]"),
        KIMI_DSPARK.replace(
            "\"aux_hidden_state_layer_ids\":[76,80,84,88,92]",
            "\"num_target_layers\":95,\"aux_hidden_state_layer_ids\":[95]",
        ),
        KIMI_DSPARK
            .replace(
                "\"sliding_window_non_causal\":false",
                "\"sliding_window_non_causal\":true",
            )
            .replace(
                "\"use_sliding_window\":true",
                "\"is_causal\":true,\"use_sliding_window\":true",
            ),
        KIMI_DSPARK.replace("\"sliding_window\":2048", "\"sliding_window\":1"),
        KIMI_DSPARK.replace("\"target_hidden_size\":null", "\"target_hidden_size\":4096"),
        KIMI_DSPARK.replacen("\"sliding_attention\"", "\"linear_attention\"", 1),
        KIMI_DSPARK.replace(
            "\"block_size\":7,",
            "\"block_size\":7,\"no_rope_layers\":[5],",
        ),
        KIMI_DSPARK.replace(
            "\"block_size\":7,",
            "\"block_size\":7,\"tap_mode\":\"bad\",",
        ),
    ] {
        assert!(parse(&bad, &kimi).is_err(), "{bad}");
    }
    let nc_add = "\"sliding_window_non_causal\":true,\"conv_kernel_size\":2,\"conv_group_size\":16,\"selector_rank\":256,\"selector_top_k\":16";
    let nc = parse(
        &KIMI_DSPARK
            .replace("\"sliding_window_non_causal\":false", nc_add)
            .replace("\"markov_head_type\":\"vanilla\",\"markov_rank\":512,", ""),
        &kimi,
    )
    .unwrap();
    assert!(!nc.causal && nc.sliding_window == Some(2048));
    assert!(nc.conv.is_some_and(|c| (c.taps, c.group_size) == (2, 16)));
    assert!(nc.selector.is_some_and(|s| (s.rank, s.top_k) == (256, 16)));
    let m_json = KIMI_DSPARK
        .replacen("\"sliding_attention\"", "\"full_attention\"", 1)
        .replace(
            "\"block_size\":7,",
            "\"block_size\":7,\"no_rope_layers\":[0],",
        );
    let mixed = parse(&m_json, &kimi).unwrap();
    assert!(mixed.layer_window(0).is_none() && mixed.layer_window(1) == Some(2048));
    assert!(mixed.all_sliding_window().is_none() && mixed.has_sliding_window());
    assert!(mixed.layer_no_rope(0) && !mixed.layer_no_rope(1));

    assert_eq!(cfg.active_shortlist(), Some(256));

    for g in [stepper::<Norm>(&cfg), stepper_host_embed::<Norm>(&cfg)] {
        let sharded =
            dflash_shard::shard(&g, &Parts::even(6), &|_, _, _, c| c.is_multiple_of(32)).unwrap();
        assert!(sharded.whole.is_empty(), "{:?}", sharded.whole);
        let sh = sharded.graph;
        let at = |dot: &str| {
            let at = sh
                .weights
                .iter()
                .position(|w| PathSeg::dotted(&w.path) == dot);
            at.unwrap_or_else(|| panic!("missing {dot}"))
        };
        let split = "fc layers.0.q layers.0.k layers.0.o layers.0.mlp.gate layers.0.mlp.down head";
        for dot in split.split(' ') {
            let placed = sh.weights[at(dot)].ty.placement;
            assert_ne!(placed, Placement::Replicated, "{dot}");
        }
        let w2 = &sh.weights[at("markov_head.markov_w2")];
        assert_eq!(w2.ty.placement, Placement::Replicated);
        // Greedy decode keeps one top-k gather and zero reduces.
        let head_w = at("head") as u32;
        let head_mm = sh
            .nodes
            .iter()
            .position(|n| n.op == Op::Matmul && sh.node(n.args[1]).op == Op::Weight(head_w))
            .unwrap();
        let mut live = vec![false; sh.nodes.len()];
        for o in &sh.entries[0].outputs {
            if matches!(o.role, Role::Tokens | Role::Taps) {
                live[o.node.0 as usize] = true;
            }
        }
        for i in (0..sh.nodes.len()).rev() {
            if live[i] {
                for a in &sh.nodes[i].args {
                    live[a.0 as usize] = true;
                }
            }
        }
        let after = |st: Stage| {
            sh.nodes
                .iter()
                .enumerate()
                .skip(head_mm + 1)
                .filter(|&(i, n)| live[i] && matches!(&n.op, Op::Row(r) if r.0.contains(&st)))
                .count()
        };
        assert_eq!((after(Stage::AllGather), after(Stage::AllReduce)), (1, 0));
    }
}

#[test]
fn kfly_reads_config() {
    let t_cfg = crate::decoder::Config::toy(1, 24);
    let mut spec = target(t_cfg.stack.vocab, t_cfg.stack.hidden, t_cfg.stack.layers);
    spec.tied = t_cfg.tied;
    let o = Offered::parse("c", r#"{"block_size":4,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"draft_block_causal":true,"mask_token_id":0,"target_layer_ids":[0,1]},"kfly_config":{"transfer_rank":16,"message_size":8,"top_k":4}}"#).unwrap();
    let mut k = Keys::new(std::slice::from_ref(&o));
    let kcfg = Config::read(&mut k, &spec, 1, 24);
    let want = BridgeConfig {
        code_size: 16,
        rank: 8,
        top_k: 4,
        eps: 1e-6,
    };
    assert_eq!(kcfg.bridge, Some(want));
    let (h1, h2, f) = ("a".repeat(64), "b".repeat(64), "t/v.safetensors");
    let head = r#"{"block_size":4,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"dflash_config":{"mask_token_id":0"#;
    let tv = format!(r#""target_vocab":{{"file":"{f}","sha256":"{h1}","base_sha256":"{h2}"}}"#);
    let top = format!("{head}}},{tv}}}");
    let cfg = parse(&top, &spec).unwrap();
    assert_eq!(
        cfg.target_vocab,
        parse(&format!("{head},{tv}}}}}"), &spec)
            .unwrap()
            .target_vocab
    );
    assert_eq!(cfg.target_vocab.unwrap().primary.file, f);
    for (a, b) in [
        (f, "../x"),
        (f, "/x"),
        (&h1[..], &"g".repeat(64)),
        (&h2[..], "dead"),
    ] {
        assert!(parse(&top.replace(a, b), &spec).is_err());
    }
    let (h3, h4, f2) = ("c".repeat(64), "d".repeat(64), "dense/bf16/v.safetensors");
    let vjson = format!(
        r#"{head}}},"target_vocab":{{"file":"{f}","sha256":"{h1}","base_sha256":"{h2}","variants":[{{"file":"{f2}","sha256":"{h3}","base_sha256":"{h4}"}}]}}}}"#
    );
    let vcfg = parse(&vjson, &spec).unwrap().target_vocab.unwrap();
    assert_eq!(vcfg.variants.len(), 1);
    assert_eq!(vcfg.match_base(&h2).unwrap().file, f);
    assert_eq!(vcfg.match_base(&h4).unwrap().file, f2);
    assert_eq!(vcfg.match_file(f2).unwrap().sha256, h3);
    assert_eq!(vcfg.base_hashes(), [h2.as_str(), h4.as_str()]);
    for bad in [
        vjson.replace(&h4, &h2),
        vjson.replace(f2, "../escape.safetensors"),
        vjson
            .replace(r#""variants":["#, r#""variants":"#)
            .replace("]}}", "}}"),
        vjson.replace(
            &format!(r#""base_sha256":"{h4}""#),
            &format!(r#""base_sha256":"{h4}","variants":[]"#),
        ),
    ] {
        assert!(parse(&bad, &spec).is_err(), "{bad}");
    }
    let fspec = target(128, 16, 2);
    let dv = r#"{"block_size":4,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"num_hidden_layers":2,"rms_norm_eps":1e-6,"rope_theta":1e6,"tie_word_embeddings":false,"draft_vocab_size":32,"dflash_config":{"mask_token_id":0,"target_layer_ids":[0,1]}}"#;
    let dcfg = parse(dv, &fspec).unwrap();
    assert_eq!(dcfg.draft_vocab, Some(32));
    let dvs = dv.replace(
        r#""target_layer_ids":[0,1]"#,
        r#""selector_rank":8,"selector_top_k":4,"target_layer_ids":[0,1]"#,
    );
    let dscfg = parse(&dvs, &fspec).unwrap();
    assert_eq!(dscfg.draft_vocab, Some(32));
    assert_eq!(dscfg.selector.map(|s| (s.rank, s.top_k)), Some((8, 4)));
    let whole = parse(&dv.replace("32,", "128,"), &fspec).unwrap();
    assert_eq!(whole.draft_vocab, None);
    for (a, b) in [("32,", "0,"), ("32,", "129,"), ("false,", "true,")] {
        assert!(parse(&dv.replace(a, b), &fspec).is_err());
    }
    let dq = dv.replacen("{", r#"{"draft_quant":"int4_all","#, 1);
    let quant = parse(&dq, &fspec).unwrap().quant;
    assert_eq!(quant, super::DraftQuant::Int4All);
    assert_eq!(super::DraftQuant::parse("bogus"), None);
}

#[test]
fn mistral5_readout_dflash2() {
    let json = r#"{"architectures":["DFlashDraftModel"],"vocab_size":262144,"hidden_size":3072,"intermediate_size":9216,"num_hidden_layers":5,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-5,"rope_theta":1000000.0,"tie_word_embeddings":false,"is_causal":true,"use_sliding_window":true,"sliding_window":2048,"block_size":16,"num_target_layers":72,"dflash_config":{"arch":"A","block_size":16,"mask_token_id":262143,"tap_mode":"readout","target_layer_ids":[5,21,39,57,72],"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":32}}"#;
    let (blk, sub) = (target(262_144, 3072, 40), target(262_144, 3072, 72));
    let mut cfg = parse(json, &blk).unwrap();
    let want = vec![4006, 4022, 4040, 4058, 4073];
    assert!(cfg.readout_taps && cfg.causal && cfg.sliding_window == Some(2048));
    assert_eq!((cfg.tap_layers(), cfg.tap_width()), (want.clone(), 15_360));
    assert!(cfg.conv.is_some_and(|c| (c.taps, c.group_size) == (2, 16)));
    assert!(cfg.selector.is_some_and(|s| (s.rank, s.top_k) == (256, 32)));
    cfg.settle_taps(72, false, false).unwrap();
    assert!(!cfg.next_mix && cfg.tap_layers() == want);
    tessera_graph::verify(&stepper::<Norm>(&cfg)).unwrap();
    let add = |s: &str, f: &str| s.replace("\"readout\",", &format!("\"readout\",{f},"));
    let no_num = json.replace("\"num_target_layers\":72,", "");
    assert_eq!(parse(&no_num, &sub).unwrap().tap_layers(), want);
    let nested = add(&no_num, "\"num_target_layers\":72");
    assert_eq!(parse(&nested, &blk).unwrap().tap_layers(), want);
    let plain = parse(&json.replace("\"readout\"", "\"block_readout\""), &sub).unwrap();
    assert!(!plain.readout_taps && plain.tap_layers() == vec![6, 22, 40, 58, 73]);
    assert!(parse(&json.replace("72]", "73]"), &blk).is_err());
    assert!(parse(&add(json, "\"shared_tap_gauge\":true"), &blk).is_err());
    let mut m = parse(&add(json, "\"feature_source\":\"post_next_hc_mix\""), &blk).unwrap();
    assert!(m.settle_taps(72, true, false).is_err());
}
