//! Disk KV prefix isolation, kept plans, bounded guards, unembed picks.

use tessera_engine::kv::{KvConfig, StoreStats};
use tessera_engine::testing::{open_engine, run_reuse, toy_decoder};
use tessera_engine::{Graph, Pick, Tensor};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Pins, Recipe, Settings, kept};
use tessera_rules as _;
use tessera_testkit::Scratch;

fn ssd_run(
    (g, w, prompt): (&Graph, &[Tensor], &[u32]),
    recipe: &Recipe,
    store: &KvConfig,
) -> (Vec<u32>, StoreStats) {
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut e = open_engine(g, w, 64, recipe, &cpu);
    e.set_kv_store(store).unwrap();
    let (toks, _) = run_reuse(&mut e, prompt, 3);
    let st = e.kv_store_stats().unwrap();
    (toks, st)
}

#[test]
fn disk_recipe_isolation() {
    let (g, w) = toy_decoder(2, 64, 71);
    let base = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let bf16 = Recipe {
        compute: Compute::Bf16,
        ..base.clone()
    };
    let act = Recipe {
        pins: Pins {
            activations: BF16_FORM,
            ..base.pins.clone()
        },
        ..base.clone()
    };
    let mut mixed_a = base.clone();
    mixed_a.pins.mixed.insert("w0".into(), vec![2, 4]);
    let mut mixed_b = base.clone();
    mixed_b.pins.mixed.insert("w0".into(), vec![4, 2]);
    let dir = Scratch::new("disk-recipe");
    let spec = format!("ssd:{},size=16M,persist=on,keep=all", dir.display());
    let store = KvConfig::parse(&spec).unwrap();
    let case = (&g, w.as_slice(), prompt.as_slice());
    let (bf16_toks, s1) = ssd_run(case, &bf16, &store);
    assert!(s1.saves > 0 && s1.hits == 0);
    let (exact_toks, s2) = ssd_run(case, &base, &store);
    assert!(s2.hits == 0 && s2.saves > 0);
    for (recipe, want) in [(&base, &exact_toks), (&bf16, &bf16_toks)] {
        let (toks, st) = ssd_run(case, recipe, &store);
        assert!(st.hits > 0 && st.saves == 0 && &toks == want);
    }
    let (_, s3) = ssd_run(case, &act, &store);
    assert!(s3.hits == 0 && s3.saves > 0);
    let (ma_toks, s4) = ssd_run(case, &mixed_a, &store);
    assert!(s4.hits == 0 && s4.saves > 0);
    let (ma_hit, s5) = ssd_run(case, &mixed_a, &store);
    assert!(s5.hits > 0 && s5.saves == 0 && ma_hit == ma_toks);
    let (_, s6) = ssd_run(case, &mixed_b, &store);
    assert!(s6.hits == 0 && s6.saves > 0);
    let mut calibrated = base;
    for (scale, hit) in [(0.125, false), (0.25, false), (0.125, true)] {
        std::sync::Arc::make_mut(&mut calibrated.pins.input_scales).insert("w0".into(), scale);
        let (_, stats) = ssd_run(case, &calibrated, &store);
        assert_eq!(stats.hits > 0, hit);
        assert_eq!(stats.saves == 0, hit);
    }
}

#[test]
fn stateful_kv_spill_restore() {
    use tessera_engine::Weight;
    use tessera_engine::testing::float_weights;
    use tessera_models::qwen4_exp::{Config as Q4, Moe, stepper as q4};
    let mut cfg = Q4::tiny();
    cfg.ple = None;
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 64);
    let g = q4::<Moe>(&cfg);
    let w: Vec<Tensor> = float_weights(&g, 7)
        .into_iter()
        .map(|w| match w {
            Weight::Floats(t) => t,
            _ => unreachable!(),
        })
        .collect();
    let recipe = Recipe {
        kept: &kept::PAGED16,
        ..Recipe::default()
    };
    let prompt: Vec<u32> = (0..35).map(|i| 1 + i % 7).collect();
    let dir = Scratch::new("stateful-kv-store");
    let spec = format!("ssd:{},size=32M,persist=on,keep=all", dir.display());
    let store = KvConfig::parse(&spec).unwrap();
    let cpu = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut cold = open_engine(&g, &w, 64, &recipe, &cpu);
    cold.set_kv_store(&store).unwrap();
    let (toks_cold, kept_cold) = run_reuse(&mut cold, &prompt, 4);
    let st_cold = cold.kv_store_stats().unwrap();
    assert!(st_cold.saves > 0 && st_cold.hits == 0);
    assert_eq!(kept_cold, None);

    let mut warm = open_engine(&g, &w, 64, &recipe, &cpu);
    warm.set_kv_store(&store).unwrap();
    let (toks_warm, kept_warm) = run_reuse(&mut warm, &prompt, 4);
    let st_warm = warm.kv_store_stats().unwrap();
    assert!(st_warm.hits > 0 && st_warm.saves == 0);
    assert_eq!(kept_warm, Some(32));
    assert_eq!(toks_warm, toks_cold);
}

#[test]
fn split_kept_multi_step() {
    use std::collections::HashSet;
    use tessera_engine::drama3::{Config, tower_stepper, tts_stepper};
    use tessera_engine::shared::PlainExperts;
    use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
    use tessera_lower::{Device, lower};
    let cfg = Config::small();
    let dev = Device::default();
    let sizes = [(Seqs, 2), (Rows, 1), (Context, 16), (Segments, 1)];
    // Single-step graph packs kept tensors into one arena.
    let single = lower(&tts_stepper::<PlainExperts>(&cfg), 0, &sizes, &dev).unwrap();
    let single_bufs: HashSet<u32> = single.kept.iter().map(|(_, s)| s.buffer).collect();
    assert!(single.kept.len() > 1);
    assert_eq!(single_bufs.len(), 1);
    // Multi-step graph gives each kept tensor its own buffer.
    let tower = tower_stepper(&cfg.tower, 2, 16);
    for entry in [0, 1] {
        let plan = lower(&tower, entry, &sizes, &dev).unwrap();
        let bufs: HashSet<u32> = plan.kept.iter().map(|(_, s)| s.buffer).collect();
        assert!(plan.kept.len() > 1);
        assert_eq!(bufs.len(), plan.kept.len());
        assert!(plan.kept.iter().all(|(_, s)| s.offset == 0));
    }
}

#[test]
fn bounded_rejects_int4() {
    use tessera_engine::form::INT4_FORM;
    use tessera_engine::testing::small_band;
    use tessera_engine::{Engine, Pick, Settings};
    let (g, _) = tessera_engine::testing::toy_decoder(1, 256, 5);
    let recipe = Recipe {
        pins: Pins::default().kept(INT4_FORM),
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let cfg = small_band();
    let err = Engine::open_bounded(g, 256, &recipe, &settings, cfg)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("float kept cache"), "{err}");
}

#[test]
fn mistral5_unembed_topk_lp() {
    use tessera_engine::testing::{host_settings, open_target};
    use tessera_engine_hooks::{Hooks, top1_lp};
    use tessera_interp::{Tensor, run};
    use tessera_models::mistral5::{Config, Moe, mtp_tap_layer, stepper};
    use tessera_testkit::{Noise, argmax, weights};

    let mut cfg = Config::mistral5_small();
    cfg.stack.ffn = 512;
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let g = stepper::<Moe>(&cfg);
    let tws = weights(&g, &mut Noise(41));
    let mut engine = open_target(&g, &tws, cfg.stack.max_context as usize, &host_settings());
    assert_eq!(engine.draft_vocab_cap(), Some(cfg.stack.vocab as usize));
    let hid = cfg.stack.hidden as usize;
    let h_vals: Vec<f32> = (0..hid).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let full = run(&g, &tws, 1, &[Tensor::f32(vec![1, hid], h_vals.clone())]).unwrap();
    let full_logits = full[1].floats().unwrap();
    for limit in [32usize, 8] {
        let slice = &full_logits[..limit];
        let mut sorted = slice.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let want_id = argmax(slice) as u32;
        let k = if limit >= 16 { 16 } else { limit };
        let want_lp = top1_lp(sorted.first().copied(), sorted[..k].iter().copied());
        let (ids_no, lp_no) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), false)
            .unwrap();
        assert_eq!(ids_no, [want_id], "limit={limit} no_lp");
        assert!(lp_no.is_none());
        let (ids_lp, lp) = engine
            .pick_hidden_ext(None, Some(&h_vals), 1, Some(limit), true)
            .unwrap();
        assert_eq!(ids_lp, [want_id], "limit={limit} with_lp");
        let got_lp = lp.unwrap()[0];
        assert!(
            (got_lp - want_lp).abs() < 1e-4,
            "limit={limit}: got={got_lp} want={want_lp}"
        );
    }
}
