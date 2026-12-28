use tessera_engine::testing::{
    answer, collect_ids, float_weights, host_settings, open_engine, req, toy_decoder,
};
use tessera_engine::{Batch, Fair, Recipe, Request, qwen35};
use tessera_models::decoder::{Config as DecConfig, stepper as dec_stepper};
use tessera_models::dflash::{self, TargetSpec};
use tessera_models::hy4::{self, PlainLatent, dfly};
use tessera_models::keys::{Keys, Offered};
use tessera_models::shared::Swiglu;
use tessera_models::{mla, mtp};
use tessera_parity_cases::{
    check_dflash_live, check_dfly_live, check_dual_live, check_mtp_live, check_mtp_recurrent,
    check_mtp_visual, check_visual_live, live_sequences,
};
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Norm;

#[test]
fn dense_matches_fresh() {
    let (g, w) = toy_decoder(2, 48, 31);
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 32);
}

#[test]
fn recurrent_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context) = (2, 48);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(43));
    live_sequences(&|r| open_engine(&g, &w, 48, r, &host_settings()), 64);
}

#[test]
fn sliding_window_resets() {
    let mut c = tessera_models::gemma4::small();
    (c.stack.max_seqs, c.stack.max_context, c.window) = (2, 32, 4);
    let mut g = tessera_models::gemma4::stepper::<tessera_trace::Linear>(&c);
    for d in &mut g.dims {
        if d.name == tessera_graph::DimName::Rows {
            d.size = tessera_graph::Size::Bounded(4);
        }
    }
    let slack = tessera_lower::sliding_ring_slack_with(&g, &Default::default());
    assert_eq!(slack, 4);
    let w = weights(&g, &mut Noise(47));
    let open = || open_engine(&g, &w, 32, &Recipe::default(), &host_settings());
    let (mut e, mut f) = (open(), open());
    let (mut b, mut bf) = (
        Batch::new(&mut e, Box::new(Fair)),
        Batch::new(&mut f, Box::new(Fair)),
    );
    let (id, fid) = (b.live_open().unwrap(), bf.live_open().unwrap());
    let first: [u32; 8] = [1, 3, 5, 2, 7, 4, 9, 6];
    let next: [u32; 5] = [11, 8, 4, 2, 1];
    b.live_set(id, &first[..2]).unwrap();
    let mark = b.live_mark(id).unwrap();
    b.live_set(id, &first).unwrap();
    // Non-zero rewind past the sliding window still fails.
    let err = b.live_rewind(id, mark).unwrap_err().to_string();
    assert!(err.contains("sliding window"), "{err}");
    // Cutting back to that mark feeds every row again.
    assert_eq!(b.live_set(id, &first[..3]).unwrap(), 0);
    // Disjoint prefix forces full reset and matches fresh engine.
    assert_eq!(b.live_set(id, &next).unwrap(), 0);
    bf.live_set(fid, &next).unwrap();
    let ids: Vec<u32> = (0..c.stack.vocab as u32).collect();
    let (got, want) = (
        b.live_peek(id, &ids).unwrap(),
        bf.live_peek(fid, &ids).unwrap(),
    );
    assert!(max_abs_diff(&got, &want) < 1e-5);
    // Resetting peak lets a subsequent small rewind succeed.
    b.live_set(id, &next[..3]).unwrap();
    let m2 = b.live_mark(id).unwrap();
    b.live_set(id, &next).unwrap();
    b.live_rewind(id, m2).unwrap();
    assert_eq!(b.live_tokens(id).unwrap(), &next[..3]);
}

#[test]
fn visual_live_matches_fresh() {
    let mut c = qwen35::small();
    (c.stack.max_seqs, c.stack.max_context, c.multimodal) = (2, 48, true);
    let (h, vocab) = (c.stack.hidden as usize, c.stack.vocab as u32);
    let g = qwen35::stepper(&c);
    let w = weights(&g, &mut Noise(53));
    let mut recipe = Recipe::default();
    recipe.shape.parse("kv:snap_floor_mib=0").unwrap();
    let open = || open_engine(&g, &w, 48, &recipe, &host_settings());
    let mut e = open();
    let mut b = Batch::new(&mut e, Box::new(Fair));
    b.reuse();
    check_visual_live(&mut b, |b| b.step().unwrap(), &open, h, vocab, 2);
    let p_a = [1, 3, 9, 9, 4, 5];
    let mut plain_e = open();
    let plain_want = collect_ids(&answer(
        &mut Batch::new(&mut plain_e, Box::new(Fair)),
        req(&p_a, 2),
    ));
    assert_eq!(
        collect_ids(&answer(
            &mut b,
            Request {
                visual: None,
                ..req(&p_a, 2)
            }
        )),
        plain_want
    );
}

fn mla_toy(slots: u64, ctx: u64) -> mla::Config {
    let mut c = mla::Config::deepseek_small();
    (c.stack.max_seqs, c.stack.max_context) = (slots, ctx);
    c
}

fn spec_of(v: u64, h: u64, l: u64) -> TargetSpec {
    TargetSpec {
        vocab: v,
        hidden: h,
        layers: l,
        tied: false,
    }
}

#[test]
fn mtp_dense_live() {
    for slots in [2u64, 1] {
        let mut c = mla_toy(slots, 48);
        c.stack.taps = vec![mtp::tap_layer(&c)];
        let (tg, mg) = (
            mla::stepper::<mla::Moe>(&c),
            mtp::stepper::<mla::Moe>(&mtp::config(&c, false)),
        );
        let (tw, mw) = (weights(&tg, &mut Noise(61)), float_weights(&mg, 67));
        check_mtp_live(&tg, &mg, &tw, &mw, slots, c.stack.vocab as u32);
    }
}

#[test]
fn mtp_recurrent_live() {
    check_mtp_recurrent();
}

#[test]
fn mtp_visual_live() {
    check_mtp_visual();
}

#[test]
fn dflash_live() {
    for (slots, window) in [(2u64, None), (1, None), (2, Some(8))] {
        let mut c = DecConfig::toy(slots, 48);
        (c.tied, c.stack.taps) = (false, vec![1, 2]);
        let spec = spec_of(c.stack.vocab, c.stack.hidden, c.stack.layers);
        let mut dc = dflash::Config::toy(&spec, 4, 0, slots, 48);
        dc.sliding_window = window;
        let (tg, dg) = (
            dec_stepper::<Norm, Swiglu>(&c),
            dflash::stepper::<Norm>(&dc),
        );
        let (tw, dw) = (weights(&tg, &mut Noise(89)), float_weights(&dg, 97));
        let one = slots == 1 || window.is_some();
        check_dflash_live(&tg, &dg, &tw, &dw, slots, c.stack.vocab as u32, one);
    }
}

#[test]
fn dual_live() {
    for slots in [2u64, 1] {
        let mut c = mla_toy(slots, 48);
        let dc = dflash::Config::toy(
            &spec_of(c.stack.vocab, c.stack.hidden, c.stack.layers),
            4,
            0,
            slots,
            48,
        );
        c.stack.taps = dc
            .tap_layers()
            .into_iter()
            .chain([mtp::tap_layer(&c)])
            .collect();
        let (tg, dg) = (mla::stepper::<mla::Moe>(&c), dflash::stepper::<()>(&dc));
        let mg = mtp::stepper::<mla::Moe>(&mtp::config(&c, false));
        let w = (
            weights(&tg, &mut Noise(101)),
            float_weights(&dg, 103),
            float_weights(&mg, 107),
        );
        check_dual_live(
            (&tg, &dg, &mg),
            (&w.0, &w.1, &w.2),
            slots,
            c.stack.vocab as u32,
        );
    }
}

#[test]
fn dfly_live() {
    for slots in [2u64, 1] {
        let mut cfg = hy4::Config::hy4_small();
        (cfg.stack.max_seqs, cfg.stack.max_context) = (slots, 48);
        let offer = [Offered::value(
            "dfly",
            serde_json::json!({
                "dfly_num_hidden_layers": 1,
                "dfly_target_kv_layers": [1],
                "dfly_intermediate_size": 48,
                "dfly_mask_token_id": cfg.stack.vocab - 1,
            }),
        )];
        let dcfg = dfly::DflyConfig::read(&mut Keys::new(&offer), &cfg, 3).unwrap();
        cfg.stack.taps = dcfg.target_taps(cfg.stack.layers);
        let (tg, dg) = (hy4::stepper::<PlainLatent>(&cfg), dfly::stepper(&dcfg));
        let (tw, dw) = (weights(&tg, &mut Noise(109)), float_weights(&dg, 113));
        check_dfly_live(
            &tg,
            &dg,
            &tw,
            &dw,
            dcfg.mask_token,
            slots,
            cfg.stack.vocab as u32,
        );
    }
}
