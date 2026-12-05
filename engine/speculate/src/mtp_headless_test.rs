use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp, draft_mtp_batch};
use crate::mtp_headless::{
    draft_batch_headless, mtp_buckets, mtp_row_bucket, prune_batch_drafts, read_last_ext,
};
use crate::spec_len::{CostModel, SpecLen};
use crate::speculate::Drafter;
use tessera_engine::testing::{
    host_settings, loopback_links, open_ranked_target, open_target, ple_table, two_place,
};
use tessera_engine::{PleConfig, PleRowFormat, PleStore, Recipe, Weight};
use tessera_engine_hooks::{Hooks, TapsBuf, TapsIn};
use tessera_interp::Tensor;
use tessera_models::{mla, mtp, qwen4_exp};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn mtp_buckets_step() {
    let got: Vec<_> = [4, 5, 64, 65, 96, 97, 256, 257].map(mtp_row_bucket).into();
    assert_eq!(got, [4, 8, 64, 96, 96, 128, 256, 512]);
    assert_eq!(mtp_buckets(96), [1, 2, 3, 4, 8, 16, 32, 64, 96]);
    assert_eq!(mtp_buckets(100).last(), Some(&96));
}

#[test]
fn prune_favors_confident() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal())
        .with_levels(&[1, 2, 3, 4])
        .with_conf_prior()
        .with_allow_zero();
    let specs = [spec.clone(), spec];
    let mut out = vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]];
    let mut lps = vec![
        vec![-0.01, -0.01, -0.01, -0.01],
        vec![-3.0, -3.0, -3.0, -3.0],
    ];
    prune_batch_drafts(&mut out, &mut lps, &specs, true);
    assert!(out[0].len() > out[1].len());
    assert_eq!(out[0].len(), lps[0].len());
    assert_eq!(out[1].len(), lps[1].len());
}

fn cfg_mla() -> mla::Config {
    let mut c = mla::Config::deepseek_small();
    (
        c.stack.vocab,
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.ffn,
    ) = (128, 2, 24, 64);
    c.index = Some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    c.stack.taps = vec![mtp::tap_layer(&c)];
    c
}

fn ws(ts: &[Tensor]) -> Vec<Weight> {
    ts.iter().cloned().map(Weight::Floats).collect()
}

fn setup(
    cfg: &mla::Config,
    seed: u64,
    tag: &str,
) -> (
    Vec<Tensor>,
    Vec<Tensor>,
    Vec<Tensor>,
    Vec<Tensor>,
    PleConfig,
) {
    let (bg, hg) = (
        mla::stepper::<mla::Moe>(cfg),
        mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true)),
    );
    let (bt, ht) = (
        weights(&bg, &mut Noise(seed)),
        weights(&hg, &mut Noise(seed + 1)),
    );
    let mut ft = vec![bt[0].clone()];
    ft.extend(ht.iter().cloned());
    ft.push(bt.last().unwrap().clone());
    let dir = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("embed.f32");
    let bytes: Vec<u8> = bt[0]
        .floats()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();
    let ple = PleConfig::direct(
        path,
        0,
        PleRowFormat::F32,
        cfg.stack.vocab as usize,
        cfg.stack.hidden as usize,
        64,
    );
    let body = bt[1..].to_vec();
    (bt, body, ft, ht, ple)
}

#[test]
fn mla_draft_parity_tp1() {
    let cfg = cfg_mla();
    let (bg, hg, fg, mg) = (
        mla::stepper::<mla::Moe>(&cfg),
        mla::stepper_host_embed::<mla::Moe>(&cfg),
        mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true)),
        mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true)),
    );
    let (bt, body, ft, ht, ple) = setup(&cfg, 41, "mtp-tp1");
    let s = host_settings();
    let (mut t_full, mut t_host) = (
        open_target(&bg, &bt, 24, &s),
        open_target(&hg, &body, 24, &s),
    );
    t_host.set_ple(PleStore::open(ple).unwrap());
    let mut dr_full = MtpDrafter::open(fg, 24, &Recipe::default(), &s).unwrap();
    let mut dr_head = MtpDrafter::open(mg, 24, &Recipe::default(), &s).unwrap();
    dr_full.load(&ws(&ft)).unwrap();
    dr_head.load(&ws(&ht)).unwrap();
    let toks = [3u32, 9, 4, 11];
    let mut rng = Noise(55);
    let taps: Vec<f32> = (0..toks.len() * cfg.stack.hidden as usize)
        .map(|_| rng.draw() * 0.2)
        .collect();
    let (wf, wh) = (dr_full.wants(), dr_head.wants());
    let fo = dr_full
        .run_taps(&mut t_full, 0, 0, &toks, TapsIn::Host(&taps), wf, true)
        .unwrap();
    let ho = dr_head
        .run_taps(&mut t_host, 0, 0, &toks, TapsIn::Host(&taps), wh, true)
        .unwrap();
    assert!(
        max_abs_diff(
            &dr_head.read_floats(ho[0]).unwrap(),
            &dr_full.read_floats(fo[1]).unwrap()
        ) < 1e-4
    );
    let ft0 = dr_full.ids(fo[0]).unwrap()[0];
    let (ht0, _, _) =
        read_last_ext(&mut t_host, &dr_head, &ho, toks.len(), false, None, false).unwrap();
    assert_eq!(ht0, ft0);
    let (spec, tb) = (SpecLen::fixed(2), TapsBuf::Host(taps));
    let (fd, _) = draft_mtp(
        &mut t_full,
        &mut dr_full,
        &spec,
        1,
        0,
        &toks,
        &tb,
        None,
        4,
        2,
        None,
    )
    .unwrap();
    let (hd, _) = draft_mtp(
        &mut t_host,
        &mut dr_head,
        &spec,
        1,
        0,
        &toks,
        &tb,
        None,
        4,
        2,
        None,
    )
    .unwrap();
    assert_eq!(hd.len(), 2);
    assert_eq!(hd, fd);
}

fn run_tp2_rank(
    cfg: &mla::Config,
    headless: bool,
    taps: Vec<f32>,
    tag: &str,
    links: (
        Box<dyn tessera_engine::comm::Transport>,
        Box<dyn tessera_engine::comm::Transport>,
    ),
) -> (Vec<f32>, Vec<Vec<u32>>) {
    let s = host_settings();
    let (tg, dg) = if headless {
        (
            mla::stepper_host_embed::<mla::Moe>(cfg),
            mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true)),
        )
    } else {
        (
            mla::stepper::<mla::Moe>(cfg),
            mtp::stepper::<mla::Moe>(&mtp::config(cfg, true)),
        )
    };
    let (bt, body, ft, ht, ple) = setup(cfg, 67, tag);
    let (tw, dw) = if headless { (body, ht) } else { (bt, ft) };
    let [ts, ms] = Drafter::share_transport(links.0);
    let mut t = open_ranked_target(tg, 24, &s, two_place(true), (ts, links.1), &ws(&tw));
    if headless {
        t.set_ple(PleStore::open(ple).unwrap());
    }
    let mut d =
        MtpDrafter::open_ranked(dg, 24, (&Recipe::default(), &s), two_place(true), ms).unwrap();
    d.load(&ws(&dw)).unwrap();
    let w = d.wants();
    let o = d
        .run_taps(
            &mut t,
            0,
            0,
            &[2, 6, 1],
            TapsIn::Host(&taps[..3 * d.hidden()]),
            w,
            true,
        )
        .unwrap();
    let hid = d.read_floats(o[usize::from(!headless)]).unwrap();
    let jobs = [
        MtpJob {
            slot: 0,
            old_start: 3,
            new_start: 6,
            tokens: &[1, 7, 2],
            tap_row_off: 0,
        },
        MtpJob {
            slot: 1,
            old_start: 0,
            new_start: 3,
            tokens: &[4, 5, 3],
            tap_row_off: 3,
        },
    ];
    let res = draft_mtp_batch(&mut t, &mut d, &jobs, &TapsBuf::Host(taps), None, 2).unwrap();
    (hid, res)
}

#[test]
fn mla_draft_parity_tp2() {
    let cfg = cfg_mla();
    let mut rng = Noise(83);
    let taps: Vec<f32> = (0..6 * cfg.stack.hidden as usize)
        .map(|_| rng.draw() * 0.2)
        .collect();
    let run_pair = |headless: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (cf, tf) = (cfg.clone(), taps.clone());
        let f = std::thread::spawn(move || {
            run_tp2_rank(&cf, headless, tf, "tp2-f", (Box::new(s1), Box::new(c1)))
        });
        let out = run_tp2_rank(
            &cfg,
            headless,
            taps.clone(),
            "tp2-l",
            (Box::new(s0), Box::new(c0)),
        );
        f.join().unwrap();
        out
    };
    let ((fh, fd), (hh, hd)) = (run_pair(false), run_pair(true));
    assert!(max_abs_diff(&hh, &fh) < 1e-4);
    assert_eq!(hd.len(), 2);
    assert_eq!(hd[0].len(), 2);
    assert_eq!(hd, fd);
}

fn check_qwen4_case(
    tg: &tessera_graph::Graph,
    mg: &tessera_graph::Graph,
    hid_w: usize,
    tap_w: usize,
    use_ple: bool,
) {
    let tw = weights(tg, &mut Noise(101));
    let mw = weights(mg, &mut Noise(103));
    let mut rng = Noise(107);
    let taps_data: Vec<f32> = (0..6 * tap_w).map(|_| rng.draw() * 0.2).collect();
    for settings in runs() {
        let mut target = open_target(tg, &tw, 16, &settings);
        if use_ple {
            target.set_ple(PleStore::open(ple_table().1).unwrap());
        }
        let mut drafter = MtpDrafter::open(mg.clone(), 16, &Recipe::default(), &settings).unwrap();
        drafter.load(&ws(&mw)).unwrap();
        assert_eq!(drafter.tap_width(), tap_w);
        assert_eq!(drafter.hidden(), tap_w);
        assert_eq!(drafter.unembed_width(), hid_w);
        assert_eq!(target.tap_width(), Some(tap_w));

        let wants = drafter.wants();
        let toks = [2u32, 5, 1];
        let outs = drafter
            .run_taps(
                &mut target,
                0,
                0,
                &toks,
                TapsIn::Host(&taps_data[..3 * tap_w]),
                wants,
                true,
            )
            .unwrap();
        assert_eq!(outs.len(), 2);
        let (tok0, _, kept) =
            read_last_ext(&mut target, &drafter, &outs, toks.len(), true, None, false).unwrap();
        let sample_all = drafter.read_floats(outs[0]).unwrap();
        let (direct_ids, _) = target
            .pick_hidden_ext(
                None,
                Some(&sample_all[2 * hid_w..3 * hid_w]),
                1,
                None,
                false,
            )
            .unwrap();
        assert_eq!(tok0, direct_ids[0]);
        let multi_all = drafter.read_floats(outs[1]).unwrap();
        let want_chain = &multi_all[2 * tap_w..3 * tap_w];
        match kept {
            TapsBuf::Host(v) => {
                assert_eq!(v.len(), tap_w);
                assert!(max_abs_diff(&v, want_chain) < 1e-5);
            }
            TapsBuf::Device { slot, addr, rows } => {
                assert_eq!(rows, 1);
                assert_eq!(slot, outs[1]);
                let base = drafter.address(outs[1]).unwrap();
                assert_eq!(addr, base + (2 * tap_w * 4) as u64);
            }
        }

        let tb = TapsBuf::Host(taps_data[..3 * tap_w].to_vec());
        let (d_fix, lp_none) = draft_mtp(
            &mut target,
            &mut drafter,
            &SpecLen::fixed(3),
            1,
            0,
            &toks,
            &tb,
            None,
            3,
            3,
            None,
        )
        .unwrap();
        assert_eq!(d_fix.len(), 3);
        assert!(lp_none.is_none());
        let adapt = SpecLen::adaptive(3, CostModel::mtp());
        let (d_adp, lp_some) = draft_mtp(
            &mut target,
            &mut drafter,
            &adapt,
            1,
            0,
            &toks,
            &tb,
            None,
            3,
            3,
            None,
        )
        .unwrap();
        assert!(d_adp.len() <= 3);
        assert!(lp_some.is_some());

        let jobs = [
            MtpJob {
                slot: 0,
                old_start: 3,
                new_start: 6,
                tokens: &[1, 4, 2],
                tap_row_off: 0,
            },
            MtpJob {
                slot: 1,
                old_start: 3,
                new_start: 6,
                tokens: &[3, 2, 1],
                tap_row_off: 3,
            },
        ];
        let full_tb = TapsBuf::Host(taps_data.clone());
        let batch_out =
            draft_mtp_batch(&mut target, &mut drafter, &jobs, &full_tb, None, 3).unwrap();
        assert_eq!(batch_out.len(), 2);
        assert_eq!(batch_out[0].len(), 3);
        assert_eq!(batch_out[1].len(), 3);
        let specs = [adapt.clone(), adapt];
        let (adp_out, adp_lps) = draft_batch_headless(
            &mut target,
            &mut drafter,
            &jobs,
            &full_tb,
            None,
            3,
            &specs,
            None,
        )
        .unwrap();
        assert_eq!(adp_out.len(), 2);
        assert_eq!(adp_out[0].len(), adp_lps[0].len());
        assert_eq!(adp_out[1].len(), adp_lps[1].len());
    }
}

fn qwen4_tp2_rank(
    cfg: &qwen4_exp::Config,
    taps: Vec<f32>,
    links: (
        Box<dyn tessera_engine::comm::Transport>,
        Box<dyn tessera_engine::comm::Transport>,
    ),
) -> Vec<u32> {
    let s = host_settings();
    let tg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(cfg);
    let mg = qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::mtp_config(cfg));
    let (tw, mw) = (weights(&tg, &mut Noise(131)), weights(&mg, &mut Noise(137)));
    let [ts, ms] = Drafter::share_transport(links.0);
    let mut t = open_ranked_target(tg, 16, &s, two_place(true), (ts, links.1), &ws(&tw));
    let mut d =
        MtpDrafter::open_ranked(mg, 16, (&Recipe::default(), &s), two_place(true), ms).unwrap();
    d.load(&ws(&mw)).unwrap();
    let tb = TapsBuf::Host(taps);
    draft_mtp(
        &mut t,
        &mut d,
        &SpecLen::fixed(3),
        0,
        0,
        &[2, 5, 1],
        &tb,
        None,
        3,
        3,
        None,
    )
    .unwrap()
    .0
}

fn check_qwen4_tp2(cfg: &qwen4_exp::Config) {
    let tap_w = (cfg.hc_count * cfg.stack.hidden) as usize;
    let mut rng = Noise(139);
    let taps: Vec<f32> = (0..3 * tap_w).map(|_| rng.draw() * 0.2).collect();
    let s = host_settings();
    let tg = qwen4_exp::stepper::<qwen4_exp::DenseMlp>(cfg);
    let mg = qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::mtp_config(cfg));
    let (tw, mw) = (weights(&tg, &mut Noise(131)), weights(&mg, &mut Noise(137)));
    let mut t1 = open_target(&tg, &tw, 16, &s);
    let mut d1 = MtpDrafter::open(mg, 16, &Recipe::default(), &s).unwrap();
    d1.load(&ws(&mw)).unwrap();
    let want = draft_mtp(
        &mut t1,
        &mut d1,
        &SpecLen::fixed(3),
        0,
        0,
        &[2, 5, 1],
        &TapsBuf::Host(taps.clone()),
        None,
        3,
        3,
        None,
    )
    .unwrap()
    .0;
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (cf, tf) = (cfg.clone(), taps.clone());
    let f = std::thread::spawn(move || qwen4_tp2_rank(&cf, tf, (Box::new(s1), Box::new(c1))));
    let got = qwen4_tp2_rank(cfg, taps, (Box::new(s0), Box::new(c0)));
    f.join().unwrap();
    assert_eq!(got, want);
}

#[test]
fn qwen4_dual_width_chain() {
    let mut moe_cfg = qwen4_exp::Config::tiny();
    moe_cfg.stack.taps = vec![qwen4_exp::mtp_tap_layer(&moe_cfg)];
    check_qwen4_case(
        &qwen4_exp::stepper::<qwen4_exp::Moe>(&moe_cfg),
        &qwen4_exp::mtp_stepper::<qwen4_exp::Moe>(&qwen4_exp::mtp_config(&moe_cfg)),
        moe_cfg.stack.hidden as usize,
        (moe_cfg.hc_count * moe_cfg.stack.hidden) as usize,
        true,
    );
    let mut dense_cfg = qwen4_exp::Config::dense_tiny();
    dense_cfg.stack.taps = vec![qwen4_exp::mtp_tap_layer(&dense_cfg)];
    check_qwen4_case(
        &qwen4_exp::stepper::<qwen4_exp::DenseMlp>(&dense_cfg),
        &qwen4_exp::mtp_stepper::<qwen4_exp::DenseMlp>(&qwen4_exp::mtp_config(&dense_cfg)),
        dense_cfg.stack.hidden as usize,
        (dense_cfg.hc_count * dense_cfg.stack.hidden) as usize,
        false,
    );
    check_qwen4_tp2(&dense_cfg);
}
