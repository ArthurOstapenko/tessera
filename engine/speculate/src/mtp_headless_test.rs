use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp, draft_mtp_batch};
use crate::mtp_headless::{prune_batch_drafts, read_last_ext};
use crate::spec_len::{CostModel, SpecLen};
use crate::speculate::Drafter;
use tessera_engine::testing::{
    host_settings, loopback_links, open_ranked_target, open_target, two_place,
};
use tessera_engine::{PleConfig, PleRowFormat, PleStore, Recipe, Weight};
use tessera_engine_hooks::{TapsBuf, TapsIn};
use tessera_interp::Tensor;
use tessera_models::{mla, mtp};
use tessera_testkit::{Noise, max_abs_diff, weights};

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
