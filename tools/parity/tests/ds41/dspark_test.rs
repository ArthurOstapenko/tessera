use tessera_graph::{DimName, Graph, Op, Parts, PathSeg, Placement, Stage, verify};
use tessera_graph_passes::MoeShard;
use tessera_interp::{Store, Tensor, run_kept, run_parts};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, Wants, lower, lower_upto};
use tessera_models::dflash_shard;
use tessera_models::ds41::dspark::{Config, stepper, stepper_host_embed};
use tessera_models::ds41::{Config as TargetCfg, Moe, RotatedMoe};
use tessera_parity::{DraftShiftSpec, check_draft_out, check_draft_shift, draft_weights};
use tessera_rules as _;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;

fn placement(g: &Graph, name: &str) -> Placement {
    g.weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == name)
        .unwrap()
        .ty
        .placement
}

fn assert_sharded(g: &Graph, names: &[&str], replicated: bool) {
    for &must in names {
        assert_eq!(
            matches!(placement(g, must), Placement::Replicated),
            replicated,
            "{must}"
        );
    }
}

#[test]
fn dspark_shard_and_parity() {
    let tcfg = TargetCfg::ds41_small();
    let parts = Parts::even(4);
    for shortlist in [0u64, 16u64, 256] {
        let mut cfg = Config::small(&tcfg);
        cfg.markov_shortlist = shortlist;
        let g = stepper::<Moe>(&cfg);
        verify(&g).unwrap();
        verify(&stepper_host_embed::<Moe>(&cfg)).unwrap();
        verify(&stepper::<RotatedMoe>(&cfg)).unwrap();

        let sh = dflash_shard::shard(&g, &parts, &|_, _, _, _| true).unwrap();
        verify(&sh.graph).unwrap();
        assert_sharded(
            &sh.graph,
            &[
                "fc",
                "head",
                "layers.0.attn.wq_b",
                "layers.0.attn.attn_sink",
                "layers.0.attn.wo_a",
                "layers.0.attn.wo_b",
                "layers.0.ffn.gate",
                "layers.0.ffn.shared.gate",
            ],
            false,
        );
        assert_sharded(
            &sh.graph,
            &["markov_head.markov_w2"],
            shortlist > 0 && shortlist < cfg.stack.vocab,
        );

        let ws = draft_weights(&g, &cfg.plain_rope());
        let (blk, tap_w, ctx_len, picks) =
            (cfg.block_size as usize, cfg.tap_width() as usize, 4, 2);
        let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
        let taps_data: Vec<f32> = (0..ctx_len * tap_w)
            .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let n = cfg.noise_token;
        let blk_toks = vec![5u32, n, n, 12, n, n];
        let (blk_pos, blk_slots) = (vec![2u32, 3, 4, 2, 3, 4], vec![0u32, 0, 0, 1, 1, 1]);
        let att_pos = vec![4u32; picks * blk];
        let ins = [
            u(blk_toks.clone()),
            u(blk_pos.clone()),
            u(blk_slots.clone()),
            u(att_pos.clone()),
            Tensor::f32(vec![ctx_len, tap_w], taps_data.clone()),
            u(vec![0, 1, 0, 1, 2, 3, 4, 2, 3, 4]),
            u(vec![0, 0, 1, 1, 0, 0, 0, 1, 1, 1]),
        ];
        let want = run_kept(&g, &ws, &mut Store::default(), 0, &ins).unwrap();
        let got4 = run_parts(&sh.graph, &ws, 0, &ins, &parts).unwrap();
        check_draft_out(&want, &got4, 1e-4, "tp4");

        if shortlist == 16 {
            let ctx_in = [
                Tensor::f32(vec![ctx_len, tap_w], taps_data),
                u(vec![0, 1, 0, 1]),
                u(vec![0, 0, 1, 1]),
            ];
            let q_in = [
                u(blk_toks),
                u(blk_pos.clone()),
                u(blk_slots.clone()),
                u(att_pos),
                u(blk_pos),
                u(blk_slots),
            ];
            for s in runs() {
                let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
                let sizes = [
                    (DimName::Seqs, cfg.stack.max_seqs),
                    (DimName::Context, cfg.stack.max_context),
                    (DimName::Rows, ctx_len as u64),
                    (DimName::Segments, picks as u64),
                    (DimName::Picks, picks as u64),
                ];
                let plan0 = lower(&g, 0, &sizes, &dev).unwrap();
                let load_r = || {
                    let mut r: Box<dyn Run> = open(plan0.clone(), &s).unwrap();
                    for (i, t) in ws.iter().enumerate() {
                        r.load(i as u32, t.view()).unwrap();
                    }
                    r
                };
                let v0: Vec<_> = ins.iter().map(Tensor::view).collect();
                check_draft_out(&want, &load_r().run(&v0).unwrap(), 1e-3, s.backend.name());
                let mut rs = load_r();
                let p2 = lower_upto(&g, 2, Wants::NONE, &sizes, &[], &dev).unwrap();
                rs.replan(&p2).unwrap();
                rs.run(&ctx_in.iter().map(Tensor::view).collect::<Vec<_>>())
                    .unwrap();
                rs.replan(&lower(&g, 1, &sizes, &dev).unwrap()).unwrap();
                let qv: Vec<_> = q_in.iter().map(Tensor::view).collect();
                check_draft_out(&want, &rs.run(&qv).unwrap(), 1e-3, "split");
            }
        }
    }

    // Released 3-layer DS4.1-Flash MTP graph traces and shards to TP=4.
    let fg = stepper_host_embed::<Moe>(&Config::ds41_flash(4, 256));
    verify(&fg).unwrap();
    let fsh = dflash_shard::shard(&fg, &parts, &|_, _, _, _| true).unwrap();
    verify(&fsh.graph).unwrap();
    assert_sharded(
        &fsh.graph,
        &["fc", "head", "layers.2.attn.wo_b", "layers.2.ffn.gate"],
        false,
    );
    assert_sharded(&fsh.graph, &["markov_head.markov_w2"], false);
}

#[test]
fn dspark_shift_parity() {
    let mut cfg = Config::small(&TargetCfg::ds41_small());
    (cfg.stack.ffn, cfg.markov_shortlist, cfg.markov_shift) = (512, 16, true);
    cfg.wide_block_size = Some(5);
    let mut c0 = cfg.clone();
    c0.markov_shift = false;
    let (g0, g1) = (stepper::<Moe>(&c0), stepper::<Moe>(&cfg));
    verify(&g0).unwrap();
    verify(&g1).unwrap();

    let parts = Parts::even(2);
    let sh = dflash_shard::shard_with(&g1, &parts, &|_, _, _, _| true, MoeShard::Tp, 0).unwrap();
    verify(&sh.graph).unwrap();
    assert_eq!(
        placement(&sh.graph, "layers.0.ffn.gate"),
        Placement::split(1)
    );
    assert_eq!(
        placement(&sh.graph, "layers.0.ffn.down"),
        Placement::split(2)
    );
    assert_eq!(
        placement(&sh.graph, "markov_head.w2_bias"),
        Placement::split(0)
    );
    assert_eq!(
        placement(&sh.graph, "markov_head.w2_bias_rep"),
        Placement::Replicated
    );
    assert!(sh.graph.nodes.iter().any(
        |n| matches!(&n.op, Op::Row(r) if r.0 == [Stage::AllGather]) && n.ty.shape.0.len() == 3
    ));
    let spec = DraftShiftSpec {
        vocab: cfg.stack.vocab as usize,
        tap_width: cfg.tap_width() as usize,
        noise_token: cfg.noise_token,
        rope: cfg.plain_rope(),
    };
    check_draft_shift(&spec, &g0, &g1, &sh.graph, &parts);
}
