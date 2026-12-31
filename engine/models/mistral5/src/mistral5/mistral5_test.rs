use super::{
    BiasSpace, Config, FLASH_PATTERN, FfnKind, MixerKind, Moe, NANO_PATTERN, READOUT_TAP_BASE,
    RotatedMoe, parse_pattern, program, stepper, stepper_host_embed,
};
use tessera_graph::{Composite, DType, Op, Parts, PathSeg, Placement, Row, Stage, verify};
use tessera_graph_passes::{MoeShard, coalesce_moe_sums, shard_mode};
use tessera_interp::{Store, Tensor as T, run, run_kept, run_parts};
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn parses_layer_patterns() {
    let nano = parse_pattern(NANO_PATTERN, None).unwrap();
    let dense: Vec<usize> = nano
        .iter()
        .filter(|b| b.ffn == FfnKind::Dense)
        .map(|b| b.ffn_sub.unwrap())
        .collect();
    assert_eq!(dense, [1, 3, 69, 71]);
    for (pattern, want) in [
        (NANO_PATTERN, [40, 32, 8, 4, 28]),
        (FLASH_PATTERN, [52, 40, 12, 4, 36]),
    ] {
        let p = parse_pattern(pattern, None).unwrap();
        let mixers = |m: MixerKind| p.iter().filter(|b| b.mixer == m).count();
        let ffns = |f: FfnKind| p.iter().filter(|b| b.ffn == f).count();
        let got = [
            p.len(),
            mixers(MixerKind::Gdp),
            mixers(MixerKind::SparseMqa),
            ffns(FfnKind::Dense),
            ffns(FfnKind::Moe),
        ];
        assert_eq!(got, want);
    }
    assert_eq!(Config::nano(1, 16).sublayers(), 72);
    assert_eq!(Config::flash(1, 16).sublayers(), 92);
}

fn check_forward_step_parity<R: super::Routed>(c: &Config) {
    let fwd = program::<R>(c);
    let stp = stepper::<R>(c);
    verify(&fwd).unwrap();
    verify(&stp).unwrap();
    let ws = weights(&fwd, &mut Noise(7));
    let seqs = c.stack.max_seqs as usize;
    let ctx = 6usize;
    let mut tok_vals = vec![0u32; seqs * ctx];
    let mut pos_vals = vec![0u32; seqs * ctx];
    for s in 0..seqs {
        for t in 0..ctx {
            tok_vals[s * ctx + t] = ((s * 7 + t * 5 + 3) % c.stack.vocab as usize) as u32;
            pos_vals[s * ctx + t] = t as u32;
        }
    }
    let f_out = run(
        &fwd,
        &ws,
        0,
        &[
            T::u32(vec![seqs, ctx], tok_vals.clone()),
            T::u32(vec![seqs, ctx], pos_vals),
        ],
    )
    .unwrap();
    let f_logits = f_out[0].floats().unwrap();
    let vocab = c.stack.vocab as usize;
    let mut store = Store::default();
    let pre = 4usize;
    let mut max_diff = 0.0f32;
    let step_at = |store: &mut Store, range: std::ops::Range<usize>| {
        let len = range.len();
        let mut ts = Vec::with_capacity(seqs * len);
        let mut ps = Vec::with_capacity(seqs * len);
        let mut sl = Vec::with_capacity(seqs * len);
        for s in 0..seqs {
            for t in range.clone() {
                ts.push(tok_vals[s * ctx + t]);
                ps.push(t as u32);
                sl.push(s as u32);
            }
        }
        let n = ts.len();
        run_kept(
            &stp,
            &ws,
            store,
            0,
            &[
                T::u32(vec![n], ts),
                T::u32(vec![n], ps),
                T::u32(vec![n], sl),
            ],
        )
        .unwrap()
    };
    for range in [0..pre, pre..pre + 1, pre + 1..ctx] {
        let len = range.len();
        let outs = step_at(&mut store, range.clone());
        let s_logits = outs[1].floats().unwrap();
        for s in 0..seqs {
            for (k, t) in range.clone().enumerate() {
                let f_row = &f_logits[(s * ctx + t) * vocab..][..vocab];
                let s_row = &s_logits[(s * len + k) * vocab..][..vocab];
                for (&a, &b) in f_row.iter().zip(s_row) {
                    max_diff = max_diff.max((a - b).abs());
                }
            }
        }
    }
    assert!(max_diff < 1e-4, "forward vs step max_diff={max_diff:.3e}");
}

#[test]
fn forward_step_parity() {
    let nano = Config::mistral5_small();
    check_forward_step_parity::<Moe>(&nano);
    check_forward_step_parity::<RotatedMoe>(&nano);
    let mut rows = Config::mistral5_small();
    (rows.blocks.iter_mut()).for_each(|b| b.rows = b.ffn == FfnKind::Moe);
    check_forward_step_parity::<RotatedMoe>(&rows);
    let mut flash = Config::mistral5_small();
    flash.bias_space = BiasSpace::Logit;
    flash.gdp.decay_lower = Some(-20.0);
    check_forward_step_parity::<Moe>(&flash);
}

#[test]
fn host_embed_parity() {
    let mut c = Config::mistral5_small();
    c.stack.taps = vec![1, 4, 5];
    let u = |v: &[u32]| T::u32(vec![v.len()], v.to_vec());
    for [d, g] in [
        [stepper::<Moe>(&c), stepper_host_embed::<Moe>(&c)],
        [
            stepper::<RotatedMoe>(&c),
            stepper_host_embed::<RotatedMoe>(&c),
        ],
    ] {
        assert!(verify(&g).is_ok() && g.weights.len() + 1 == d.weights.len());
        let ws = weights(&d, &mut Noise(11));
        let (mut st, e): ([Store; 2], _) = (Default::default(), ws[0].floats().unwrap());
        let hid = c.stack.hidden as usize;
        for (tok, pos) in [(&[3u32, 17, 5][..], &[0u32, 1, 2][..]), (&[42], &[3])] {
            let (t, p, s) = (u(tok), u(pos), u(&vec![0; tok.len()]));
            let r = tok.iter().flat_map(|&i| &e[i as usize * hid..][..hid]);
            let ple = T::f32(vec![tok.len(), hid], r.copied().collect());
            let od = run_kept(&d, &ws, &mut st[0], 0, &[t.clone(), p.clone(), s.clone()]).unwrap();
            let oh = run_kept(&g, &ws[1..], &mut st[1], 0, &[t, p, s, ple]).unwrap();
            assert!(oh.len() == 3 && oh.iter().zip(&od).all(|(a, b)| a.bytes() == b.bytes()));
        }
    }
}

#[test]
fn shards_tp2_tp4() {
    let mut c = Config::mistral5_small();
    c.stack.ffn = 512;
    let g = program::<Moe>(&c);
    let ws = weights(&g, &mut Noise(19));
    let toks = T::u32(vec![1, 4], vec![1, 4, 2, 7]);
    let pos = T::u32(vec![1, 4], vec![0, 1, 2, 3]);
    let want = run(&g, &ws, 0, &[toks.clone(), pos.clone()]).unwrap();
    let place = |sg: &tessera_graph::Graph, path: &str| {
        sg.weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .unwrap()
            .ty
            .placement
    };
    for ranks in [2usize, 4] {
        let parts = Parts::even(ranks);
        for mode in [MoeShard::Ep, MoeShard::Tp] {
            let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
            verify(&sh.graph).unwrap();
            assert_eq!(place(&sh.graph, "layers.0.gdp.wq"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.0.gdp.wo"), Placement::split(1));
            assert_eq!(place(&sh.graph, "layers.0.gdp.o_norm"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.2.mqa.wq"), Placement::split(0));
            assert_eq!(place(&sh.graph, "layers.2.mqa.wk"), Placement::Replicated);
            assert_eq!(place(&sh.graph, "layers.2.mqa.wo"), Placement::split(1));
            assert_eq!(place(&sh.graph, "layers.0.dense.w1"), Placement::split(0));
            let got = run_parts(&sh.graph, &ws, 0, &[toks.clone(), pos.clone()], &parts).unwrap();
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < 1e-4, "ranks={ranks} mode={mode:?} diff={diff:.3e}");
        }
    }
}

#[test]
fn flash_tp4_coalesce() {
    let g = stepper::<Moe>(&Config::flash(1, 4096));
    let is_live = |gr: &tessera_graph::Graph, id: u32| {
        let nid = tessera_graph::NodeId(id);
        gr.nodes.iter().any(|n| n.args.contains(&nid))
            || gr
                .entries
                .iter()
                .flat_map(|e| &e.outputs)
                .any(|o| o.node == nid)
            || gr
                .regions
                .iter()
                .flat_map(|r| &r.outputs)
                .any(|&o| o == nid)
    };
    let live_moe_ars = |gr: &tessera_graph::Graph| -> Vec<usize> {
        let is_ar = |id: u32| {
            gr.nodes[id as usize].op == Op::Row(Row(vec![Stage::AllReduce])) && is_live(gr, id)
        };
        gr.regions
            .iter()
            .filter(|r| r.kind == Composite::Moe)
            .map(|r| (r.start.0..r.end.0).filter(|&i| is_ar(i)).count())
            .collect()
    };
    for mode in [MoeShard::Tp, MoeShard::Ep] {
        let sh = shard_mode(&g, &Parts::even(4), &|_, _, _, _| true, mode)
            .unwrap()
            .graph
            .wired(DType::F32);
        verify(&sh).unwrap();
        let up = sh
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path).ends_with(".moe.up_proj"))
            .unwrap();
        assert_eq!(up.ty.placement, Placement::split(1), "mode={mode:?}");
        // Merged up_proj + shared leaves only ar_latent live in Moe.
        assert_eq!(live_moe_ars(&sh), vec![1; 36], "mode={mode:?}");
        let coal = coalesce_moe_sums(&sh, 4);
        verify(&coal).unwrap();
        assert_eq!(live_moe_ars(&coal), vec![1; 36], "mode={mode:?}");
    }
}

#[test]
fn tree_verify_graphs() {
    use tessera_graph::{EntryKind, Role, trim};
    let at = |g: &tessera_graph::Graph, role: Role| {
        g.entries
            .iter()
            .position(|e| e.kind == EntryKind::Step && e.inputs.iter().any(|p| p.role == role))
            .unwrap()
    };
    let parts = Parts::even(2);
    let r = READOUT_TAP_BASE;
    for taps in [vec![], vec![1, 4], vec![r, r + 3, r + 7]] {
        for host in [false, true] {
            let mut c = Config::mistral5_small();
            (c.stack.taps, c.tree_verify) = (taps.clone(), true);
            let build = |g: tessera_graph::Graph| {
                verify(&g).unwrap();
                let (tree_at, comp_at) = (at(&g, Role::TreeMeta), at(&g, Role::CompactSrc));
                assert_eq!(at(&g, Role::TreeParents), tree_at);
                assert!(tree_at > 0 && comp_at > tree_at);
                let tr = trim(&trim(&g, 0).unwrap(), tree_at).unwrap();
                for mode in [MoeShard::Tp, MoeShard::Ep] {
                    let sh = shard_mode(&tr, &parts, &|_, _, _, _| true, mode).unwrap();
                    verify(&sh.graph).unwrap();
                }
            };
            if host {
                build(stepper_host_embed::<Moe>(&c));
                build(stepper_host_embed::<RotatedMoe>(&c));
            } else {
                build(stepper::<Moe>(&c));
                build(stepper::<RotatedMoe>(&c));
            }
        }
    }
}

#[test]
fn readout_taps() {
    let (base, r) = (Config::mistral5_small(), |s| READOUT_TAP_BASE + s);
    let (h, mk) = (base.stack.hidden as usize, |t: &[u64]| {
        let mut c = base.clone();
        c.stack.taps = t.to_vec();
        stepper::<Moe>(&c)
    });
    let g_ro = mk(&[r(0), r(1), r(3), r(4), r(7)]);
    let ws = weights(&g_ro, &mut Noise(31));
    let feeds = [vec![3, 17, 5], vec![0, 1, 2], vec![0, 0, 0]].map(|v| T::u32(vec![3], v));
    let go = |g| run_kept(g, &ws, &mut Store::default(), 0, &feeds).unwrap();
    let [o_ro, o_rev, o_pl] = [&g_ro, &mk(&[r(7), r(3), r(0)]), &mk(&[1, 4, 5])].map(go);
    let fl: fn(&T) -> &[f32] = |t| t.floats().unwrap();
    let sl: fn(&[f32], usize, usize) -> &[f32] = |x, k, h| &x[k * h..][..h];
    let eq = |a, b| max_abs_diff(a, b) < 1e-6;
    assert!(base.sublayers() == 7 && eq(fl(&o_ro[1]), fl(&o_pl[1])));
    let (ro, rev, pl) = (fl(&o_ro[2]), fl(&o_rev[2]), fl(&o_pl[2]));
    let (emb, rl, n0) = (fl(&ws[0]), fl(&ws[1]), fl(&ws[4]));
    assert_eq!(PathSeg::dotted(&g_ro.weights[4].path), "layers.0.attn_norm");
    let s0: f32 = rl.iter().map(|v| (1.0 + (-v).exp()).recip()).sum();
    for (row, &tok) in [3usize, 17, 5].iter().enumerate() {
        let (rr, vr, e) = (&ro[row * 5 * h..], &rev[row * 3 * h..], sl(emb, tok, h));
        let rms = (e.iter().map(|&v| v * v).sum::<f32>() * s0 * s0 / h as f32 + base.eps).sqrt();
        let w0: Vec<f32> = e.iter().zip(n0).map(|(&v, &g)| v * s0 * g / rms).collect();
        assert!(max_abs_diff(&rr[..h], &w0) < 1e-5 && eq(sl(rr, 4, h), sl(pl, row * 3 + 2, h)));
        let p = [(0, 4), (1, 2), (2, 0)];
        assert!(p.iter().all(|&(i, j)| eq(sl(vr, i, h), sl(rr, j, h))));
    }
    for s in [r(3), r(7)] {
        let g = mk(&[s]);
        let out = g.entries[0].outputs[2].node;
        assert!(matches!(g.node(out).op, Op::Row(_)));
    }
}
