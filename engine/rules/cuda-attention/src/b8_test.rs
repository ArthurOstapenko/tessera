use super::{attend_test::*, indexer_topk::check_indexer_topk, stage_test::sparse_mla, *};
use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, NodeId, Op, Role, Select, TensorType, View};
use tessera_lower::form::{BF16_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Device, Pins};
use tessera_rule_cases::testing::{assert_cos, cuda::cuda_settings, tuned};

fn t3(b: DimExpr, w: DimExpr, dt: DType) -> TensorType {
    TensorType::new(vec![Rows.into(), b, w], dt)
}

fn kept_ty(dt: DType) -> TensorType {
    TensorType::new(
        vec![Seqs.into(), Context.into(), KvHeads.into(), HeadDim.into()],
        dt,
    )
}

fn sl2(start: u64, len: u64) -> Op {
    Op::View(View::Slice {
        axis: 2,
        start: start.into(),
        len: len.into(),
    })
}

fn indexer_topk_graph(rows_max: u64, ctx: u64, k: u64) -> Graph {
    let mut g = indexer_graph();
    (g.dims[1], g.dims[2]) = (Dim::bounded(Rows, rows_max), Dim::bounded(Context, ctx));
    let causal = g.entries[0].outputs[0].node;
    let out_ty = TensorType::new(vec![Rows.into(), k.into()], DType::U32);
    let op = Op::Select(Select::TopK { k: k.into() });
    g.entries[0].outputs[0].node = push_node(&mut g, op, vec![causal], out_ty);
    g
}

#[test]
fn indexer_dynamic_swap_streaming() {
    let (g_idx, mut g_big) = (indexer_graph(), indexer_graph());
    g_big.dims[1] = Dim::bounded(Rows, 64);
    let dev = kept_dev(FP8_FORM);
    // Direct output keeps tail, row_blocks >= 4 swaps grid.
    let txt_big = draft_text(&draft_out(&ring_tree(&g_big, &dev, 64), check_indexer)[0]);
    assert!(txt_big.contains("#define IDX_SWAP_GRID 1"));
    assert!(!txt_big.contains("#define IDX_SKIP_TAIL 1"));
    let d_sm = draft_out(&ring_tree(&g_idx, &dev, 4), check_indexer);
    assert!(!draft_text(&d_sm[0]).contains("#define IDX_SWAP_GRID 1"));

    // Runtime Context enables IDX_SKIP_TAIL and streaming topk.
    let g_tk = indexer_topk_graph(64, 4096, 2048);
    let sm121 = arch_dev("sm_121", FP8_FORM);
    let rt_tree = |r: u64| sized_tree(&g_tk, &sm121, r, 4096, &[Context]);
    let t_tk4 = rt_tree(4);
    let causal_t = t_tk4.node(t_tk4.outputs[0].0).args[0];
    let d_idx4 = check_indexer(&t_tk4, causal_t).unwrap().unwrap();
    assert!(draft_text(&d_idx4[0]).contains("#define IDX_SKIP_TAIL 1"));
    assert!(check_indexer_topk(&t_tk4, t_tk4.outputs[0].0).is_none());

    let t_tk32 = rt_tree(32);
    let out32 = t_tk32.outputs[0].0;
    let d_st = check_indexer_topk(&t_tk32, out32).unwrap().unwrap();
    assert_eq!(d_st.len(), 1);
    assert_eq!(d_st[0].kernel.source().entry(), "tessera_indexer_topk_mx8");
    assert!(d_st[0].kernel.needs().mxfp8_tile);
    assert_eq!(d_st[0].scratch, 32 * 4 * 2048);

    // fast_indexer:fp8_q=0 disables MXFP8 Q requant in streaming topk.
    let mut t_no_fp8 = rt_tree(32);
    t_no_fp8.knobs.parse("fast_indexer:fp8_q=0").unwrap();
    assert!(check_indexer_topk(&t_no_fp8, t_no_fp8.outputs[0].0).is_none());
    let c32 = t_no_fp8.node(t_no_fp8.outputs[0].0).args[0];
    let d_bf = check_indexer(&t_no_fp8, c32).unwrap().unwrap();
    assert_eq!(d_bf[0].kernel.source().entry(), "tessera_indexer_qt_fp8");
}

fn idxtk_key(v: f32) -> u32 {
    let (b, mag) = (v.to_bits(), v.to_bits() & 0x7fff_ffff);
    match (mag > 0x7f80_0000 || b == 0xff80_0000, mag == 0, b >> 31) {
        (true, _, _) => 0,
        (_, true, _) => 0x8000_0000,
        (_, _, 1) => !b,
        _ => b ^ 0x8000_0000,
    }
}

fn idxtk_pack(ord: u32, idx: u32) -> u64 {
    ((ord as u64) << 32) | ((!idx) as u64)
}

fn idxtk_ref(scores: &[f32], my_to: usize, k: usize, whole: u32) -> Vec<u32> {
    let mut all: Vec<u64> = scores[..my_to]
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| match idxtk_key(s) {
            0 => None,
            o => Some(idxtk_pack(o, i as u32)),
        })
        .collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    (0..k)
        .map(|i| all.get(i).map_or(whole, |&v| !(v as u32)))
        .collect()
}

fn prep_kv(g: &mut Graph, src: NodeId, nw: NodeId, eps: f32) -> NodeId {
    let (f, kvh) = (DType::F32, DimExpr::from(KvHeads));
    let kn_ty = t3(kvh.clone(), 512u64.into(), f);
    let kn = push_node(g, sl2(0, 512), vec![src], kn_ty.clone());
    let rms = Op::Row(tessera_graph::Row(vec![tessera_graph::Stage::RmsNorm {
        eps,
    }]));
    let kn = push_node(g, rms, vec![kn, nw], kn_ty);
    let kr = push_node(g, sl2(512, 64), vec![src], t3(kvh, 64u64.into(), f));
    push_node(
        g,
        Op::View(View::Concat),
        vec![kn, kr],
        f32_ty(&[Rows, KvHeads, HeadDim]),
    )
}

#[test]
fn mla_int4_split_slice() {
    // TP=4 Kimi 24h int4 picks 512-thread lossless kernel.
    let mut g24 = ring_graph(24, 1, MLA_WIDTH as u64, true);
    slice_latent(&mut g24);
    let d24 = draft_out(&ring_tree(&g24, &kept_dev(INT4_FORM), 1), check_mla);
    let k24 = &d24[0].kernel;
    assert_eq!(k24.source().entry(), "tessera_mla_attend_32_512_int4");
    let n = k24.needs();
    assert_eq!(
        (n.group_threads, n.group_bytes, n.mxfp8_tile),
        (512, 48_144, false)
    );

    // Unwrap aligned q_pe slice and retain unaligned start or width.
    let check_slice = |pw: u64, start: u64, expect_peel: bool| {
        let mut g = base_graph(4, 24, 1, MLA_WIDTH as u64);
        let (bf, h) = (DType::Bf16, DimExpr::from(Heads));
        let (q_cat_ty, kv_ty) = (
            t3(h.clone(), HeadDim.into(), bf),
            t3(KvHeads.into(), HeadDim.into(), bf),
        );
        let kty = kept_ty(bf);
        let ids = TensorType::new([Rows], DType::U32);
        let ins = add_inputs(
            &mut g,
            &[
                (Role::Tokens, t3(h.clone(), 512u64.into(), bf)),
                (Role::Tokens, t3(h.clone(), pw.into(), bf)),
                (Role::Tokens, kv_ty),
                (Role::Slots, ids.clone()),
                (Role::Positions, ids),
            ],
        );
        let q_pe = push_node(
            &mut g,
            sl2(start, 64),
            vec![ins[1]],
            t3(h, 64u64.into(), bf),
        );
        let q_cat = push_node(
            &mut g,
            Op::View(View::Concat),
            vec![ins[0], q_pe],
            q_cat_ty.clone(),
        );
        g.kept.push(kty.clone());
        let k = push_node(&mut g, Op::Append(0), vec![ins[2], ins[3], ins[4]], kty);
        let att_in = vec![q_cat, k, k, ins[3], ins[4]];
        let out = push_node(&mut g, Op::Attend(mla_att(false)), att_in, q_cat_ty);
        set_out(&mut g, out);
        slice_latent(&mut g);
        let p = Pins::default()
            .kept(INT4_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let d = draft_out(&ring_tree(&g, &Device::default().pinned(p), 4), check_mla);
        let want_n = if expect_peel { ins[1] } else { q_pe };
        assert_eq!(d[0].reads.last(), Some(&Read::Node(T(want_n.0))));
        let args = &draft_step(&d[0]).launches()[0].args;
        let (rw, roff) = if expect_peel {
            (pw as usize, start as usize)
        } else {
            (64, 0)
        };
        let want = [24 * 512, 512, 24 * rw, rw, roff].map(Arg::count);
        // [q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off]
        assert_eq!(&args[args.len() - 5..], &want);
    };
    let cases = [
        (192, 128, true),
        (192, 1, false),
        (192, 2, false),
        (193, 0, false),
    ];
    for (pw, start, peel) in cases {
        check_slice(pw, start, peel);
    }
}

#[test]
fn indexer_topk_cuda_parity() {
    use tessera_interp::{Store, Tensor, run_kept};
    use tessera_lower::lower;
    use tessera_run::open;
    let Some(set) = cuda_settings() else {
        return;
    };
    let (rows, ctx, k) = (32usize, 512usize, 64usize);
    let g = indexer_topk_graph(64, ctx as u64, k as u64);
    let mut gi = indexer_graph();
    (gi.dims[1], gi.dims[2]) = (Dim::bounded(Rows, 64), Dim::bounded(Context, ctx as u64));
    let sz = [(Rows, rows as u64), (Seqs, 2), (Context, ctx as u64)];
    let p0 = lower(&gi, 0, &sz, &Device::guess(&set)).unwrap();
    let plat = open(p0, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::default().kept(FP8_FORM));
    let (fp, up) = (
        lower(&g, 0, &sz, &dev).unwrap(),
        lower(&gi, 0, &sz, &dev).unwrap(),
    );
    assert!(fp.steps.iter().any(|s| s.rule == "fast_indexer_topk"));
    assert!(up.steps.iter().any(|s| s.rule == "fast_indexer"));
    let mut rng = tessera_testkit::Noise(0xB8_1D70);
    let mut mk = |sh: Vec<usize>, pos: bool| {
        let mut draw = || {
            if pos {
                rng.draw().abs() + 0.1
            } else {
                rng.draw() * 0.5
            }
        };
        let data = (0..sh.iter().product()).map(|_| draw()).collect();
        Tensor::f32(sh, data)
    };
    let q = mk(vec![rows, 32, 128], false);
    let kv = mk(vec![rows, 128], false);
    let w = mk(vec![rows, 1, 32], true);
    let (mut fe, mut ue) = (open(fp, &set).unwrap(), open(up, &set).unwrap());
    // Ten 32-row steps exercise stage flushes past 256.
    for step in 0..10u32 {
        let sl = Tensor::u32(vec![rows], vec![0u32; rows]);
        let pos_v: Vec<u32> = (0..rows).map(|r| step * 32 + r as u32).collect();
        let ps = Tensor::u32(vec![rows], pos_v);
        let vs = [q.view(), kv.view(), w.view(), sl.view(), ps.view()];
        let (fg, ug) = (fe.run(&vs).unwrap(), ue.run(&vs).unwrap());
        let (got, scores) = (fg[0].indices().unwrap(), ug[0].floats().unwrap());
        let want: Vec<usize> = (0..rows)
            .flat_map(|r| idxtk_ref(&scores[r * ctx..(r + 1) * ctx], ctx, k, ctx as u32))
            .map(|v| v as usize)
            .collect();
        assert_eq!(got, want, "step={step}");
    }
    // Live GB10 parity for 32-head INT4 MLA (tessera_mla_attend_32_512_int4).
    let mut g24 = base_graph(2, 24, 1, MLA_WIDTH as u64);
    let (q_ty, kv_ty) = (
        f32_ty(&[Rows, Heads, HeadDim]),
        f32_ty(&[Rows, KvHeads, HeadDim]),
    );
    let (kty, ids) = (kept_ty(DType::F32), TensorType::new([Rows], DType::U32));
    let ports = [
        (Role::Tokens, q_ty.clone()),
        (Role::Tokens, kv_ty),
        (Role::Slots, ids.clone()),
        (Role::Positions, ids),
    ];
    let ins = add_inputs(&mut g24, &ports);
    let wt_ty = TensorType::new(vec![512u64.into()], DType::F32);
    g24.weights.push(tessera_graph::Weight {
        path: vec![],
        ty: wt_ty.clone(),
    });
    let nw_node = push_node(&mut g24, Op::Weight(0), vec![], wt_ty);
    let kc = prep_kv(&mut g24, ins[1], nw_node, 1e-6);
    g24.kept.push(kty.clone());
    let k_app = push_node(&mut g24, Op::Append(0), vec![kc, ins[2], ins[3]], kty);
    let out = push_node(
        &mut g24,
        Op::Attend(mla_att(false)),
        vec![ins[0], k_app, k_app, ins[2], ins[3]],
        q_ty,
    );
    set_out(&mut g24, out);
    slice_latent(&mut g24);
    let mdev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(INT4_FORM));
    let mp = lower(&g24, 0, &[(Rows, 1u64), (Seqs, 2), (Context, 512)], &mdev).unwrap();
    let has32 = mp
        .steps
        .iter()
        .any(|s| s.kernel.source().entry() == "tessera_mla_attend_32_512_int4");
    assert!(has32);
    let (mut me, wt, mut store) = (
        open(mp, &set).unwrap(),
        Tensor::f32(vec![512], vec![1.0; 512]),
        Store::default(),
    );
    me.load_weight(0, &tessera_lower::Weight::Floats(wt.clone()))
        .unwrap();
    for pos in 0..48u32 {
        let (mq, mkv) = (
            mk(vec![1, 24, MLA_WIDTH], false),
            mk(vec![1, 1, MLA_WIDTH], false),
        );
        let (sl, ps) = (
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![pos]),
        );
        let mg = me
            .run(&[mq.view(), mkv.view(), sl.view(), ps.view()])
            .unwrap();
        let mw = run_kept(
            &g24,
            std::slice::from_ref(&wt),
            &mut store,
            0,
            &[mq, mkv, sl, ps],
        )
        .unwrap();
        if pos == 47 {
            assert_cos(
                mg[0].floats().unwrap(),
                mw[0].floats().unwrap(),
                0.99,
                "mla32 int4",
            );
        }
    }
}

#[test]
fn dual_mla_parity() {
    use tessera_graph::DualAttend;
    use tessera_interp::{Store, Tensor, run_kept};
    use tessera_lower::lower;
    use tessera_run::open;

    let mut g = base_graph(8, 16, 1, MLA_WIDTH as u64);
    g.dims[2] = Dim::bounded(Context, 128);
    let (q_ty, k_ty, kty) = (
        f32_ty(&[Rows, Heads, HeadDim]),
        f32_ty(&[Rows, KvHeads, HeadDim]),
        kept_ty(DType::F32),
    );
    g.kept.extend([kty.clone(), kty.clone()]);
    let nw_ty = TensorType::new(vec![(MLA_LATENT as u64).into()], DType::F32);
    let nw = push_node(&mut g, Op::Weight(0), vec![], nw_ty.clone());
    g.weights.push(tessera_graph::Weight {
        path: vec![tessera_graph::PathSeg::Field("kn".into())],
        ty: nw_ty,
    });
    let ids = TensorType::new([Rows], DType::U32);
    let ins = add_inputs(
        &mut g,
        &[
            (Role::Tokens, q_ty.clone()),
            (Role::Tokens, k_ty.clone()),
            (Role::Tokens, k_ty),
            (
                Role::Tokens,
                TensorType::new(vec![Rows.into(), 32u64.into()], DType::U32),
            ),
            (Role::Slots, ids.clone()),
            (Role::Positions, ids),
        ],
    );
    let (k1_c, k0_c) = (
        prep_kv(&mut g, ins[1], nw, 1e-5),
        prep_kv(&mut g, ins[2], nw, 1e-5),
    );
    let swa = push_node(
        &mut g,
        Op::Append(0),
        vec![k1_c, ins[4], ins[5]],
        kty.clone(),
    );
    let comp = push_node(&mut g, Op::Append(1), vec![k0_c, ins[4], ins[5]], kty);
    let da = push_node(
        &mut g,
        Op::DualAttend(DualAttend {
            window: 16,
            ratio: 1,
            scale: 1.0 / (MLA_WIDTH as f32).sqrt(),
            topk: 32,
            ragged: true,
            no_sinks: true,
        }),
        vec![ins[0], swa, comp, ins[3], ins[4], ins[5]],
        q_ty,
    );
    set_out(&mut g, da);
    slice_latent(&mut g);
    let sz = [(Rows, 1), (Seqs, 2), (Context, 128)];
    let mut sim_plat = gb10_plat();
    sim_plat.row.get_or_insert_with(Default::default).fp16_tile = Some([16, 8, 16]);
    for kv in [FP8_FORM, INT4_FORM, BF16_FORM] {
        let mut dev = Device::default()
            .on(sim_plat.clone())
            .pinned(Pins::default().kept(kv).activations(BF16_FORM));
        dev.knobs.parse("fast_dual_mla:splits=4").unwrap();
        let plan = lower(&g, 0, &sz, &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.rule == "fast_dual_mla" && s.kernel.name() == "fast_mla_reduce"),
            "kv={}",
            kv.name()
        );
    }
    let Some(set) = cuda_settings() else {
        return;
    };
    let probe_dev = Device::guess(&set).pinned(Pins::default().kept(BF16_FORM));
    let plat = open(lower(&g, 0, &sz, &probe_dev).unwrap(), &set)
        .unwrap()
        .platform();
    for (kv, min_cos) in [
        (BF16_FORM, 0.9999f32),
        (FP8_FORM, 0.995),
        (INT4_FORM, 0.985),
    ] {
        for splits in [1usize, 4] {
            let mut dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::default().kept(kv).activations(BF16_FORM));
            dev.knobs
                .parse(&format!("fast_dual_mla:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &sz, &dev).unwrap();
            assert!(plan.steps.iter().any(|s| s.rule == "fast_dual_mla"));
            let mut exe = open(plan, &set).unwrap();
            let wt = Tensor::f32(vec![512], vec![1.0; 512]);
            exe.load_weight(0, &tessera_lower::Weight::Floats(wt.clone()))
                .unwrap();
            let (mut store, mut rng) = (Store::default(), tessera_testkit::Noise(0xDA54));
            for pos in 0..48u32 {
                let mut draw = |n: usize| (0..n).map(|_| rng.draw() * 0.4).collect::<Vec<f32>>();
                let q = Tensor::f32(vec![1, 16, MLA_WIDTH], draw(16 * MLA_WIDTH));
                let k1 = Tensor::f32(vec![1, 1, MLA_WIDTH], draw(MLA_WIDTH));
                let k0 = Tensor::f32(vec![1, 1, MLA_WIDTH], draw(MLA_WIDTH));
                let idv = (0..32u32)
                    .map(|j| if j <= pos { (pos - j) % (pos + 1) } else { 999 })
                    .collect();
                let (ids, sl, ps) = (
                    Tensor::u32(vec![1, 32], idv),
                    Tensor::u32(vec![1], vec![0]),
                    Tensor::u32(vec![1], vec![pos]),
                );
                let got = exe
                    .run(&[
                        q.view(),
                        k1.view(),
                        k0.view(),
                        ids.view(),
                        sl.view(),
                        ps.view(),
                    ])
                    .unwrap();
                let want = run_kept(
                    &g,
                    std::slice::from_ref(&wt),
                    &mut store,
                    0,
                    &[q, k1, k0, ids, sl, ps],
                )
                .unwrap();
                if pos == 47 {
                    let lbl = format!("kv={} splits={splits}", kv.name());
                    assert_cos(
                        got[0].floats().unwrap(),
                        want[0].floats().unwrap(),
                        min_cos,
                        &lbl,
                    );
                }
            }
        }
    }
}

#[test]
fn mla32_pipe_plan() {
    let mut gs = [ring_graph(32, 1, 576, true), sparse_mla(32, 2048)];
    for g in &mut gs {
        g.dims[1] = Dim::bounded(Rows, 4096);
        slice_latent(g);
    }
    let d = kept_dev(INT4_FORM).on(tessera_lower::Platform::preset("cuda", "sm_121").unwrap());
    let run = |g: &Graph, dv: &Device, r| draft_out(&sized_tree(g, dv, r, 4096, &[]), check_mla);
    assert!(d.knobs.clone().parse("fast_mla_attend:i4_pipe=2").is_err());
    let sp0 = "fast_mla_attend:i4_sparse_256=0";
    let bad_sp = d.knobs.clone().parse("fast_mla_attend:i4_sparse_256=2");
    assert!(bad_sp.is_err());
    let dp_sparse = tuned(&d, &[sp0]);
    for (fl, r) in (0..2).flat_map(|f| [1, 16, 128, 2048, 4096].map(move |r| (f, r))) {
        let ds = run(&gs[fl], if fl == 1 { &dp_sparse } else { &d }, r);
        let (k, t) = (&ds[0].kernel, draft_text(&ds[0]));
        let (n, a) = (k.needs(), &draft_step(&ds[0]).launches()[0].args);
        assert!(k.source().entry() == MLA_32_I4_ENTRY && n.group_threads == 512);
        assert!(n.group_bytes == 0 && n.dynamic_shared == MLA32_PIPE_SMEM && !n.mxfp8_tile);
        assert!(n.fits(&d.platform) && t.contains("MLA32_PIPE 1") && t.contains("ATTN_CP_CA 1"));
        assert!(!t.contains("FP8_Q") && ds.len() == usize::from(r < 128) + 1);
        assert!(a[13] == Arg::count(fl) && (fl == 0 || a[12] == Arg::count(2048)));
        if fl == 1 {
            // Default sm_121 sparse DSA selects 256t c2 static-SMEM kernel.
            let ds2 = run(&gs[1], &d, r);
            let (k2, n2) = (&ds2[0].kernel, ds2[0].kernel.needs());
            assert!(k2.source().entry() == MLA_32_I4_ENTRY && n2.group_threads == 256);
            assert!(n2.group_bytes == MLA32_256_SMEM && n2.dynamic_shared == 0 && !n2.mxfp8_tile);
            assert!(n2.fits(&d.platform) && draft_text(&ds2[0]).contains("MLA32_256 1"));
        }
    }
    let no_d = tuned(&d, &["fast_mla_attend:i4_pipe=0", sp0]);
    let mb_d = tuned(&dp_sparse, &["fast_mla_attend:min_blocks=2"]);
    let (no, mb) = (run(&gs[1], &no_d, 2048), run(&gs[1], &mb_d, 16));
    assert!(!draft_text(&no[0]).contains("PIPE 1") && draft_text(&mb[0]).contains("MIN_BLOCKS 2"));
    assert!(run(&gs[1], &dp_sparse, 2048)[0].kernel.load_key() != no[0].kernel.load_key());
    let d120 = arch_dev("sm_120", INT4_FORM);
    let d120_sp = tuned(&d120, &["fast_mla_attend:i4_sparse_256=1"]);
    assert!(draft_text(&run(&gs[0], &d120, 64)[0]).contains("MLA32_PIPE"));
    assert!(draft_text(&run(&gs[1], &d120, 64)[0]).contains("MLA32_PIPE"));
    assert!(draft_text(&run(&gs[1], &d120_sp, 64)[0]).contains("MLA32_256 1"));
    let mut nd = gb10_plat();
    nd.row.get_or_insert_with(Default::default).fp16_tile = Some([16, 8, 16]);
    let tf = sized_tree(&gs[0], &kept_dev(INT4_FORM).on(nd.clone()), 16, 4096, &[]);
    let fb = draft_out(&tf, check_mla_fallback)[0].kernel.needs();
    assert!(!draft_out(&tf, check_mla)[0].kernel.needs().fits(&nd) && fb.fits(&nd));
    assert!(no[0].kernel.needs().group_bytes == 48_144 && fb.group_bytes == 48_144);
    assert!(no[0].kernel.needs().dynamic_shared == 0 && fb.dynamic_shared == 0);
    for t in 0..256usize {
        let (wl, kc, r7, n) = ((t >> 5) & 3, (t >> 4) & 1, t & 7, (t & 15) as u32);
        let sc = [0.0f32, 1e-4, 0.125, 1.0, 3.75, -2.5, 65504.0][(t >> 4) % 7];
        let u = ((f32::from_bits((0x4300 | n) << 16) - 136.0) * sc).to_bits();
        assert_eq!(u, ((n as i32 - 8) as f32 * sc).to_bits());
        let (qr, qp) = ((wl << 4) + kc, wl * 18 + kc);
        let ok = |b| (0..4).all(|k| ((b + k * 2) ^ r7) + 8 == ((b + k * 2 + 8) ^ r7));
        assert!(ok(qr) && ok(qp) && (qp ^ r7) + 16 == (qp + 16) ^ r7);
        assert_eq!(64 + (((t >> 4) ^ t) & 7), (64 + (wl << 1) + kc) ^ r7);
    }
    let (swz, mut red) = (|h: usize| ((h & 1) << 4) | ((h & 2) << 2), [u32::MAX; 4096]);
    for q in 0..2048usize {
        let (i, hi, ro) = (q >> 2, (q >> 1) & 1, q & 1);
        let (hg, wg, wl, g, t) = (i >> 8, (i >> 7) & 1, (i >> 5) & 3, (i >> 2) & 7, i & 3);
        let a = ((((hg << 2) + wl) << 9) + (g << 5) + ((t << 1) ^ swz(g))) ^ (wg << 4) ^ (hi << 3);
        let tag = ((hg * 16 + g + ro * 8) << 9) | (wl << 5) | (wg * 8 + hi * 4 + t);
        assert!(a & 1 == 0 && std::mem::replace(&mut red[a + ro * 256], tag as u32) == u32::MAX);
    }
    for q in 0..2048usize {
        let (sh, c0, w, h) = (q >> 6, ((q >> 3) & 7) << 1, (q >> 1) & 3, q & 1);
        let a = (((sh >> 4) << 11) + ((sh & 15) << 5) + (c0 ^ swz(sh & 15))) ^ (h << 4);
        assert!(red[a + (w << 9)] == ((sh << 9) | (w << 5) | ((c0 >> 1) + h * 8)) as u32);
    }
    let f = |v: Vec<f32>, &o: &usize| (0..v.len()).map(|i| v[i] + v[i ^ o]).collect();
    let sum = |v: Vec<f32>, n| [1, 2, 4, 8][..n].iter().fold(v, f)[0];
    let vms = [u32::MAX, 0xFFFF, 0xFFFF_0000, 0x0F00_00F0, 0x0001_0001];
    for (i, vm) in vms.into_iter().enumerate() {
        let sc = |k: usize| ((vm >> k) & 1 != 0).then(|| (k as f32 * 0.37).sin() * 0.37);
        let om = [f32::NEG_INFINITY, 0.0, 14.42695][i % 3];
        let nm = (0..32).filter_map(sc).fold(om, f32::max);
        let p = |k| sc(k).map_or(0.0, |v| (v - nm).exp2());
        let q: Vec<_> = (0..16).map(|k| p(k) + p(k + 16)).collect();
        let a = sum((0..8).map(|s| q[s * 2] + q[s * 2 + 1]).collect(), 3);
        assert!(a > 0.0 && a.to_bits() == sum(q, 4).to_bits());
    }
}

#[test]
fn mla32_i4_plan() {
    // Bit-exact fmaf unpack across all finite FP16 scales.
    for b in 1u16..=u16::MAX {
        let (e, f) = ((b >> 10) & 31, b & 1023);
        if e < 31 && (e | f) != 0 {
            let e0 = if e == 0 {
                f as f32 * 2f32.powi(-24)
            } else {
                (1. + f as f32 / 1024.) * 2f32.powi(e as i32 - 15)
            };
            let sc = if b >> 15 != 0 { -e0 } else { e0 };
            for n in 0u32..16 {
                let g = f32::from_bits(0x4300_0000 | (n << 16)).mul_add(sc, -136.0 * sc);
                let w = (n as i32 - 8) as f32 * sc;
                assert!(g == w && (w == 0.0 || g.to_bits() == w.to_bits()));
            }
        }
    }
    // 0-way bank-conflict bijections for raw_cvt and 256t swz16 red.
    let c_of = |l: usize, w| (((l & !1) << 1) | (l & 1) | (((l >> 1) ^ (l >> 3)) & 2)) ^ (w << 1);
    let (mut seen, mut red16, swz) = (0u64, [u32::MAX; 2048], |h: usize| (h & 2) << 2);
    for wi in 0..2usize {
        let lb = (0..32).fold(0u32, |m, l| {
            let c = c_of(l, wi);
            assert!(c >> 2 == l >> 1);
            seen |= 1u64 << c;
            m | (1u32 << (c & 31usize))
        });
        assert_eq!(lb, u32::MAX);
        let sb = |k| {
            (0..8).fold(0u8, |m, l| {
                m | (1u8 << ((c_of((k & 3) * 8 + l, wi) ^ (k >> 2)) & 7usize))
            })
        };
        assert!((0..32usize).all(|k| sb(k) == u8::MAX));
    }
    assert_eq!(seen, u64::MAX);
    for q in 0..1024usize {
        let (i, hi, ro) = (q >> 2, (q >> 1) & 1, q & 1);
        let (hg, wl, g, t) = (i >> 7, (i >> 5) & 3, (i >> 2) & 7, i & 3);
        let a = ((((hg << 2) + wl) << 8) + (g << 4) + ((t << 1) ^ swz(g))) ^ (hi << 3);
        let tag = ((hg * 16 + g + ro * 8) << 6) | (wl << 3) | (hi * 4 + t);
        assert!(a & 1 == 0 && std::mem::replace(&mut red16[a + ro * 128], tag as u32) == u32::MAX);
    }
    for t in 0..1024usize {
        let (sh, seg, w) = (t >> 5, (t >> 2) & 7, t & 3);
        let a = ((sh >> 4) << 10) + (w << 8) + ((sh & 15) << 4) + ((seg << 1) ^ swz(sh & 15));
        assert_eq!(red16[a], ((sh << 6) | (w << 3) | seg) as u32);
    }
    // Lowering checks for i4_256 and lossless MLA64_MULTI_ROW INT4.
    let mut gs = sparse_mla(32, 2048);
    gs.dims[1] = Dim::bounded(Rows, 4096);
    slice_latent(&mut gs);
    let sm = kept_dev(INT4_FORM).on(tessera_lower::Platform::preset("cuda", "sm_121").unwrap());
    assert!(sm.knobs.clone().parse("fast_mla_attend:i4_256=2").is_err());
    let dp = draft_out(&sized_tree(&gs, &sm, 2048, 4096, &[]), check_mla);
    let ks = ["fast_mla_attend:i4_256=1", "fast_mla_attend:min_blocks=3"];
    let dv = tuned(&sm, &ks);
    let d2 = draft_out(&sized_tree(&gs, &dv, 2048, 4096, &[]), check_mla);
    let (k, n, txt) = (&d2[0].kernel, d2[0].kernel.needs(), draft_text(&d2[0]));
    assert!(k.source().entry() == MLA_32_I4_ENTRY && n.group_threads == 256);
    assert!(n.group_bytes == MLA32_256_SMEM && n.dynamic_shared == 0);
    assert!(txt.contains("MLA32_256 1") && !txt.contains("MLA32_PIPE 1"));
    assert!(txt.contains("MLA32_256_MIN_BLOCKS 3") && dp[0].kernel.load_key() != k.load_key());
    for (h, mr) in [(16u64, 4usize), (24, 2), (32, 2)] {
        let mut g = ring_graph(h, 1, 576, true);
        g.dims[1] = Dim::bounded(Rows, 256);
        slice_latent(&mut g);
        let d = draft_out(&sized_tree(&g, &sm, 128, 4096, &[]), check_mla64);
        assert!(d[0].kernel.source().entry() == "tessera_mla_attend_64_512_int4");
        assert!(d[0].kernel.needs().dynamic_shared == MLA64_MR_SMEM);
        assert!(draft_text(&d[0]).contains(&format!("MLA64_MULTI_ROW {mr}\n")));
    }
    // Conflict-free 64-bit load and 128-bit store bijection for mla_i4_cvt_row.
    let ca = |l: usize| (l << 1) | (((l >> 2) ^ l) & 1);
    assert_eq!((0..32).fold(0u64, |m, l| m | (3 << (ca(l) & !1))), u64::MAX);
    let b64 = |h: usize| (0..16).fold(0u32, |m, i| m | (3u32 << (((h * 16 + i) * 2) & 31)));
    assert!(b64(0) == u32::MAX && b64(1) == u32::MAX);
    let qbi = |t: usize, j| ((ca((t & 3) * 8 + j) ^ (t >> 5)) ^ ((t >> 2) & 7)) & 7;
    assert!((0..64usize).all(|t| (0..8).fold(0u8, |m, j| m | (1 << qbi(t, j))) == u8::MAX));
    // Folded p16-in-red[hg][0] round-trip and bank-conflict checks (16/32-key).
    let (mut p16, mut p32) = ([u32::MAX; 256], [u32::MAX; 512]);
    let c16 = |r: usize, s: usize| s ^ (((r & 2) << 2) | (r & 4));
    let c32 = |r: usize, s: usize| (((r & 3) ^ ((s >> 3) << 1)) << 3) | ((s & 7) ^ (r & 4));
    let tag = |r: usize, s: usize| ((r << 4) | s) as u32;
    let put = |a: &mut [u32], i, v| assert_eq!(std::mem::replace(&mut a[i], v), u32::MAX);
    for r in 0..16usize {
        (0..8).for_each(|s| put(&mut p16, r * 16 + c16(r, s), tag(r, s)));
        (0..16).for_each(|s| put(&mut p32, r * 32 + c32(r, s), tag(r, s)));
    }
    let w = |r0: usize, l: usize| ((r0 + (l >> 3)) * 16 + c16(r0 + (l >> 3), l & 7)) & 31;
    assert!((0..4).all(|q| (0..32).fold(0u32, |m, l| m | (1 << w(q * 4, l))) == u32::MAX));
    for l in 0..32usize {
        let (g, t) = (l >> 2, l & 3);
        let (k16, k32) = (c16(g, t), ((g & 3) << 3) | (t ^ (g & 4)));
        for o in [0usize, 4] {
            let (i0, i8) = (g * 16 + (k16 ^ o), (g + 8) * 16 + (k16 ^ o));
            assert!(p16[i0] == tag(g, t + o) && p16[i8] == tag(g + 8, t + o));
            for hi in 0..2usize {
                let (c, s) = (k32 ^ (hi << 4) ^ o, hi * 8 + t + o);
                assert!(p32[g * 32 + c] == tag(g, s) && p32[(g + 8) * 32 + c] == tag(g + 8, s));
            }
        }
    }
    let m32 = |h: usize| (0..32).fold(0u32, |m, l| m | (1 << c32(l >> 2, (l & 3) | (h << 3))));
    assert!(m32(0) == u32::MAX && m32(1) == u32::MAX);
    // Pow2 wrap, 3-slot ring rotation, and !MLA_ROT_Q chunk coverage.
    for c in [1u32, 64, 192, 512, 513, 8192] {
        for p in [0u32, 1, 63, 64, 191, 192, 511, 512, 513, 4097, 32768] {
            assert!(((c & (c - 1)) == 0) == c.is_power_of_two());
            assert!(!c.is_power_of_two() || (p & (c - 1)) == p % c);
        }
    }
    let mut ring = (1u32 << 2) | (2u32 << 4);
    for _ in 0..100 {
        let (b0, b1, b2) = (ring & 3, (ring >> 2) & 3, (ring >> 4) & 3);
        ring = b2 | (b0 << 2) | (b1 << 4);
        assert!(((1 << b0) | (1 << b1) | (1 << b2)) == 7 && (ring & 15) == (b2 | (b0 << 2)));
    }
    let sh = |ok: bool, s: usize| u64::from(ok).checked_shl(s as u32).unwrap_or(0);
    let (ns, rs) = (0..32usize).fold((0u64, 0u8), |(n, r), t| {
        let (wl, k, kc) = (t >> 3, (t >> 1) & 3, t & 1);
        let q0 = wl * 18 + kc;
        let nn = n | (1u64 << (q0 + k * 2)) | sh(!(wl == 3 && k > 0), q0 + k * 2 + 8);
        let nr = r | (u8::from(wl == 3 && k > 0) << (k.saturating_sub(1) * 2 + kc));
        let n2 = nn | sh(k == 0 && wl < 3, q0 + 16);
        (n2, nr | (u8::from(wl == 3 && k == 0) << (6 + kc)))
    });
    assert_eq!((ns, rs), (u64::MAX, u8::MAX));
    // Lowering for fast_mla_attend_64:i4_pipe on sm_121 default, sm_120 opt-in, and fallback.
    let d120 = arch_dev("sm_120", INT4_FORM);
    let d120_on = tuned(&d120, &["fast_mla_attend_64:i4_pipe=1"]);
    let off = tuned(&sm, &["fast_mla_attend_64:i4_pipe=0"]);
    let bad = sm.knobs.clone().parse("fast_mla_attend_64:i4_pipe=2");
    assert!(bad.is_err());
    let mut nd = gb10_plat();
    nd.row.get_or_insert_with(Default::default).fp16_tile = Some([16, 8, 16]);
    let nd_d = kept_dev(INT4_FORM).on(nd);
    let r64 = |g: &Graph, dv: &Device, f: Check| draft_out(&sized_tree(g, dv, 64, 4096, &[]), f);
    let has = |d: &[Draft]| draft_text(&d[0]).contains("#define MLA64_I4_PIPE 1");
    for (w, e) in [
        (MLA_WIDTH, "tessera_mla_attend_64_512_int4"),
        (MLA_LATENT, "tessera_mla_attend_64_nope_int4"),
    ] {
        let mut g = ring_graph(64, 1, w as u64, true);
        g.dims[1] = Dim::bounded(Rows, 256);
        (w == MLA_WIDTH).then(|| slice_latent(&mut g));
        let (d_on, d_off) = (r64(&g, &sm, check_mla64), r64(&g, &off, check_mla64));
        let (k, n, ok) = (&d_on[0].kernel, d_on[0].kernel.needs(), &d_off[0].kernel);
        assert!(k.source().entry() == e && n.group_threads == 512 && n.group_bytes == 0);
        assert!(n.dynamic_shared == MLA64_I4_PIPE_SMEM && !n.mxfp8_tile && n.fits(&sm.platform));
        assert!(has(&d_on) && !has(&d_off) && !has(&r64(&g, &d120, check_mla64)));
        assert!(has(&r64(&g, &d120_on, check_mla64)));
        assert!(ok.needs().dynamic_shared == MLA64_SMEM && k.load_key() != ok.load_key());
        let fb = r64(&g, &nd_d, check_mla64_fallback)[0].kernel.needs();
        assert_eq!(fb.dynamic_shared, MLA64_SMEM);
    }
}
