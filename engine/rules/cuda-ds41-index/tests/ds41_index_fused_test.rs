//! Lowering and CUDA parity tests for fused NVFP4 `fast_ds41_index` paths.

use tessera_cuda_ds41_index as _;
use tessera_hca as _;
use tessera_kernels as _;

use tessera_graph::{
    DType, Dim, DimExpr,
    DimName::{Context, Rows, Seqs},
    Entry, EntryKind, Graph, Op, Output, Role, SparseIndex, TensorType,
};
use tessera_interp::Tensor;
use tessera_lower::{
    Cache, Device,
    form::{BF16_FORM, NVFP4_FORM, Pins},
    kept::{self, Layout},
    lower,
};
use tessera_rule_cases::testing::{
    cuda::{find_step, gb10_dev, with_cuda},
    overlap,
};
use tessera_run::Run;
use tessera_testkit::{
    Noise, fill_bf16,
    graphs::{push_input, push_node},
    x_pair_of,
};

#[rustfmt::skip]
fn idx_graph(cap: u64, max_rows: u64, ratio: u32, topk: u32, ctopk: u32, cand: Option<u64>, block_size: u32) -> Graph {
    let ft = |d: Vec<DimExpr>| TensorType::new(d, DType::F32);
    let ut = |d: Vec<DimExpr>| TensorType::new(d, DType::U32);
    let mut g = Graph::new(vec![Dim::bounded(Seqs, 2), Dim::bounded(Rows, max_rows), Dim::bounded(Context, cap)]);
    let mut ins = Vec::new();
    let kd = 128u64 / u64::from(ratio);
    let iq = push_input(&mut g, &mut ins, ft(vec![Rows.into(), 32u64.into(), 128u64.into()]), Role::Tokens);
    let iw = push_input(&mut g, &mut ins, ft(vec![Rows.into(), 32u64.into()]), Role::Tokens);
    let ik = push_input(&mut g, &mut ins, ft(vec![Rows.into(), kd.into()]), Role::Tokens);
    let sk = push_input(&mut g, &mut ins, ut(vec![Rows.into()]), Role::Slots);
    let pk = push_input(&mut g, &mut ins, ut(vec![Rows.into()]), Role::FramePositions);
    let sq = push_input(&mut g, &mut ins, ut(vec![Rows.into()]), Role::Slots);
    let pq = push_input(&mut g, &mut ins, ut(vec![Rows.into()]), Role::FramePositions);
    let has_cand = cand.is_some();
    let cand_in = cand.map(|n| push_input(&mut g, &mut ins, ut(vec![Rows.into(), n.into()]), Role::Candidates));
    let k0 = ft(vec![Seqs.into(), Context.into(), kd.into()]);
    g.kept = vec![k0.clone()];
    let kc = push_node(&mut g, Op::Append(0), vec![ik, sk, pk], k0);
    let si = Op::SparseIndex(SparseIndex { ratio, topk, cand_topk: ctopk, has_cand, cand_off: 0, block_size, ragged: true });
    let mut args = vec![iq, iw, kc];
    if let Some(c) = cand_in { args.push(c); }
    args.extend([sq, pq]);
    let out = push_node(&mut g, si, args, ut(vec![Rows.into(), u64::from(topk + ctopk).into()]));
    g.entries.push(Entry { kind: EntryKind::Step, inputs: ins, outputs: vec![Output { role: Role::Candidates, node: out }] });
    g
}

#[test]
#[rustfmt::skip]
fn ds41_fused_cand_gate() {
    let g = idx_graph(4096, 512, 1, 512, 0, Some(256), 8);
    let mut dev = gb10_dev(NVFP4_FORM);
    dev.knobs.parse("fast_ds41_index:mx8=2").unwrap();
    // Below occupancy floor on GB10: stays on score_cand_mx8.
    let p_sm = lower(&g, 0, &[(Rows, 4), (Seqs, 2), (Context, 4096)], &dev).unwrap();
    assert_eq!(find_step(&p_sm, "fast_ds41_index").kernel.source().entry(), "tessera_ds41_idx_score_cand_mx8");
    // At occupancy floor: selects fused NVFP4 cand kernel.
    let p_bg = lower(&g, 0, &[(Rows, 64), (Seqs, 2), (Context, 4096)], &dev).unwrap();
    let st = find_step(&p_bg, "fast_ds41_index");
    assert_eq!((st.kernel.source().entry(), st.kernel.needs().group_threads), ("tessera_dsi_fused_cand_nvf4", 256));
    let mut no_f = dev.clone();
    no_f.knobs.parse("fast_ds41_index:fused=0").unwrap();
    let p_off = lower(&g, 0, &[(Rows, 64), (Seqs, 2), (Context, 4096)], &no_f).unwrap();
    assert_eq!(find_step(&p_off, "fast_ds41_index").kernel.source().entry(), "tessera_ds41_idx_score_cand_mx8");
}

#[test]
fn ds41_prune_gate() {
    let mut dev = gb10_dev(NVFP4_FORM);
    dev.knobs.parse("fast_ds41_index:mx8=2").unwrap();
    let g_r2 = idx_graph(262_144, 2048, 2, 512, 0, None, 8);
    let g_l20 = idx_graph(1_048_576, 2048, 1, 512, 2048, None, 8);
    let entry_of = |g: &Graph, rows: u64, ctx: u64, d: &Device| {
        let plan = lower(g, 0, &[(Rows, rows), (Seqs, 1), (Context, ctx)], d).unwrap();
        find_step(&plan, "fast_ds41_index")
            .kernel
            .source()
            .entry()
            .to_owned()
    };
    assert_ne!(
        entry_of(&g_l20, 8, 1_048_576, &dev),
        "tessera_dsi_prune_nvf4"
    );
    assert_eq!(
        entry_of(&g_r2, 2048, 65_536, &dev),
        "tessera_dsi_fused_nvf4"
    );
    assert_eq!(
        entry_of(&g_l20, 2048, 524_288, &dev),
        "tessera_dsi_fused_nvf4"
    );
    let p_lg = lower(
        &g_r2,
        0,
        &[(Rows, 2048), (Seqs, 1), (Context, 131_072)],
        &dev,
    )
    .unwrap();
    let st = find_step(&p_lg, "fast_ds41_index");
    assert_eq!(
        (st.kernel.source().entry(), st.kernel.needs().dynamic_shared),
        ("tessera_dsi_prune_nvf4", 48_128)
    );
    assert_eq!(
        entry_of(&g_l20, 2048, 1_048_576, &dev),
        "tessera_dsi_prune_nvf4"
    );
    let mut no_p = dev.clone();
    no_p.knobs.parse("fast_ds41_index:prune=0").unwrap();
    assert_eq!(
        entry_of(&g_l20, 2048, 1_048_576, &no_p),
        "tessera_dsi_fused_nvf4"
    );
    let mut dev120 = dev.clone();
    dev120.platform.arch = "sm_120".into();
    let g_r2_512 = idx_graph(524_288, 2048, 2, 512, 0, None, 8);
    let g_l20_2m = idx_graph(2_097_152, 2048, 1, 512, 2048, None, 8);
    assert_eq!(
        entry_of(&g_r2, 2048, 262_144, &dev120),
        "tessera_dsi_fused_nvf4"
    );
    assert_eq!(
        entry_of(&g_r2_512, 2048, 524_288, &dev120),
        "tessera_dsi_prune_nvf4"
    );
    assert_eq!(
        entry_of(&g_l20_2m, 2048, 1_048_576, &dev120),
        "tessera_dsi_fused_nvf4"
    );
    assert_eq!(
        entry_of(&g_l20_2m, 2048, 2_097_152, &dev120),
        "tessera_dsi_prune_nvf4"
    );
}

#[test]
#[rustfmt::skip]
fn ds41_fused_streamk_parity() {
    let (cap, nr, live) = (20_480u64, 1024usize, 200usize);
    let (g_r1, g_r2) = (idx_graph(cap, nr as u64, 1, 64, 128, None, 8), idx_graph(cap, nr as u64, 2, 64, 0, None, 8));
    with_cuda(true, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 48_128 { return; }
        let (mut rng, pins) = (Noise(0x3E57_2026), Pins::default().kept(NVFP4_FORM).activations(BF16_FORM));
        let (zq, zw) = (fill_bf16(vec![nr, 32, 128], &mut rng, 0.2), fill_bf16(vec![nr, 32], &mut rng, 0.2));
        let (sq_off, pz) = (Tensor::u32(vec![nr], vec![99; nr]), Tensor::u32(vec![nr], vec![0; nr]));
        let (qq, qw) = (fill_bf16(vec![nr, 32, 128], &mut rng, 0.3), fill_bf16(vec![nr, 32], &mut rng, 0.4));
        // Exercise Stream-K tail with runtime live_rows < nm.
        let (mut qs, mut qp) = (vec![0u32; nr], vec![20_479u32; nr]);
        for (i, &p) in [0u32, 31, 63, 64, 127, 1023, 8192, 20_478].iter().enumerate() { qp[i] = p; }
        for i in 16..32 { qs[i] = (i & 1) as u32; qp[i] = if qs[i] == 0 { 20_000 + i as u32 } else { 900 + i as u32 }; }
        let (qs_t, qp_t) = (Tensor::u32(vec![nr], qs), Tensor::u32(vec![nr], qp));
        for (tag, g, kd, layout, out_w) in [("r1_paged16", &g_r1, 128usize, &kept::PAGED16 as &'static dyn Layout, 192usize),
                                            ("r2_paged16", &g_r2, 64usize, &kept::PAGED16 as &'static dyn Layout, 64usize),
                                            ("r2_dense", &g_r2, 64usize, kept::DENSE as &'static dyn Layout, 64usize)] {
            let mut fills: Vec<Vec<Tensor>> = (0..20u32).map(|c| {
                let pos = Tensor::u32(vec![nr], (c * nr as u32..(c + 1) * nr as u32).collect());
                vec![zq.clone(), zw.clone(), fill_bf16(vec![nr, kd], &mut rng, if c == 7 { 0.8 } else { 0.25 }),
                     Tensor::u32(vec![nr], vec![0; nr]), pos, sq_off.clone(), pz.clone()]
            }).collect();
            fills.push(vec![zq.clone(), zw.clone(), fill_bf16(vec![nr, kd], &mut rng, 0.3), Tensor::u32(vec![nr], vec![1; nr]),
                            Tensor::u32(vec![nr], (0..nr as u32).collect()), sq_off.clone(), pz.clone()]);
            let query = [qq.clone(), qw.clone(), fill_bf16(vec![nr, kd], &mut rng, 0.2), Tensor::u32(vec![nr], vec![1; nr]),
                         Tensor::u32(vec![nr], vec![0; nr]), qs_t.clone(), qp_t.clone()];
            let eval = |fused: u32, prune: u32, s_ctas: u32| {
                let mut dev = base_dev.clone().pinned(pins.clone());
                dev.kept = layout;
                for kv in ["mx8=2".into(), "stream_tile=8192".into(), "prune_cols=4096".into(), format!("fused={fused}"), format!("prune={prune}"), format!("stream_ctas={s_ctas}")] {
                    dev.knobs.parse(&format!("fast_ds41_index:{kv}")).unwrap();
                }
                let mut cache = Cache::default();
                let plan = cache.upto(g, 0, &[(Rows, nr as u64), (Seqs, 2), (Context, cap)], &[Rows], &dev).unwrap().0.clone();
                if fused == 1 {
                    let want_entry = if prune == 1 { "tessera_dsi_prune_nvf4" } else { "tessera_dsi_fused_nvf4" };
                    assert_eq!(find_step(&plan, "fast_ds41_index").kernel.source().entry(), want_entry);
                }
                let mut exe = launch(plan);
                for i in 0..exe.plan().steps.len() { assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "{tag} spill {i}"); }
                exe.bind(Rows, nr as u32);
                for f in &fills { exe.run(&f.iter().map(Tensor::view).collect::<Vec<_>>()).unwrap(); }
                exe.bind(Rows, live as u32);
                exe.run(&query.iter().map(Tensor::view).collect::<Vec<_>>()).unwrap().remove(0).indices().unwrap()[..live * out_w].to_vec()
            };
            let want = eval(0, 0, 32);
            for s_ctas in [16u32, 32, 128] {
                assert_eq!(eval(1, 0, s_ctas), want, "{tag} fused s={s_ctas}");
                assert_eq!(eval(1, 1, s_ctas), want, "{tag} prune s={s_ctas}");
            }
        }
    });
}

#[test]
fn ds41_prune_adversarial_parity() {
    let (cap, nr) = (16_384u64, 128usize);
    let g = idx_graph(cap, nr as u64, 1, 64, 128, None, 8);
    with_cuda(true, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 48_128 {
            return;
        }
        let mut rng = Noise(0x52E0_2026);
        let pins = Pins::default().kept(NVFP4_FORM).activations(BF16_FORM);
        let zq = fill_bf16(vec![nr, 32, 128], &mut rng, 0.2);
        let zw = fill_bf16(vec![nr, 32], &mut rng, 0.2);
        let sq_off = Tensor::u32(vec![nr], vec![99; nr]);
        let pz = Tensor::u32(vec![nr], vec![0; nr]);
        let cone: Vec<f32> = (0..128).map(|_| rng.draw() * 0.25).collect();
        let fills: Vec<Vec<Tensor>> = (0..128u32)
            .map(|c| {
                let topic: Vec<f32> = (0..128).map(|_| rng.draw() * 0.25).collect();
                let kv: Vec<f32> = (0..nr * 128)
                    .map(|i| cone[i & 127] + topic[i & 127] + rng.draw() * 0.03)
                    .collect();
                let pos = Tensor::u32(vec![nr], (c * nr as u32..(c + 1) * nr as u32).collect());
                vec![
                    zq.clone(),
                    zw.clone(),
                    x_pair_of(vec![nr, 128], kv, true).0,
                    Tensor::u32(vec![nr], vec![0; nr]),
                    pos,
                    sq_off.clone(),
                    pz.clone(),
                ]
            })
            .collect();
        let mut qv: Vec<f32> = (0..nr * 4096)
            .map(|i| -cone[i & 127] + rng.draw() * 0.15)
            .collect();
        let mut wv: Vec<f32> = (0..nr * 32)
            .map(|i| {
                if (i & 3) == 0 {
                    -0.3
                } else {
                    0.4 + rng.draw() * 0.2
                }
            })
            .collect();
        qv[0..4096].fill(0.0);
        wv[0..32].fill(0.0);
        wv[32..64].fill(-0.5);
        qv[2 * 4096 + 7] = f32::NAN;
        qv[3 * 4096 + 11] = f32::INFINITY;
        wv[4 * 32 + 3] = f32::NAN;
        wv[5 * 32 + 5] = f32::NEG_INFINITY;
        for h in 0..32 {
            qv[6 * 4096 + h * 128] = 500.0;
        }
        let qs = vec![0u32; nr];
        let mut qp = vec![16_383u32; nr];
        for (i, &p) in [0u32, 63, 64, 511, 8191, 8192, 16_381, 16_382]
            .iter()
            .enumerate()
        {
            qp[i] = p;
        }
        let query = [
            x_pair_of(vec![nr, 32, 128], qv, true).0,
            x_pair_of(vec![nr, 32], wv, true).0,
            fill_bf16(vec![nr, 128], &mut rng, 0.1),
            Tensor::u32(vec![nr], vec![1; nr]),
            Tensor::u32(vec![nr], vec![0; nr]),
            Tensor::u32(vec![nr], qs),
            Tensor::u32(vec![nr], qp),
        ];
        let run_m = |prune: u32| {
            let mut dev = base_dev.clone().pinned(pins.clone());
            dev.kept = &kept::PAGED16;
            for kv in [
                "mx8=2",
                "stream_tile=8192",
                "prune_cols=4096",
                &format!("prune={prune}"),
            ] {
                dev.knobs.parse(&format!("fast_ds41_index:{kv}")).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, nr as u64), (Seqs, 2), (Context, cap)], &dev).unwrap();
            let want_entry = if prune == 1 {
                "tessera_dsi_prune_nvf4"
            } else {
                "tessera_dsi_fused_nvf4"
            };
            assert_eq!(
                find_step(&plan, "fast_ds41_index").kernel.source().entry(),
                want_entry
            );
            let mut exe = launch(plan);
            for i in 0..exe.plan().steps.len() {
                assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "adv spill {i}");
            }
            for f in &fills {
                exe.run(&f.iter().map(Tensor::view).collect::<Vec<_>>())
                    .unwrap();
            }
            exe.run(&query.iter().map(Tensor::view).collect::<Vec<_>>())
                .unwrap()
                .remove(0)
                .indices()
                .unwrap()
                .to_vec()
        };
        assert_eq!(
            run_m(1),
            run_m(0),
            "prune vs fused 0-ULP adversarial mismatch"
        );
    });
}

#[test]
#[rustfmt::skip]
fn ds41_fused_cand_parity() {
    let (cap, nr, cand_len, topk) = (4096u64, 128usize, 256usize, 64usize);
    let g_cand = idx_graph(cap, nr as u64, 1, topk as u32, 0, Some(cand_len as u64), 8);
    let g_full = idx_graph(cap, nr as u64, 1, topk as u32, 0, None, 8);
    let g_r2 = idx_graph(cap, nr as u64, 2, topk as u32, 0, Some(cand_len as u64), 8);
    with_cuda(true, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 46_592 { return; }
        let (mut rng, pins) = (Noise(0xCA4D_2026), Pins::default().kept(NVFP4_FORM).activations(BF16_FORM));
        let (zq, zw) = (fill_bf16(vec![nr, 32, 128], &mut rng, 0.2), fill_bf16(vec![nr, 32], &mut rng, 0.2));
        let zc = Tensor::u32(vec![nr, cand_len], vec![0xFFFFFFFF; nr * cand_len]);
        let k_chunks: Vec<Tensor> = (0..32).map(|_| fill_bf16(vec![nr, 128], &mut rng, 0.3)).collect();
        let k_chunks_r2: Vec<Tensor> = (0..32).map(|_| fill_bf16(vec![nr, 64], &mut rng, 0.3)).collect();
        let (k_s1, k_s1_r2) = (fill_bf16(vec![nr, 128], &mut rng, 0.3), fill_bf16(vec![nr, 64], &mut rng, 0.3));
        let mut q_raw: Vec<f32> = (0..nr * 4096).map(|_| rng.draw() * 0.3).collect();
        let mut w_raw: Vec<f32> = (0..nr * 32).map(|_| rng.draw() * 0.4).collect();
        for r in [0usize, 4] { q_raw[r * 4096..(r + 1) * 4096].fill(0.0); w_raw[r * 32..(r + 1) * 32].fill(0.0); }
        let (qq, qw) = (x_pair_of(vec![nr, 32, 128], q_raw, true).0, x_pair_of(vec![nr, 32], w_raw, true).0);
        let (qk, qk_r2) = (fill_bf16(vec![nr, 128], &mut rng, 0.2), fill_bf16(vec![nr, 64], &mut rng, 0.2));
        let (mut qs, mut qp) = (vec![0u32; nr], vec![4095u32; nr]);
        let (mut cand_id, mut cand_mix) = (vec![0xFFFFFFFFu32; nr * cand_len], vec![0xFFFFFFFFu32; nr * cand_len]);
        for r in 0..nr {
            for c in 0..cand_len { cand_id[r * cand_len + c] = c as u32; }
            if r == 0 {
                qp[r] = 2002;
                for c in 0..cand_len { cand_mix[r * cand_len + c] = if c % 17 == 5 { 0xFFFFFFFF } else { c as u32 }; }
            } else if r == 1 {
                qp[r] = 20;
                for c in 0..5 { cand_mix[r * cand_len + c] = c as u32; }
            } else if r == 2 {
                qp[r] = 2047;
            } else if r == 3 {
                qs[r] = 1; qp[r] = 100;
                for c in 0..16 { cand_mix[r * cand_len + c] = if c % 3 == 0 { 0xFFFFFFFF } else { c as u32 }; }
            } else if r < 64 {
                qp[r] = 2002;
                for c in 0..cand_len { cand_mix[r * cand_len + c] = if c % 17 == 5 { 0xFFFFFFFF } else { ((c * 3 + r * 7) % 257) as u32 }; }
            } else {
                for c in 0..cand_len { cand_mix[r * cand_len + c] = (c * 2) as u32; }
            }
        }
        let run_case = |g: &Graph, has_cand: bool, r2: bool, layout: &'static dyn Layout, kvs: &[&str], q_sl: &[u32], q_pos: &[u32], cand_v: &[u32]| {
            let mut dev = base_dev.clone().pinned(pins.clone());
            dev.kept = layout;
            for kv in kvs { dev.knobs.parse(&format!("fast_ds41_index:{kv}")).unwrap(); }
            let plan = lower(g, 0, &[(Rows, nr as u64), (Seqs, 2), (Context, cap)], &dev).unwrap();
            if has_cand && kvs.contains(&"mx8=2") && kvs.contains(&"fused=1") {
                assert_eq!(find_step(&plan, "fast_ds41_index").kernel.source().entry(), "tessera_dsi_fused_cand_nvf4");
            }
            let mut exe = launch(plan);
            for i in 0..exe.plan().steps.len() { assert_eq!(exe.step_attrs(i).unwrap().local_bytes, 0, "spill {i}"); }
            let push_step = |exe: &mut Box<dyn Run>, q: &Tensor, w: &Tensor, k: &Tensor, sk: Vec<u32>, pk: Vec<u32>, sq: Vec<u32>, pq: Vec<u32>, cv: Option<&Tensor>| {
                let mut ins = vec![q.clone(), w.clone(), k.clone(), Tensor::u32(vec![nr], sk), Tensor::u32(vec![nr], pk), Tensor::u32(vec![nr], sq), Tensor::u32(vec![nr], pq)];
                if let Some(c) = cv { ins.push(c.clone()); }
                exe.run(&ins.iter().map(Tensor::view).collect::<Vec<_>>()).unwrap()
            };
            let zc_opt = has_cand.then_some(&zc);
            for (c, kc) in (if r2 { &k_chunks_r2 } else { &k_chunks }).iter().enumerate() {
                push_step(&mut exe, &zq, &zw, kc, vec![0; nr], ((c * nr) as u32..((c + 1) * nr) as u32).collect(), vec![99; nr], vec![0; nr], zc_opt);
            }
            push_step(&mut exe, &zq, &zw, if r2 { &k_s1_r2 } else { &k_s1 }, vec![1; nr], (0..nr as u32).collect(), vec![99; nr], vec![0; nr], zc_opt);
            let q_cand = has_cand.then(|| Tensor::u32(vec![nr, cand_len], cand_v.to_vec()));
            push_step(&mut exe, &qq, &qw, if r2 { &qk_r2 } else { &qk }, vec![1; nr], vec![0; nr], q_sl.to_vec(), q_pos.to_vec(), q_cand.as_ref()).remove(0).indices().unwrap().to_vec()
        };
        let (qs_id, qp_id) = (vec![0u32; nr], vec![2047u32; nr]);
        let ref_full = run_case(&g_full, false, false, &kept::PAGED16, &["mx8=2", "stream_tile=0"], &qs_id, &qp_id, &[]);
        assert_eq!(run_case(&g_cand, true, false, &kept::PAGED16, &["mx8=2", "fused=1"], &qs_id, &qp_id, &cand_id), ref_full, "id p16");
        assert_eq!(run_case(&g_cand, true, false, kept::DENSE, &["mx8=2", "fused=1"], &qs_id, &qp_id, &cand_id), ref_full, "id dense");
        let got_p16 = run_case(&g_cand, true, false, &kept::PAGED16, &["mx8=2", "fused=1"], &qs, &qp, &cand_mix);
        assert_eq!(got_p16, run_case(&g_cand, true, false, kept::DENSE, &["mx8=2", "fused=1"], &qs, &qp, &cand_mix), "mix p16 vs dense");
        let ref_mx8 = run_case(&g_cand, true, false, &kept::PAGED16, &["mx8=1", "fused=0"], &qs, &qp, &cand_mix);
        for r in [0usize, 1, 2, 3] { assert_eq!(&got_p16[r * topk..(r + 1) * topk], &ref_mx8[r * topk..(r + 1) * topk], "edge {r}"); }
        assert!(got_p16[2 * topk..3 * topk].iter().all(|&v| v == u32::MAX as usize));
        let mut r4_want: Vec<usize> = cand_mix[4 * cand_len..5 * cand_len].iter().filter(|&&b| b != 0xFFFFFFFF)
            .flat_map(|&b| (0..8).map(move |o| b as usize * 8 + o)).filter(|&t| t <= qp[4] as usize).collect();
        r4_want.sort_unstable(); r4_want.truncate(topk);
        assert_eq!(&got_p16[4 * topk..5 * topk], &r4_want, "unsorted tie row 4");
        for r in 5..nr { assert!(overlap(&ref_mx8[r * topk..(r + 1) * topk], &got_p16[r * topk..(r + 1) * topk]) >= 0.80, "r={r}"); }
        // Exercise ratio=2 (kd=64) generic scan_gen fallback path.
        let got_r2 = run_case(&g_r2, true, true, &kept::PAGED16, &["mx8=2", "fused=1"], &qs, &qp, &cand_mix);
        let ref_r2 = run_case(&g_r2, true, true, &kept::PAGED16, &["mx8=1", "fused=0"], &qs, &qp, &cand_mix);
        for r in [0usize, 1, 2] { assert_eq!(&got_r2[r * topk..(r + 1) * topk], &ref_r2[r * topk..(r + 1) * topk], "r2 edge {r}"); }
        for r in 5..nr { assert!(overlap(&ref_r2[r * topk..(r + 1) * topk], &got_r2[r * topk..(r + 1) * topk]) >= 0.80, "r2 r={r}"); }
    });
}

#[test]
#[rustfmt::skip]
fn ds41_index_l2tile_parity() {
    let mk_g = |cap, topk, ctopk, bs| idx_graph(cap, 2048, 1, topk, ctopk, None, bs);
    let (cap, nr) = (20_000u64, 2000usize);
    let sz = [(Rows, nr as u64), (Seqs, 2), (Context, cap)];
    let g_c = mk_g(cap, 64, 128, 8);
    with_cuda(false, |plat, base_dev, launch| {
        if plat.mxfp8_tile().is_none() || plat.limits.dynamic_group_bytes < 29_248 { return; }
        let (mut rng, pins) = (Noise(0x711E_2026), Pins::default().kept(NVFP4_FORM).activations(BF16_FORM));
        let k_one = |rng: &mut Noise, sc: f32, dup: bool| {
            let pat: Vec<f32> = (0..128).map(|_| rng.draw() * sc).collect();
            let v: Vec<f32> = (0..nr * 128).map(|i| if dup && ((i >> 7) & 3) == 0 { pat[i & 127] } else { rng.draw() * sc }).collect();
            x_pair_of(vec![nr, 128], v, true).0
        };
        let (zfq, zfw) = (fill_bf16(vec![nr, 32, 128], &mut rng, 0.2), fill_bf16(vec![nr, 32], &mut rng, 0.2));
        let (sq_off, pz, sk_sink) = (Tensor::u32(vec![nr], vec![99; nr]), Tensor::u32(vec![nr], vec![0; nr]), Tensor::u32(vec![nr], vec![1; nr]));
        let mut steps: Vec<Vec<Tensor>> = (0..10u32).map(|c| {
            let pos = Tensor::u32(vec![nr], (c * nr as u32..(c + 1) * nr as u32).collect());
            vec![zfq.clone(), zfw.clone(), k_one(&mut rng, if c == 5 { 0.9 } else { 0.25 }, true), Tensor::u32(vec![nr], vec![0; nr]), pos, sq_off.clone(), pz.clone()]
        }).collect();
        steps.push(vec![zfq, zfw, k_one(&mut rng, 0.3, false), sk_sink.clone(), Tensor::u32(vec![nr], (0..nr as u32).collect()), sq_off, pz.clone()]);
        let (mut qr, mut wr) = ((0..nr * 4096).map(|_| rng.draw() * 0.3).collect::<Vec<_>>(), (0..nr * 32).map(|_| rng.draw() * 0.4).collect::<Vec<_>>());
        qr[0..4096].fill(0.0); wr[0..32].fill(0.0);
        let (mut qs, mut qp) = (vec![0u32; nr], vec![19_999u32; nr]);
        for (i, &p) in [19_999u32, 0, 31, 63, 64, 8191, 8192, 16_384, 19_998].iter().enumerate() { qp[i] = p; }
        for i in 16..24 { qs[i] = (i & 1) as u32; qp[i] = if qs[i] == 0 { 19_990 + i as u32 - 16 } else { 1500 + i as u32 }; }
        steps.push(vec![x_pair_of(vec![nr, 32, 128], qr, true).0, x_pair_of(vec![nr, 32], wr, true).0, k_one(&mut rng, 0.2, false), sk_sink, pz, Tensor::u32(vec![nr], qs), Tensor::u32(vec![nr], qp)]);
        for (ctopk, bs) in [(128u32, 8u32), (2048, 8), (0, 1)] {
            let g2 = if ctopk == 128 { g_c.clone() } else { mk_g(cap, 64, ctopk, bs) };
            for (mx8, fused) in [(1u32, 1u32), (2, 1), (2, 0)] {
                let eval = |st: u32| {
                    let mut d = base_dev.clone().pinned(pins.clone());
                    for kv in [format!("mx8={mx8}"), format!("fused={fused}"), format!("stream_tile={st}"), "scratch_mb=16".into(), "l2_mb=16".into()] {
                        d.knobs.parse(&format!("fast_ds41_index:{kv}")).unwrap();
                    }
                    let plan = lower(&g2, 0, &sz, &d).unwrap();
                    if (mx8, fused) == (2, 0) && st > 0 { assert_eq!(find_step(&plan, "fast_ds41_index").kernel.source().entry(), "tessera_dsi_tiled_nvf4"); }
                    let mut exe = launch(plan);
                    let mut last = Vec::new();
                    for s in &steps { last = exe.run(&s.iter().map(Tensor::view).collect::<Vec<_>>()).unwrap(); }
                    last.remove(0).indices().unwrap().to_vec()
                };
                let want = eval(0);
                for st in [8192u32, 16_384] { assert_eq!(eval(st), want, "l2tile ctopk={ctopk} mx8={mx8} fused={fused} st={st}"); }
            }
        }
    });
}
