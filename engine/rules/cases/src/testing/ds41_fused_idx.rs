//! Lowering and parity checks for fused Metal sparse index.

use super::has_step;
use super::metal::{advance, apple};
use super::sparse_index::{Case, Kind, build, graph};
use tessera_graph::{
    DType, Dim, DimExpr,
    DimName::{self, Context, Rows, Seqs},
    Entry, EntryKind, Graph, Op, Output, Port, Role, SparseIndex, TensorType,
};
use tessera_interp::{Store, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::kept::{Dense, Layout, PAGED16, Ring};
use tessera_lower::{Device, Pins, Plan, Settings, Step, lower};
use tessera_testkit::graphs::push_node;

fn m5_dev(kf: &'static dyn Stored, layout: &'static dyn Layout) -> Device {
    let mut m5 = apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    m5.limits.msl_bfloat = true;
    m5.limits.tensor_ops = true;
    let mut pins = Pins::default().kept(kf);
    pins.activations = BF16_FORM;
    let mut dev = Device::default().on(m5).pinned(pins);
    dev.kept = layout;
    dev
}

fn step_graph(
    ctx: u64,
    rows: u64,
    topk: u32,
    ctopk: u32,
    cand_len: Option<u64>,
) -> (Graph, Vec<(DimName, u64)>) {
    let ft = |d: &[DimExpr]| TensorType::new(d.to_vec(), DType::F32);
    let ut = |d: &[DimExpr]| TensorType::new(d.to_vec(), DType::U32);
    let r = DimExpr::from(Rows);
    let mut g = Graph::new(vec![
        Dim::bounded(Seqs, 1),
        Dim::bounded(Rows, rows),
        Dim::bounded(Context, ctx),
    ]);
    let mut ins = Vec::new();
    let mut add = |g: &mut Graph, ty: TensorType, role: Role| {
        let port = ins.len() as u32;
        ins.push(Port {
            role,
            ty: ty.clone(),
        });
        push_node(g, Op::Input { entry: 0, port }, Vec::new(), ty)
    };
    let iq = add(
        &mut g,
        ft(&[r.clone(), 32.into(), 128.into()]),
        Role::Tokens,
    );
    let iw = add(&mut g, ft(&[r.clone(), 32.into()]), Role::Tokens);
    let ik = add(&mut g, ft(&[r.clone(), 128.into()]), Role::Tokens);
    let sk = add(&mut g, ut(&[Rows.into()]), Role::Slots);
    let pk = add(&mut g, ut(&[Rows.into()]), Role::FramePositions);
    let sq = add(&mut g, ut(&[Rows.into()]), Role::Slots);
    let pq = add(&mut g, ut(&[Rows.into()]), Role::FramePositions);
    let cand = cand_len.map(|cl| add(&mut g, ut(&[r.clone(), cl.into()]), Role::Candidates));
    let k0 = ft(&[Seqs.into(), Context.into(), 128.into()]);
    g.kept = vec![k0.clone()];
    let kc = push_node(&mut g, Op::Append(0), vec![ik, sk, pk], k0);
    let cfg = SparseIndex {
        ratio: 1,
        topk,
        cand_topk: ctopk,
        has_cand: cand.is_some(),
        cand_off: 0,
        block_size: 8,
        ragged: true,
    };
    let mut args = vec![iq, iw, kc];
    args.extend(cand);
    args.extend([sq, pq]);
    let out_ty = ut(&[r, u64::from(topk + ctopk).into()]);
    let out = push_node(&mut g, Op::SparseIndex(cfg), args, out_ty);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Candidates,
            node: out,
        }],
    });
    (g, vec![(Seqs, 1), (Rows, rows), (Context, ctx)])
}

fn find_fused(plan: &Plan) -> Option<&Step> {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == "ds_idx_fused_metal")
}

fn idx_scratch(plan: &Plan) -> usize {
    if let Some(st) = find_fused(plan) {
        return st.also.first().map_or(0, |s| s.bytes());
    }
    plan.steps
        .iter()
        .find(|s| {
            matches!(
                s.kernel.name(),
                "ds_score_metal" | "ds_idx_score" | "ds_idx_score_rows"
            )
        })
        .map_or(0, |s| s.write.bytes())
}

/// Scratch-bound lowering checks for `ds_idx_fused_metal`.
pub fn check_scratch_lowering() {
    let limit = 256 * 1024 * 1024usize;
    let (gib, mib) = (1024.0 * 1024.0 * 1024.0, 1024.0 * 1024.0);
    for max_cols in [1_048_576u64, 2_097_152u64] {
        for has_cand in [false, true] {
            let (ctopk, cand_len) = if has_cand {
                (0, Some(max_cols / 8))
            } else {
                (2048, None)
            };
            let cand_bytes = cand_len.map_or(0, |cl| 3072 * cl as usize * 4);
            let (g, sizes) = step_graph(max_cols, 3072, 512, ctopk, cand_len);
            for layout in [&PAGED16 as &dyn Layout, &Dense] {
                for kf in [
                    BF16_FORM as &'static dyn Stored,
                    FP8_FORM,
                    NVFP4_FORM,
                    F32_FORM,
                ] {
                    let dev = m5_dev(kf, layout);
                    let plan = lower(&g, 0, &sizes, &dev).unwrap();
                    let st = find_fused(&plan).expect("expected ds_idx_fused_metal");
                    assert!(!has_step(&plan, "ds_score_metal"));
                    assert!(!st.kernel.launches(st).is_empty());
                    let after = idx_scratch(&plan);
                    assert!(after < limit, "op scratch {after} >= {limit}");
                    let non_cand = plan.scratch().saturating_sub(cand_bytes);
                    assert!(non_cand < limit, "plan scratch {non_cand} >= {limit}");
                    if kf.name() == "bf16" {
                        let mut base_dev = dev.clone();
                        base_dev.knobs.parse("ds_idx_fused_metal:fused=0").unwrap();
                        let base = lower(&g, 0, &sizes, &base_dev).unwrap();
                        let before = idx_scratch(&base);
                        assert!(before > limit);
                        println!(
                            "cols={max_cols} cand={has_cand} layout={} before={:.2} GiB after={:.2} MiB",
                            layout.name(),
                            before as f64 / gib,
                            after as f64 / mib
                        );
                    }
                }
            }
        }
    }
}

/// Knob and layout lowering checks for `ds_idx_fused_metal`.
pub fn check_knobs_lowering() {
    let (g, sizes) = step_graph(1_048_576, 3072, 512, 2048, None);
    let mut dev = m5_dev(FP8_FORM, &PAGED16);
    let p_auto = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(!has_step(&p_auto, "widen"), "fp8 read must stay native");

    dev.knobs.parse("ds_idx_fused_metal:batch_rows=64").unwrap();
    let p_b64 = lower(&g, 0, &sizes, &dev).unwrap();
    assert!(idx_scratch(&p_b64) < idx_scratch(&p_auto));

    // Verify dense, ring, paged16 ratio=2, bq, and split-K lowering.
    let bf = |c: Case| c.dims(32, 128).bf16(true);
    let cases: &[(Case, &dyn Layout, &str, &str, usize)] = &[
        (
            bf(Case::dense(128)),
            &Ring,
            "fused=1,bq=4",
            "ds_idx_fused_bq4",
            1,
        ),
        (
            bf(Case::ragged(8192, 1).ratio(2).bs(1)),
            &PAGED16,
            "fused=1,splits=4",
            "ds_idx_fused_bq1",
            2,
        ),
        (
            bf(Case::cand(4096, &[3, 1, 7]).rows(16)),
            &Ring,
            "fused=1,splits=2",
            "ds_idx_fused_bq1",
            2,
        ),
    ];
    for (case, layout, knobs, entry, launches) in cases {
        let (cg, csizes) = graph(case);
        let mut cdev = m5_dev(BF16_FORM, *layout);
        for kv in knobs.split(',') {
            cdev.knobs
                .parse(&format!("ds_idx_fused_metal:{kv}"))
                .unwrap();
        }
        let plan = lower(&cg, 0, &csizes, &cdev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let st = find_fused(&plan).unwrap_or_else(|| panic!("{case:?} steps={names:?}"));
        assert_eq!(st.kernel.source().entry(), *entry);
        assert_eq!(st.kernel.launches(st).len(), *launches);
    }
    // Ring splits compressed rows across wraps, so ratio>1 declines.
    let (rg, rsizes) = graph(&bf(Case::ragged(8192, 1).ratio(2).bs(1)));
    assert!(lower(&rg, 0, &rsizes, &m5_dev(BF16_FORM, &Ring)).is_err());
}

/// Metal GPU parity checks for `ds_idx_fused_metal`.
pub fn check_gpu_parity(settings: &Settings) {
    let base = Device::guess(settings);
    if !base.platform.limits.tensor_ops || !base.platform.limits.msl_bfloat {
        return;
    }
    let bf = |c: Case| c.dims(32, 128).bf16(true);
    let cases = [
        bf(Case::ragged(256, 1).bs(8)),
        bf(Case::ragged(256, 7).ctopk(8).bs(8)),
        bf(Case::ragged(256, 8).ctopk(8).bs(3)),
        bf(Case::ragged(256, 8).ratio(2).bs(1)),
        bf(Case::ragged(256, 8).kind(Kind::Ties)),
        bf(Case::ragged(256, 8).kind(Kind::Mixed)),
        bf(Case::ragged(256, 7).bad(true, true)),
        bf(Case::cand(256, &[3, u32::MAX, 2, 2, 100000]).rows(7)),
        bf(Case::dense(128).ctopk(4).bs(8)),
    ];
    for case in &cases {
        let (g, inputs, sizes) = build(case);
        let mut store = Store::default();
        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap()[0]
            .indices()
            .unwrap();
        let arms: &[(&dyn Layout, &'static dyn Stored, usize)] = if case.kind != Kind::Random {
            &[
                (&PAGED16, BF16_FORM, 1),
                (&PAGED16, FP8_FORM, 2),
                (&PAGED16, NVFP4_FORM, 2),
                (&Dense, F32_FORM, 2),
            ]
        } else {
            &[(&PAGED16, BF16_FORM, 1), (&Dense, F32_FORM, 2)]
        };
        for &(layout, kf, splits) in arms {
            let mut pins = Pins::default().kept(kf);
            pins.activations = BF16_FORM;
            let mut dev = Device::guess(settings).pinned(pins);
            dev.kept = layout;
            dev.knobs.parse("ds_idx_fused_metal:fused=1").unwrap();
            dev.knobs
                .parse(&format!("ds_idx_fused_metal:splits={splits}"))
                .unwrap();
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            assert!(has_step(&plan, "ds_idx_fused_metal"));
            let mut runner = None;
            let got = advance(&mut runner, plan, settings, None, &inputs).remove(0);
            assert_eq!(got.indices().unwrap(), want, "{case:?} sp={splits}");
        }
    }
}
