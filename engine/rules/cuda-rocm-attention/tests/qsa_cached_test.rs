//! CUDA cached QSA block-key cache and RMS cutoff parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, EntryKind, Mask, PathSeg, Port, Qsa, QsaMrope, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const H: DimName = DimName::named("IndexHeads");
const D: DimName = DimName::named("IndexDim");

fn upload_reversed_tables(runner: &mut dyn tessera_run::Run, plan: &tessera_lower::Plan) {
    for table in [plan.table, plan.index_table].into_iter().flatten() {
        let pages: Vec<u8> = (0..table.len as u32)
            .rev()
            .flat_map(u32::to_le_bytes)
            .collect();
        runner.held_mut().upload(table, &pages).unwrap();
    }
}

#[test]
fn fast_qsa_cached_parity() {
    const IBD: DimName = DimName::named("IndexBlockDim");
    let inter = Some(QsaMrope {
        sections: [12, 10, 10],
        interleaved: true,
    });
    for (mrope, tc_bf16) in [(None, false), (inter, false), (inter, true)] {
        let mut cfg = Qsa {
            compress: 4,
            budget: 16,
            rotary: 64,
            theta: 1e4,
            eps: 1e-6,
            ragged: false,
            mrope: None,
            block_cache: None,
        };
        cfg.mrope = mrope;
        let (seqs, ctx, rows, heads, dim) = (2u64, 48u64, 4u64, 4u64, 128u64);
        let dims = vec![
            Dim::fixed(Seqs, seqs),
            Dim::bounded(Context, ctx),
            Dim::fixed(H, heads),
            Dim::fixed(D, dim),
            Dim::fixed(IBD, dim / 4),
            Dim::bounded(Rows, rows),
        ];
        let m = Model::new(dims);
        let mk = |role, ty| Port { role, ty };
        let mut ports = vec![
            mk(Role::Tokens, TensorType::new([Rows, H, D], DType::F32)),
            mk(Role::Tokens, TensorType::new([Rows, D], DType::F32)),
            mk(Role::Slots, TensorType::new([Rows], DType::U32)),
            mk(Role::Positions, TensorType::new([Rows], DType::U32)),
        ];
        if mrope.is_some() {
            ports.push(Port {
                role: Role::Positions,
                ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
            });
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let (qi, kr) = (ins.next().unwrap(), ins.next().unwrap());
        let (slots, pos) = (ins.next().unwrap(), ins.next().unwrap());
        let mr = ins.next();
        let kn = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([D], DType::F32),
        );
        let ki = m.kept(TensorType::new([Seqs, Context, D], DType::F32));
        let bk = m.kept(TensorType::new([Seqs, Context, IBD], DType::F32));
        let by = [&slots, &pos];
        let kr_all = kr.append(&ki, by);
        let mr_all = mr.as_ref().map(|mr_in| {
            let km = m.kept(TensorType::new(
                vec![Seqs.into(), Context.into(), 3u64.into()],
                DType::U32,
            ));
            mr_in.append(&km, by)
        });
        let picked = m.qsa_rows_mrope_cached(cfg, [&qi, &kr_all, &kn], by, mr_all.as_ref(), &bk);
        let g = m.finish([(Role::Keys, &picked)]);
        let sz = [(Seqs, seqs), (Context, ctx), (Rows, rows)];
        let mut rng = Noise(909 + u64::from(mrope.is_some()) * 7 + u64::from(tc_bf16) * 19);
        let w = vec![fill(&g, &g.weights[0].ty, &sz, &mut rng).unwrap()];
        let mut store = Store::default();
        let mut steps = Vec::new();
        for c in 0..8usize {
            let base = (c * 4) as u32;
            let mut feeds = vec![
                fill(&g, &g.entries[0].inputs[0].ty, &sz, &mut rng).unwrap(),
                fill(&g, &g.entries[0].inputs[1].ty, &sz, &mut rng).unwrap(),
                Tensor::u32(vec![4], vec![0, 0, 0, 0]),
                Tensor::u32(vec![4], vec![base, base + 1, base + 2, base + 3]),
            ];
            if mrope.is_some() {
                let mut mc = Vec::with_capacity(12);
                for o in 0..4u32 {
                    mc.extend([base + o, base + o + 3, base + o + 7]);
                }
                feeds.push(Tensor::u32(vec![4, 3], mc));
            }
            let want = run_kept(&g, &w, &mut store, 0, &feeds).unwrap()[0]
                .indices()
                .unwrap();
            steps.push((feeds, want));
        }
        for settings in runs() {
            if settings.gpu() != Some(Backend::Cuda) {
                continue;
            }
            for paged in [false, true] {
                let mut dev = Device::guess(&settings)
                    .pinned(Pins::all(F32_FORM).kept(if tc_bf16 { BF16_FORM } else { F32_FORM }))
                    .with_compute(if tc_bf16 {
                        Compute::Bf16
                    } else {
                        Compute::Exact
                    });
                dev.kept = if paged { &kept::PAGED16 } else { kept::DENSE };
                let plan = lower(&g, 0, &sz, &dev).unwrap();
                assert!(
                    plan.steps
                        .iter()
                        .any(|s| s.kernel.name() == "fast_qsa_keys_inc"),
                    "expected fast_qsa_keys_inc for mrope={} tc={tc_bf16} paged={paged}",
                    mrope.is_some()
                );
                let mut rt = open(plan.clone(), &settings).unwrap();
                upload_reversed_tables(rt.as_mut(), &plan);
                rt.load(0, w[0].view()).unwrap();
                for (ci, (feeds, want)) in steps.iter().enumerate() {
                    let vs: Vec<_> = feeds.iter().map(Tensor::view).collect();
                    let got = rt.run(&vs).unwrap()[0].indices().unwrap();
                    if !tc_bf16 {
                        assert_eq!(
                            got,
                            *want,
                            "mrope={} paged={paged} step={ci}",
                            mrope.is_some()
                        );
                    } else {
                        assert_eq!(got.len(), want.len());
                    }
                }
            }
        }
    }
}

#[test]
fn fast_qsa_rms_cutoff() {
    // Dimension-order RMS sum preserves top-k cutoff membership on near-ties.
    let (n, dim) = (4usize, 128usize);
    let m = Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, n as u64),
        Dim::fixed(H, 1),
        Dim::fixed(D, dim as u64),
    ]);
    let w = m.weight(
        &[PathSeg::Field("index_k_norm".into())],
        TensorType::new([D], DType::F32),
    );
    let mut ins_m = m
        .entry_many(
            EntryKind::Step,
            &[
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Seqs, Context, H, D], DType::F32),
                },
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Seqs, Context, D], DType::F32),
                },
            ],
        )
        .into_iter();
    let (qm, km) = (ins_m.next().unwrap(), ins_m.next().unwrap());
    let cfg = Qsa {
        compress: 1,
        budget: 1,
        rotary: 0,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let out = m.qsa(cfg, [&qm, &km, &w]);
    let g = m.finish([(Role::Tokens, &out)]);
    let sizes = [(Seqs, 1), (Context, n as u64)];
    let z = 1.0f32 / 8192.0;
    let mut k = vec![0.0f32; n * dim];
    for v in &mut k[..2 * dim] {
        *v = z;
    }
    k[31] = 1.0;
    k[dim] = 1.0;
    let mut q = vec![0.0f32; n * dim];
    for i in 0..n {
        q[i * dim + 32] = 1.0;
    }
    let norm = Tensor::f32(vec![dim], vec![0.0f32; dim]);
    let ins = [
        Tensor::f32(vec![1, n, 1, dim], q),
        Tensor::f32(vec![1, n, dim], k),
    ];
    let want = run(&g, std::slice::from_ref(&norm), 0, &ins).unwrap();
    let want_ids = want[0].indices().unwrap();
    assert_eq!(want_ids, &[0, 1, 1, 1]);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&"fast_qsa_keys") && names.contains(&"fast_qsa_batch"),
            "expected fast_qsa kernels, got {names:?}"
        );
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, norm.view()).unwrap();
        let got = runner.run(&views).unwrap();
        assert_eq!(
            got[0].indices().unwrap(),
            want_ids,
            "RMS sum order changed top-k cutoff membership"
        );
    }
}

#[test]
fn qsa_dense_rows_scoping() {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 1),
        Dim::bounded(Context, 64),
        Dim::bounded(Rows, 32),
        Dim::fixed(Heads, 16),
        Dim::fixed(KvHeads, 1),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(H, 2),
        Dim::fixed(D, 16),
    ]);
    let r = DimExpr::Mul(Box::new(Rows.into()), Box::new(2u64.into()));
    let tok = |shape| Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    };
    let idx = |role| Port {
        role,
        ty: TensorType::new(vec![r.clone()], DType::U32),
    };
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([D], DType::F32),
    );
    let kr_kept = m.kept(TensorType::new([Seqs, Context, D], DType::F32));
    let k_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let v_kept = m.kept(TensorType::new(
        [Seqs, Context, KvHeads, HeadDim],
        DType::F32,
    ));
    let [qi, kr, q, k, v, sl, po] = m.entry(
        EntryKind::Step,
        [
            tok(vec![r.clone(), H.into(), D.into()]),
            tok(vec![r.clone(), D.into()]),
            tok(vec![r.clone(), Heads.into(), HeadDim.into()]),
            tok(vec![r.clone(), KvHeads.into(), HeadDim.into()]),
            tok(vec![r.clone(), KvHeads.into(), HeadDim.into()]),
            idx(Role::Slots),
            idx(Role::Positions),
        ],
    );
    let by = [&sl, &po];
    let kr_all = kr.append(&kr_kept, by);
    let k_all = k.append(&k_kept, by);
    let v_all = v.append(&v_kept, by);
    let cfg = Qsa {
        compress: 4,
        budget: 64,
        rotary: 0,
        theta: 1e4,
        eps: 1e-6,
        ragged: true,
        mrope: None,
        block_cache: None,
    };
    let picked = m.qsa_rows(cfg, [&qi, &kr_all, &kn], by);
    let out = m.attend_rows(
        Mask::Causal,
        1.0 / 16.0,
        [&q, &k_all, &v_all],
        by,
        Some(&picked),
    );
    let g = m.finish([(Role::Logits, &out)]);

    let base = Device::default()
        .on(common::test_platform("cuda", "sm_121", 96 * 1024))
        .with_compute(Compute::Bf16)
        .pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    let sizes = [(Seqs, 1), (Context, 64), (Rows, 16)];
    fn find_qsa(p: &tessera_lower::Plan) -> Option<&tessera_lower::Step> {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "fast_qsa_dense_attend")
    }

    // Plan Rows=16 (not 32) drives g_pack and min_rows scoping.
    let p_def = lower(&g, 0, &sizes, &base).unwrap();
    assert_eq!(find_qsa(&p_def).unwrap().kernel.sizes()[4], 16);

    for (spec, want_pack) in [
        ("fast_qsa_dense_attend:g_pack=4,rows=16..16,chip=sm_121", 4),
        ("fast_qsa_dense_attend:g_pack=4,rows=32..32,chip=sm_121", 16),
        ("fast_qsa_dense_attend:g_pack=4,rows=16..16,chip=sm_89", 16),
    ] {
        let mut d = base.clone();
        d.knobs.parse(spec).unwrap();
        let p = lower(&g, 0, &sizes, &d).unwrap();
        assert_eq!(find_qsa(&p).unwrap().kernel.sizes()[4], want_pack, "{spec}");
    }

    for (spec, want_hit) in [
        (
            "fast_qsa_dense_attend:min_rows=64,rows=16..16,chip=sm_121",
            false,
        ),
        (
            "fast_qsa_dense_attend:min_rows=64,rows=32..32,chip=sm_121",
            true,
        ),
    ] {
        let mut d = base.clone();
        d.knobs.parse(spec).unwrap();
        let p = lower(&g, 0, &sizes, &d).unwrap();
        assert_eq!(find_qsa(&p).is_some(), want_hit, "{spec}");
    }
}
