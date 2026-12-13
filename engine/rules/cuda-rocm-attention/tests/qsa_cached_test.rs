//! CUDA cached QSA block-key cache and RMS cutoff parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_qsa as _;

mod common;
use common::{f32_port, u32_port, upload_tables};

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, PathSeg, Port, Qsa, QsaMrope, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Pins, Settings, kept, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

const H: DimName = DimName::named("IndexHeads");
const D: DimName = DimName::named("IndexDim");

fn cuda_runs() -> impl Iterator<Item = Settings> {
    runs()
        .into_iter()
        .filter(|s| s.gpu() == Some(Backend::Cuda))
}

#[test]
fn fast_qsa_cached_parity() {
    const IBD: DimName = DimName::named("IndexBlockDim");
    let inter = Some(QsaMrope {
        sections: [12, 10, 10],
        interleaved: true,
    });
    for (mrope, tc_bf16) in [(None, false), (inter, false), (inter, true)] {
        let cfg = Qsa {
            mrope,
            ..common::qsa_cfg(4, 16, 64)
        };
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
        let mut ports = vec![
            f32_port(&[Rows, H, D]),
            f32_port(&[Rows, D]),
            u32_port(Role::Slots, &[Rows]),
            u32_port(Role::Positions, &[Rows]),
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
        let (kv, compute) =
            [(F32_FORM, Compute::Exact), (BF16_FORM, Compute::Bf16)][usize::from(tc_bf16)];
        for settings in cuda_runs() {
            for paged in [false, true] {
                let mut dev = Device::guess(&settings)
                    .pinned(Pins::all(F32_FORM).kept(kv))
                    .with_compute(compute);
                dev.kept = if paged { &kept::PAGED16 } else { kept::DENSE };
                let plan = lower(&g, 0, &sz, &dev).unwrap();
                let tag = (mrope.is_some(), tc_bf16, paged);
                assert!(common::has_step(&plan, "fast_qsa_keys_inc"), "{tag:?}");
                let mut rt = open(plan.clone(), &settings).unwrap();
                upload_tables(rt.as_mut(), &plan, true);
                rt.load(0, w[0].view()).unwrap();
                for (ci, (feeds, want)) in steps.iter().enumerate() {
                    let got = common::run_step(rt.as_mut(), feeds).indices().unwrap();
                    assert_eq!(got.len(), want.len());
                    assert!(tc_bf16 || got == *want, "{tag:?} step={ci}");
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
    let [qm, km] = m.entry(
        EntryKind::Step,
        [
            f32_port(&[Seqs, Context, H, D]),
            f32_port(&[Seqs, Context, D]),
        ],
    );
    let out = m.qsa(common::qsa_cfg(1, 1, 0), [&qm, &km, &w]);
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
    for settings in cuda_runs() {
        let dev = Device::guess(&settings).pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &sizes, &dev).unwrap();
        assert!(common::has_step(&plan, "fast_qsa_keys"));
        assert!(common::has_step(&plan, "fast_qsa_batch"));
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, norm.view()).unwrap();
        let got = runner.run(&views).unwrap();
        assert_eq!(got[0].indices().unwrap(), want_ids);
    }
}
