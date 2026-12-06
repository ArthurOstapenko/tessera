//! Selection and GPU parity tests for native ROCm QSA kernels.

use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Qsa, QsaMrope, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::Model;

fn build_rocm_qsa(mrope: Option<QsaMrope>) -> Graph {
    let (h, d, bd) = (
        DimName::named("H"),
        DimName::named("D"),
        DimName::named("B"),
    );
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 96),
        Dim::bounded(Rows, 16),
        Dim::fixed(h, 4),
        Dim::fixed(d, 128),
        Dim::fixed(bd, 32),
    ]);
    let mut spec = vec![
        (Role::Tokens, TensorType::new([Rows, h, d], DType::F32)),
        (Role::Tokens, TensorType::new([Rows, d], DType::F32)),
        (Role::Slots, TensorType::new([Rows], DType::U32)),
        (Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    if mrope.is_some() {
        spec.push((
            Role::Positions,
            TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
        ));
    }
    let ports: Vec<Port> = spec
        .into_iter()
        .map(|(role, ty)| Port { role, ty })
        .collect();
    let e = m.entry_many(EntryKind::Step, &ports);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([d], DType::F32),
    );
    let route = [&e[2], &e[3]];
    let k_kept = e[1].append(
        &m.kept(TensorType::new([Seqs, Context, d], DType::F32)),
        route,
    );
    let mr_kept = e.get(4).map(|mr| {
        let ty = TensorType::new(vec![Seqs.into(), Context.into(), 3u64.into()], DType::U32);
        mr.append(&m.kept(ty), route)
    });
    let bk = m.kept(TensorType::new([Seqs, Context, bd], DType::F32));
    let op = Qsa {
        compress: 4,
        budget: 16,
        rotary: 64,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope,
        block_cache: None,
    };
    let ids = m.qsa_rows_mrope_cached(op, [&e[0], &k_kept, &kn], route, mr_kept.as_ref(), &bk);
    m.finish([(Role::Keys, &ids)])
}

fn lcg_f32(shape: Vec<usize>, state: &mut u64) -> Tensor {
    let mut out = Vec::with_capacity(shape.iter().product());
    for _ in 0..out.capacity() {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        out.push((((*state >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.8);
    }
    Tensor::f32(shape, out)
}

#[test]
fn rocm_qsa_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let inter = Some(QsaMrope {
        sections: [12, 10, 10],
        interleaved: true,
    });
    for (mrope, rows) in [(None, 4usize), (inter, 4), (inter, 12)] {
        let g = build_rocm_qsa(mrope);
        let dims = [(Context, 48), (Rows, rows as u64)];
        let probe = lower(&g, 0, &dims, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = Device::default()
            .on(plat)
            .pinned(Pins::default().kept(F32_FORM));
        let plan = lower(&g, 0, &dims, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "rocm_qsa"));

        let mut seed = 0x95A0_1234u64;
        let kn_t = lcg_f32(vec![128], &mut seed);
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, kn_t.view()).unwrap();
        let mut store = Store::default();

        let steps = if rows == 4 { 16usize } else { 6usize };
        for step in 0..steps {
            let slots: Vec<u32> = (0..rows).map(|r| (r % 2) as u32).collect();
            let pos: Vec<u32> = (0..rows)
                .map(|r| (step * (rows / 2) + r / 2) as u32)
                .collect();
            let mut inputs = vec![
                lcg_f32(vec![rows, 4, 128], &mut seed),
                lcg_f32(vec![rows, 128], &mut seed),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos.clone()),
            ];
            if mrope.is_some() {
                let mr: Vec<u32> = pos.iter().flat_map(|&p| [p, p + 1, p + 2]).collect();
                inputs.push(Tensor::u32(vec![rows, 3], mr));
            }
            let want = run_kept(&g, std::slice::from_ref(&kn_t), &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            assert_eq!(
                got.indices().unwrap(),
                want[0].indices().unwrap(),
                "rocm_qsa mismatch mrope={} rows={rows} step={step}",
                mrope.is_some()
            );
        }
    }
}
