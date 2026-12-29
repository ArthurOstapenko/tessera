//! Verifies KV Hadamard 256, Bent flips, and MSE scale parity.
use tessera_attention as _;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::{Compute, Device, Pins, View, lower};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Port};
use tessera_views as _;

fn kv_graph(dim: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 32),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, dim),
        Dim::bounded(Rows, 16),
    ]);
    let mk_p = |role, ty| Port { role, ty };
    let qp = mk_p(
        Role::Tokens,
        TensorType::new([Rows, Heads, HeadDim], DType::F32),
    );
    let kvp = mk_p(
        Role::Tokens,
        TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    );
    let up = |r| mk_p(r, TensorType::new([Rows], DType::U32));
    let k = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (ks, vs) = (m.kept(k.clone()), m.kept(k));
    let ports = [qp, kvp.clone(), kvp, up(Role::Slots), up(Role::Positions)];
    let i = m.entry_many(EntryKind::Step, &ports);
    let (ka, va) = (
        i[1].append(&ks, [&i[3], &i[4]]),
        i[2].append(&vs, [&i[3], &i[4]]),
    );
    let out = m.attend_rows(Mask::Causal, 0.125, [&i[0], &ka, &va], [&i[3], &i[4]], None);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kv_rad_wht_parity() {
    let (mut draws, st) = (Noise(0x51a7_4201), host());
    let cases: &[(&'static dyn Stored, usize, &str, f32)] = &[
        (NVFP4_FORM, 128, "kv:rot=1,kv:mse_scale=1", 0.35),
        (
            NVFP4_FORM,
            256,
            "kv:rot=2,kv:wht_block=256,kv:rad=1,kv:mse_scale=2",
            0.35,
        ),
        (
            INT4_FORM,
            256,
            "kv:wht_block=256,kv:rad=1,kv:mse_scale=2",
            0.35,
        ),
        (FP8_FORM, 128, "kv:rot=4,kv:rad=1", 0.12),
        (FP8_FORM, 256, "kv:rot=3,kv:wht_block=256,kv:rad=1", 0.12),
    ];
    for &(kv, dim, spec, tol) in cases {
        let g = kv_graph(dim as u64);
        let mut dev = Device::guess(&st)
            .with_compute(Compute::Exact)
            .pinned(Pins::all(F32_FORM).kept(kv));
        for p in spec.split(',') {
            dev.knobs.parse(p).unwrap();
        }
        let pl = lower(&g, 0, &[(Context, 32), (Rows, 4)], &dev).unwrap();
        let mut mk = |s: &[usize]| {
            let n = s.iter().product();
            Tensor::f32(s.to_vec(), (0..n).map(|_| draws.draw()).collect())
        };
        let ins = [
            mk(&[4, 4, dim]),
            mk(&[4, 2, dim]),
            mk(&[4, 2, dim]),
            Tensor::u32(vec![4], vec![0, 0, 1, 1]),
            Tensor::u32(vec![4], vec![0, 1, 0, 1]),
        ];
        let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
        let want = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
        let got = open(pl, &st).unwrap().run(&vs).unwrap().remove(0);
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < tol);
    }
}
