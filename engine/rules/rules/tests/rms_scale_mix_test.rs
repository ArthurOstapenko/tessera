//! Lowering and multi-rank EP parity for fused gather in `rms_scale_mix`.

use tessera_rules as _;

use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, Op, PathSeg, Placement, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

#[test]
fn rms_scale_fuses_gather() {
    let (rows, topk, experts, width) = (2usize, 8usize, 16usize, 64usize);
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let port = |ty| Port {
        role: Role::Tokens,
        ty,
    };
    let [x, ids, w] = m.entry(
        EntryKind::Forward,
        [
            port(TensorType::new([Rows, TopK, Hidden], DType::F32)),
            port(TensorType::new([Rows, TopK], DType::U32)),
            port(TensorType::new([Rows, TopK], DType::F32)),
        ],
    );
    let seg = [PathSeg::Field("expert_norm".into())];
    let tbl = m.weight(&seg, TensorType::new([Experts, Hidden], DType::F32));
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let base = m.finish([(Role::Logits, &out)]);
    let mut sharded = base.clone();
    sharded.weights[0].ty.placement = Placement::split(0);
    for n in &mut sharded.nodes {
        if n.op == Op::Weight(0) {
            n.ty.placement = Placement::split(0);
        }
    }

    let mut noise = Noise(91);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    // Row 0 skips rank 0, row 1 hits all ranks.
    let id_t = Tensor::u32(
        vec![rows, topk],
        vec![4, 5, 6, 7, 8, 9, 12, 15, 0, 1, 5, 6, 9, 10, 13, 14],
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &base,
        std::slice::from_ref(&tbl_t),
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone()],
    )
    .unwrap();
    let want_f = want[0].floats().unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let mut sum = vec![0.0f32; rows * width];
            for rank in 0..4u32 {
                let dev = Device::guess(&settings)
                    .pinned(Pins::all(form))
                    .ranked(vec![0; 4])
                    .as_rank(rank);
                let plan = lower(&sharded, 0, &[(Rows, rows as u64)], &dev).unwrap();
                if dev.platform.limits.lanes >= 4 {
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert!(names.contains(&"rms_mix_scales"), "got {names:?}");
                    assert!(names.contains(&"rms_scale_mix"), "got {names:?}");
                    assert!(
                        !names.iter().any(|n| n.contains("gather")),
                        "gather should be fused, got {names:?}"
                    );
                }
                let mut exe = open(plan, &settings).unwrap();
                exe.load(0, tbl_t.view()).unwrap();
                let got = exe.run(&[x_t.view(), id_t.view(), w_t.view()]).unwrap();
                for (acc, &v) in sum.iter_mut().zip(got[0].floats().unwrap()) {
                    *acc += v;
                }
            }
            let diff = max_abs_diff(&sum, want_f);
            assert!(diff < tol, "form={} diff={diff:e}", form.name());
        }
    }
}
