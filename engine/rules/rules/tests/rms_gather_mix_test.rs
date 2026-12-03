//! Lowering and parity for fused RMS gather mix.

use tessera_rules as _;

use tessera_graph::DimName::{Experts, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, TensorType};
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

fn check_rms_mix(rows: usize, topk: usize, experts: usize, width: usize, want_steps: &[&str]) {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows.max(8) as u64),
        Dim::fixed(TopK, topk as u64),
        Dim::fixed(Experts, experts as u64),
        Dim::fixed(Hidden, width as u64),
    ]);
    let x_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK, Hidden], DType::F32),
    };
    let id_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK], DType::U32),
    };
    let w_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, TopK], DType::F32),
    };
    let tbl_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Experts, Hidden], DType::F32),
    };
    let [x, ids, w, tbl] = m.entry(EntryKind::Forward, [x_port, id_port, w_port, tbl_port]);
    let out = x.rms(1e-6).mul(&tbl.gather(&ids)).mix(1, &w);
    let g = m.finish([(Role::Logits, &out)]);

    let mut noise = Noise(41 + rows as u64 + width as u64);
    let x_t = draw(vec![rows, topk, width], &mut noise);
    let id_t = Tensor::u32(
        vec![rows, topk],
        (0..rows * topk)
            .map(|i| ((i * 3 + 1) % experts) as u32)
            .collect(),
    );
    let w_t = draw(vec![rows, topk], &mut noise);
    let tbl_t = draw(vec![experts, width], &mut noise);
    let want = run(
        &g,
        &[],
        0,
        &[x_t.clone(), id_t.clone(), w_t.clone(), tbl_t.clone()],
    )
    .unwrap();

    for settings in runs() {
        for (form, tol) in [(F32_FORM, 1e-5f32), (BF16_FORM, 3e-2f32)] {
            let dev = Device::guess(&settings).pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if dev.platform.limits.lanes >= 4 {
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                for &want_step in want_steps {
                    assert!(
                        names.contains(&want_step),
                        "expected {want_step} on {:?}, got {names:?}",
                        dev.platform.backend
                    );
                }
            }
            let mut exe = open(plan, &settings).unwrap();
            let got = exe
                .run(&[x_t.view(), id_t.view(), w_t.view(), tbl_t.view()])
                .unwrap();
            assert!(
                max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol,
                "rows={rows} width={width} form={} backend={:?}",
                form.name(),
                dev.platform.backend
            );
        }
    }
}

#[test]
fn rms_gather_mix_matches() {
    check_rms_mix(4, 4, 8, 64, &["rms_gather_mix"]);
}

#[test]
fn rms_scale_mix_small() {
    check_rms_mix(1, 8, 16, 64, &["rms_mix_scales", "rms_scale_mix"]);
    check_rms_mix(2, 8, 16, 8192, &["rms_mix_scales", "rms_scale_mix"]);
}
