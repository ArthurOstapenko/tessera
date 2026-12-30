//! Verifies KV Hadamard 256, Bent flips, and MSE scale parity.
use tessera_attention as _;
use tessera_graph::Dim;
use tessera_graph::DimName::{Context, Rows};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::run_floats;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::gqa_attend_rows;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_views as _;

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
        let g = gqa_attend_rows(&[Dim::bounded(Rows, 16)], [4, 2, dim as u64], 32, 2);
        let mut dev = Device::guess(&st)
            .with_compute(Compute::Exact)
            .pinned(Pins::all(F32_FORM).kept(kv));
        for p in spec.split(',') {
            dev.knobs.parse(p).unwrap();
        }
        let pl = lower(&g, 0, &[(Context, 32), (Rows, 4)], &dev).unwrap();
        let ins = [
            draws.tensor(vec![4, 4, dim]),
            draws.tensor(vec![4, 2, dim]),
            draws.tensor(vec![4, 2, dim]),
            Tensor::u32(vec![4], vec![0, 0, 1, 1]),
            Tensor::u32(vec![4], vec![0, 1, 0, 1]),
        ];
        let want = run_kept(&g, &[], &mut Store::default(), 0, &ins).unwrap();
        let got = run_floats(pl, &st, &[], &ins);
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < tol);
    }
}
