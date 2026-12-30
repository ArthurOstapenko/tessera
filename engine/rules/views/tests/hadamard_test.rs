//! Parity and narrow-form lowering checks for Walsh-Hadamard transform.

use tessera_kernels as _;
use tessera_views as _;

use std::slice::from_ref;
use tessera_graph::Dim;
use tessera_graph::DimName::{Hidden, Rows};
use tessera_interp::run;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::unary;

#[test]
fn hadamard_narrow_matches_cpu() {
    // Double transform creates an internal activation edge for narrow pins.
    let dims = vec![Dim::bounded(Rows, 512), Dim::fixed(Hidden, 512)];
    let g = unary(dims, [Rows, Hidden], |x| x.hadamard(128).hadamard(128));
    let x = Noise(42).tensor(vec![4, 512]);
    let want = run(&g, &[], 0, from_ref(&x)).unwrap();
    let forms: [(&'static dyn Stored, f32); 3] =
        [(F32_FORM, 1e-4), (BF16_FORM, 5e-2), (FP8_FORM, 5e-1)];
    for settings in runs() {
        for (form, tol) in forms {
            let pins = Pins::default().activations(form);
            let dev = Device::guess(&settings).pinned(pins);
            let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
            let names = names(&plan);
            if settings.gpu().is_some() {
                assert_eq!(names, ["hadamard", "hadamard"], "{form:?}: {names:?}");
            }
            let diff = gap(plan, &settings, &[], from_ref(&x), &want);
            assert!(diff < tol, "{form:?} {:?}: diff={diff}", settings.backend);
        }
    }
}
