//! XMX prefill route, pack and lowering checks.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis as _;
use tessera_intel_trellis::testutil as tu;
use tessera_linear as _;
use tessera_lower::form::F32_FORM;
use tessera_lower::form::{Pins, named};
use tessera_lower::{Device, explain, lower};
use tessera_testkit::graphs::{linear, picked_trellis};

/// The B70 with one picked weight form pinned.
fn picked_dev(form: &str) -> Device {
    let pins = Pins::default().pin("w", named(form).expect("a trellis form"));
    Device::default().on(tu::b70(64 << 30)).pinned(pins)
}

macro_rules! harness_test {
    ($($name:ident),+ $(,)?) => {
        $(
            #[test]
            fn $name() {
                tu::$name();
            }
        )+
    };
}

harness_test!(
    prefill_build_fits,
    prefill_plain_mix_off,
    prefill_prep1_fits,
    prefill_rot_pack,
    prefill_source_mix,
    prefill_te4m3_guarded,
    prefill_te4m3_parity,
    route_build_fits,
    route_meta_serial,
    route_order_stable,
    route_source_parallel,
    unturned_scale_parity,
);

#[test]
fn route_launch_shape() {
    let g = picked_trellis([8, 4, 2048, 4096], true, true, 0);
    let dev = picked_dev("trellis_mix_pmcgx");
    let plan = lower(&g, 0, &[(Rows, 512)], &dev).expect("a plan");
    tu::check_route_launch(&plan);
}

/// Short rows and missed half-widths keep the plain path.
#[test]
fn dense_unturned_rows() {
    for (form, rows, want) in [
        ("trellis_k4_pmul1x", 512u64, true),
        ("trellis_k4_pmul1x", 200, false),
        ("trellis_k1p5_pmul1x_f16", 512, false),
        ("trellis_k4p5_pmul1x_f16", 512, false),
    ] {
        let g = linear(&[Dim::bounded(Rows, 1024)], 4096, 1408);
        let pins = Pins::all(named(form).expect("a form"));
        let pins = pins.activations(F32_FORM).outputs(F32_FORM);
        let dev = Device::default().on(tu::b70(64 << 30)).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("a plan");
        tu::check_dense_unturned(&tu::names_of(&plan), rows, want);
    }
}

/// GLM-5.3-Flash TP4: 72 rank experts, top_k 8, both hidden/ffn orders.
const GLM_SHAPES: [[u64; 4]; 2] = [[72, 8, 4096, 2048], [72, 8, 2048, 4096]];

/// The plain and mix books, both families GLM ships.
const GLM_FORMS: [&str; 4] = [
    "trellis_k2",
    "trellis_k2_pmcgx",
    "trellis_mix",
    "trellis_mix_pmcgx",
];

#[test]
fn glm_prefill_xmx() {
    for dims in GLM_SHAPES {
        for form in GLM_FORMS {
            for post in [0u32, 1] {
                let (g, dev) = (picked_trellis(dims, false, true, post), picked_dev(form));
                let plan = lower(&g, 0, &[(Rows, 512)], &dev).expect("a plan");
                tu::check_glm_prefill(&plan, form, post);
                if post == 0 {
                    let report = explain(&g, 0, &[(Rows, 512)], &dev).expect("a report");
                    let text = report.format(10);
                    assert!(!report.has_fallbacks(), "{dims:?} {form}: {text}");
                }
            }
        }
    }
}

#[test]
fn pair_prefill_gate() {
    let g = picked_trellis([72, 8, 4096, 2048], false, true, 0);
    let check = |rows: u64, knob: Option<&str>, want_pair: bool| {
        let mut dev = picked_dev("trellis_mix_pmcgx");
        if let Some(k) = knob {
            dev.knobs.parse(k).expect("knob");
        }
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("a plan");
        let pre = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_ptr_pre")
            .expect("intel_ptr_pre");
        assert_eq!(pre.kernel.needs().group_bytes, 32768);
        assert_eq!(
            tu::intel_src(&pre.kernel.source()).contains("#define PRE_PAIR 1"),
            want_pair,
            "rows={rows} knob={knob:?}"
        );
    };
    check(64, None, true);
    check(32, None, false);
    check(64, Some("intel_picked_trellis_prefill:pair=0"), false);
}
