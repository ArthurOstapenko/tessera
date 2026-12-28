//! Dense pair decode knob: kernel text selection and resolution.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_lower::form::{F32_FORM, named};
use tessera_lower::module::Target;
use tessera_lower::{Device, Knobs, Pins, lower};
use tessera_testkit::graphs::linear;

use crate::decode::DenseTune;
use crate::dense_meta;
use crate::testutil::{b70_preset, intel_src, other_intel};

/// Books and rows the kernel's pair guard admits.
fn pair_fast(book: u32, rows: usize) -> bool {
    book == 2 || (book == 0 && rows == 1)
}

/// Whether the kernel text takes the paired path.
fn selects_pair(text: &str, book: u32, rows: usize) -> bool {
    let guard = "#if TRELLIS_PAIR_DECODE && TRELLIS_PAIR_FAST(TRELLIS_BOOK, TRELLIS_ROWS)";
    assert!(text.contains(guard), "the pair guard is missing");
    let on = text.contains("#define TRELLIS_PAIR_DECODE 1u");
    assert!(
        on || text.contains("#define TRELLIS_PAIR_DECODE 0u"),
        "the knob define is missing"
    );
    on && pair_fast(book, rows)
}

/// Dense source text of a one-row plan on `plat`.
fn plan_text(plat: tessera_lower::Platform) -> String {
    let form = named("trellis_k4_pmcgx").expect("a trellis form");
    let pins = Pins::all(form).activations(F32_FORM).outputs(F32_FORM);
    let dev = Device::default()
        .on(plat)
        .pinned(pins)
        .favoring("intel_trellis_mma");
    let g = linear(&[Dim::bounded(Rows, 16)], 2560, 128);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("a plan");
    plan.steps
        .iter()
        .map(|s| intel_src(&s.kernel.source()).to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Knob off pairs nothing. Knob on pairs fast entries.
#[test]
fn pair_decode_kernel_path() {
    for k2 in [4u32, 6, 8] {
        for book in 0..5u32 {
            for rows in [1usize, 2, 4, 8, 16] {
                for tile_read in 0..=1usize {
                    let at = format!("k2={k2} book={book} rows={rows} tile_read={tile_read}");
                    let off = dense_meta(k2, book, rows, 1, tile_read, 0, false).0;
                    assert!(!selects_pair(off, book, rows), "knob off pairs {at}");
                    let on = dense_meta(k2, book, rows, 1, tile_read, 1, false).0;
                    assert_eq!(selects_pair(on, book, rows), pair_fast(book, rows), "{at}");
                }
            }
        }
    }
    let k = Knobs::default();
    let at = |chip: &'static str| Target { rows: 1, chip };
    assert_eq!(DenseTune::at(&k, at("0xe20b")).pair_decode(), 0);
    assert_eq!(DenseTune::at(&k, at("0xe223")).pair_decode(), 1);
    assert!(plan_text(b70_preset()).contains("#define TRELLIS_PAIR_DECODE 1u"));
    assert!(plan_text(other_intel()).contains("#define TRELLIS_PAIR_DECODE 0u"));
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::set_var("TESSERA_DISABLE_TRELLIS_PAIR_DECODE", "1") };
    let killed = plan_text(b70_preset());
    // SAFETY: nextest runs each test in its own process.
    unsafe { std::env::remove_var("TESSERA_DISABLE_TRELLIS_PAIR_DECODE") };
    assert!(killed.contains("#define TRELLIS_PAIR_DECODE 0u"));
}
