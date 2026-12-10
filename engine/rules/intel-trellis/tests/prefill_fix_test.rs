//! Dense bf16 prefill emission, barrier and ocloc guards.

use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_intel_trellis as _;
use tessera_intel_trellis::testutil as tu;
use tessera_lower::form::{BF16_FORM, Pins, named};
use tessera_lower::{Device, lower};
use tessera_testkit::graphs::{turned, with_bf16_x};

/// One dense prefill plan and its `intel_ptr_pre` step index.
fn pre_step(form_name: &str) -> (tessera_lower::Plan, usize) {
    let g = with_bf16_x(turned(&[Dim::bounded(Rows, 1024)]));
    let form = named(form_name).expect("form");
    let pins = Pins::default()
        .pin("w", form)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::default().on(tu::b70_preset()).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).expect("plan");
    let idx = plan
        .steps
        .iter()
        .position(|s| s.kernel.name() == "intel_ptr_pre")
        .expect("intel_ptr_pre step");
    (plan, idx)
}

#[test]
fn dense_bf16_emits() {
    for form_name in ["trellis_k4_pmcgx", "trellis_k4"] {
        let (plan, idx) = pre_step(form_name);
        tu::check_bf16_emit(&plan, idx, form_name);
    }
}

#[test]
fn prefill_rot_pack_matches() {
    tu::prefill_rot_pack_matches();
}

#[test]
#[allow(clippy::disallowed_methods, reason = "scratch dir for ocloc check")]
fn prefill_wt_barrier() {
    let ok = tu::ocloc_ready();
    let dir = std::env::temp_dir().join(format!("tessera-prefill-fix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for form_name in ["trellis_k4_pmcgx", "trellis_k4"] {
        let (plan, idx) = pre_step(form_name);
        let src = tu::intel_src(&plan.steps[idx].kernel.source());
        tu::check_wt_barrier(src, form_name);
        if ok {
            tu::ocloc_check(&dir.join(form_name), form_name, src);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[allow(clippy::disallowed_methods, reason = "scratch dir for ocloc check")]
fn prefill_book_matrix() {
    if !tu::ocloc_ready() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("tessera-prefill-book-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for k2 in [4u32, 6] {
        for book in [2u32, 3, 4] {
            let text = tu::book_source(k2, book);
            tu::ocloc_check(
                &dir.join(format!("k{k2}b{book}")),
                &format!("k2 {k2} book {book}"),
                &text,
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
