//! Metal low-M fused mHC module registration and source helpers.

use tessera_lower::{Backend, Source, prefixed};

crate::mhc_fuse::mhc_source_base!("prp_fast", |_, _| None);

tessera_lower::kernel_module! {
    file = "hc_mix_metal/mhc/fuse/prp_fast.metal",
    base = base,
    rule = "metal_mhc_prp_fast",
}

pub(crate) fn source(use_nax: bool, entry: &'static str) -> Source {
    let Source::Fixed { text, .. } = PORT.source(base::EMPTY, entry) else {
        unreachable!()
    };
    let body = prefixed(
        crate::mhc_fuse::MODULE.text(),
        prefixed("\n", text[Backend::Metal]),
    );
    let text = if use_nax {
        prefixed("// tessera:metal4\n", body)
    } else {
        body
    };
    Source::only(Backend::Metal, text, entry)
}
