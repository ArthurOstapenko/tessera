//! Metal low-M fused mHC module registration and source helpers.

use tessera_lower::{Backend, Source, prefixed};

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "prp_fast";
        abstract {}
        concrete {}
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[]
    }

    pub fn check(_: &Tree, _: T, _: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        None
    }
}

tessera_lower::kernel_module! {
    file = "hc_mix_metal/mhc/fuse/prp_fast.metal",
    base = base,
    rule = "metal_mhc_prp_fast",
}

pub(crate) fn source(use_nax: bool, entry: &'static str) -> Source {
    let body = prefixed(
        crate::mhc_fuse::MODULE.text(),
        prefixed("\n", MODULE.text()),
    );
    let text = if use_nax {
        prefixed("// tessera:metal4\n", body)
    } else {
        body
    };
    Source::only(Backend::Metal, text, entry)
}
