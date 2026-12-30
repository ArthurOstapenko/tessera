//! Metal low-M fused mHC module registration and source helpers.

use tessera_lower::{Backend, Source, prefixed};

mod base {
    use tessera_lower::module::{Target, Tune as RawTune};
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "prp_fast";
        abstract {}
        concrete {}
    }

    pub const EMPTY: Tune = Tune(RawTune([]));

    const fn required(_: &Port) -> &'static [&'static str] {
        &[]
    }

    pub fn check(tree: &Tree, _: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let _ = port.tune(&tree.knobs, &Target::NONE);
        None
    }
}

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
