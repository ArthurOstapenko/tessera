//! Metal fused mHC module registration and source helpers.

use tessera_lower::{Backend, Source, prefixed};

mod base {
    use crate::hc_mix_metal::mhc::propose_mhc;
    use tessera_lower::module::{Target, Tune as RawTune};
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "mhc_fuse";
        abstract {}
        concrete {}
    }

    pub const EMPTY: Tune = Tune(RawTune([]));

    const fn required(_: &Port) -> &'static [&'static str] {
        &[]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let _ = port.tune(&tree.knobs, &Target::NONE);
        propose_mhc(tree, at).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "hc_mix_metal/mhc/mhc_fuse.metal",
    base = base,
    rule = "metal_mhc",
}

pub(crate) fn source(entry: &'static str) -> Source {
    PORT.source(base::EMPTY, entry)
}

pub(crate) fn m4_source(entry: &'static str) -> Source {
    let Source::Fixed { text, .. } = source(entry) else {
        unreachable!()
    };
    Source::only(
        Backend::Metal,
        prefixed("// tessera:metal4\n", text[Backend::Metal]),
        entry,
    )
}
