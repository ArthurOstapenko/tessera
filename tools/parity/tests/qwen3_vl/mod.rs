//! Qwen3-VL-Embedding vision tower and packed text embedding backbone.

use tessera_models::qwen3_vl::{Config, text_program, vision_program};
use tessera_parity::{Spec, suite};
use tessera_trace::Composite::{Attention, Mlp};
use tessera_trace::{Graph, Linear};

mod vision {
    use super::*;

    fn release() -> Graph {
        vision_program::<Linear>(&Config::qwen3_vl_2b(1, 2048, 256).vision)
    }

    const SPEC: Spec = Spec {
        name: "qwen3_vl_vision",
        regions: &[(Attention, 24), (Mlp, 24)],
        ..Spec::new(release, 406_957_056)
    };

    suite!("qwen3_vl_vision", SPEC);
}

mod text {
    use super::*;

    fn release() -> Graph {
        text_program::<Linear>(&Config::qwen3_vl_2b(1, 2048, 256).text)
    }

    const SPEC: Spec = Spec {
        name: "qwen3_vl_text",
        regions: &[(Attention, 28), (Mlp, 28)],
        ..Spec::new(release, 1_720_574_976)
    };

    suite!("qwen3_vl_text", SPEC);
}
