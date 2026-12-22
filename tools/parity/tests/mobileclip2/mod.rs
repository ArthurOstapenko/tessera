//! MobileCLIP2-B graph parity specification.

use tessera_models::mobileclip2::{Config, PARAMETERS, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Graph;

fn small() -> Graph {
    program(&Config::small())
}

fn release() -> Graph {
    program(&Config::release())
}

const SPEC: Spec = Spec {
    name: "mobileclip2",
    small: Some(small),
    ..Spec::new(release, PARAMETERS)
};

suite!("mobileclip2", SPEC);
