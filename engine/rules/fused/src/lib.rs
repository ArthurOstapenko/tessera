//! DSL fused row kernels: norm, rotation, scatter and mix.

pub(crate) use tessera_lower::plan_target;

mod kv_norm_scatter;
