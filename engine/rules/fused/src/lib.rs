//! DSL fused row kernels: norm, rotation, scatter and mix.

pub(crate) use tessera_lower::plan_target;

mod adaln;
mod axes_rope;
mod group_norm;
mod hadamard_scale;
mod hc;
mod kv_norm_scatter;
mod multi_rope;
mod post_norm_add;
mod resid_gate;
mod rms_gather_mix;
mod rms_scale_mix;
mod split_glu;
mod table_rope;
pub use hc::{match_hc_head, match_hc_pre};
pub use resid_gate::match_resid_gate;
