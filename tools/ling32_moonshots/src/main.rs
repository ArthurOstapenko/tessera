//! CLI runner printing Track 8 exactness and lockstep audits.

use tessera_ling32_moonshots::split_trunk::audit_split_trunk;

fn main() {
    let st_oracle = audit_split_trunk(0x7805_0005, 20, 20, true);
    let st_probe = audit_split_trunk(0x7805_0006, 24, 12, false);
    println!(
        "[3]  Split-Trunk 72L Compact Oracle (M=20, single-pass): match_bailing={}, flushes={}, near_tie_fb={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}, all_pos_logit_diff={:.2e}",
        st_oracle.schedule_matches_bailing,
        st_oracle.top_flushes,
        st_oracle.near_tie_fallbacks,
        st_oracle.token_mismatches,
        st_oracle.max_kda_state_diff,
        st_oracle.max_conv_hist_diff,
        st_oracle.max_mla_kv_diff,
        st_oracle.max_logit_diff
    );
    println!(
        "[3]  Split-Trunk 72L Compact Probe+Rollback (24 tok): flushes={}, rollbacks={}, near_tie_fb={}, tok_err={}, kda_diff={:.2e}, conv_diff={:.2e}, mla_diff={:.2e}, all_pos_logit_diff={:.2e}",
        st_probe.top_flushes,
        st_probe.rollbacks,
        st_probe.near_tie_fallbacks,
        st_probe.token_mismatches,
        st_probe.max_kda_state_diff,
        st_probe.max_conv_hist_diff,
        st_probe.max_mla_kv_diff,
        st_probe.max_logit_diff
    );
}
