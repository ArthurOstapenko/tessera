//! Ranked opens inside an offline check session.

use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_lower::Plan;
use tessera_run::Run;
use tessera_run_rank::Rank;
use tessera_run_rank::testing::Scripted;

#[test]
fn ranked_open_checks_offline() {
    let _session = tessera_run::check::start("sm_121").unwrap();
    let ranked_plan = Plan {
        ranks: 2,
        ..Plan::default()
    };
    let gpu_settings = Settings {
        backend: Pick::Gpu(Backend::Cuda),
        ..Settings::default()
    };
    let ranked = Rank::open(ranked_plan, &gpu_settings, Scripted::quiet(2)).unwrap();
    assert!(ranked.device().contains("offline check"));
}
