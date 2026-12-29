use super::release;
use crate::all::read_config;
use tessera_models::gemma4::{Config, program};
use tessera_trace::Linear;

#[test]
fn read_matches_release() {
    let Some(dir) = tessera_testkit::reference("gemma4") else {
        return;
    };
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let graph = read_config(&text, |k| program::<Linear>(&Config::read(k, 1, 1024)));
    assert_eq!(graph.to_json(), release().to_json());
}
