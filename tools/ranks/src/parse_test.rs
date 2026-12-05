//! Checks `--backend` against the `TESSERA_BACKEND` names.

use super::parse;
use tessera_lower::Pick;

#[test]
fn backend_names() {
    let pick = |v: &str| {
        let given = ["--shm", "x", "--ranks", "1", "--backend", v];
        parse(given.map(String::from).into_iter()).map(|a| a.backend)
    };
    assert_eq!(pick("host"), Some(Some(Pick::Host)));
    assert_eq!(pick("cpu"), Some(Some(Pick::Cpu)));
    assert_eq!(pick("hsot"), None);
}
