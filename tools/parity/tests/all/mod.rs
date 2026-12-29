#[cfg(test)]
mod norm_gate_test;
#[cfg(test)]
mod wants_test;

use std::path::Path;
use tessera_engine::keys::{Keys, Offered};
use tessera_engine::wasm::Module;
use tessera_recipe::Recipe;

/// The value `read` takes from `json`. Each key must resolve.
pub fn read_config<C>(json: &str, read: impl FnOnce(&mut Keys) -> C) -> C {
    let offers = [Offered::parse("config.json", json).unwrap()];
    let mut keys = Keys::new(&offers);
    let config = read(&mut keys);
    keys.finish().unwrap();
    config
}

/// The example recipe `name`.
pub fn recipe(name: &str) -> Recipe {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes");
    tessera_recipe::v2::read(&dir.join(name)).unwrap()
}

/// The recipe's module, built to wasm.
pub fn module(name: &str) -> Module {
    let cache = tessera_testkit::scratch("recipes");
    let bytes = recipe(name).module_bytes(Some(&cache)).unwrap().unwrap();
    Module::open(&bytes).unwrap()
}
