use crate::watch_args::{build_options, build_recipe, parse_watch};
use tessera_lower::Pins;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_testkit::scratch;

/// A recipe's named kept form beats the family's pin.
#[test]
fn recipe_kept_wins() {
    let dir = scratch(&format!("watch-kept-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let toml = "name = \"kept\"\n[weights]\npath = \"w\"\n[lower.pins]\nkept = \"f32\"\n";
    std::fs::write(dir.join("recipe.toml"), toml).unwrap();
    let recipe = dir.to_str().unwrap();
    let argv = ["out", "gemm", "4", "8", "8", "--recipe", recipe].map(String::from);
    let parsed = parse_watch(&argv).unwrap();
    let settings = tessera_run_device::testing::host();
    let (opts, _, _) = build_options(&parsed, &settings, true).unwrap();
    let family = Pins::all(F32_FORM).kept(BF16_FORM);
    let lowered = build_recipe(&opts, Some(family), None, &parsed);
    assert_eq!(lowered.pins.kept.name(), "f32");
    let _ = std::fs::remove_dir_all(&dir);
}
