use crate::{Catalog, Miss};

/// Families come by alias, and picks by memory.
#[test]
fn finds_and_picks() {
    let catalog = Catalog::embedded().unwrap();
    let family = catalog.find("start a Qwen 27B model").unwrap();
    assert_eq!(family.family, "qwen3.8-27b");
    assert!(catalog.find("gemma 3").is_none());
    assert!(catalog.find("").is_none());
    let bytes = family.picks[0].needs.bytes;
    assert!(family.pick(Some("0.4.8"), bytes).is_ok());
    assert!(family.pick(None, bytes).is_ok());
    let low = family.pick(Some("0.4.8"), bytes - 1).err();
    assert_eq!(low, Some(Miss::Memory(bytes)));
    assert_eq!(family.pick(Some("0.0.9"), bytes).err(), Some(Miss::Version));
    // Local families join, a published family of that name wins.
    assert_eq!(catalog.find("ideogram").unwrap().family, "ideogram-4.6-dev");
    let text = r#"{"families":[{"family":"ideogram-4.6-dev","aliases":[],"picks":[]}]}"#;
    let published = Catalog::parse(text).unwrap().with_local();
    let picks: Vec<usize> = published.families.iter().map(|f| f.picks.len()).collect();
    assert_eq!(picks, [0, 1, 1]);
}

/// An unreadable pick is skipped, but not its version gate.
#[test]
fn unreadable_pick_skips() {
    let text = r#"{"families":[{"family":"a","aliases":[],"license":"x","gated":false,"picks":[
        {"recipe":{"name":"a","new_field":1},"needs":{"bytes":1,"arch":"q","tesserax":">=0.5.13"},"tested":[]},
        {"recipe":{"name":"a","weights":{"hf":"o/n@0"}},"needs":{"bytes":2,"arch":"q","tesserax":">=0.4.8"},"tested":[]}]}]}"#;
    let catalog = Catalog::parse(text).unwrap();
    let (pick, recipe) = catalog.families[0].pick(None, 9).unwrap();
    assert_eq!((pick.needs.bytes, recipe.name.as_str()), (2, "a"));
    assert!(catalog.families[0].pick(Some("0.5.12"), 9).is_err());
}

#[test]
fn builtin_recipes_match() {
    let catalog = super::Catalog::embedded().unwrap();
    for (name, text) in super::builtins() {
        let builtin = super::Recipe::parse(text, std::path::Path::new(name)).unwrap();
        let pick = catalog.find(name).unwrap().picks[0].recipe().unwrap();
        assert_eq!(pick.weights, builtin.weights, "{name}");
        assert_eq!(pick.serve, builtin.serve, "{name}");
        assert_eq!(pick.config, builtin.config, "{name}");
        assert_eq!(pick.profile, builtin.profile, "{name}");
        assert_eq!(pick.default_profile, builtin.default_profile, "{name}");
    }
}
