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
    let none: crate::Builtin = |_| None;
    assert!(family.pick(Some("0.4.8"), bytes, none, None).is_ok());
    assert!(family.pick(None, bytes, none, None).is_ok());
    let low = family.pick(Some("0.4.8"), bytes - 1, none, None).err();
    assert_eq!(low, Some(Miss::Memory(bytes)));
    let old = family.pick(Some("0.0.9"), bytes, none, None).err();
    assert_eq!(old, Some(Miss::Version));
    // Local families join, a published family of that name wins.
    assert_eq!(catalog.find("ideogram").unwrap().family, "ideogram-4.6-dev");
    let text = r#"{"families":[{"family":"ideogram-4.6-dev","aliases":[],"picks":[]}]}"#;
    let published = Catalog::parse(text).unwrap().with_local().unwrap();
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
    let family = &catalog.families[0];
    let (pick, recipe) = family.pick(None, 9, |_| None, None).unwrap();
    assert_eq!((pick.needs.bytes, recipe.name.as_str()), (2, "a"));
    assert!(family.pick(Some("0.5.12"), 9, |_| None, None).is_err());
}

/// A pick needs the bytes of its resolved profile.
#[test]
fn picks_by_profile_bytes() {
    let text = r#"{"families":[{"family":"a","aliases":[],"picks":[{"recipe":{"name":"a",
        "weights":{"hf":"o/n@0"},"profile":{"big":{"filter":{"min_vram_gib":30}}}},
        "needs":{"bytes":9,"profiles":{"big":4},"tesserax":">=0.4.8"},"tested":[]}]}]}"#;
    let catalog = Catalog::parse(text).unwrap();
    let (family, mut host) = (&catalog.families[0], crate::Host::default());
    let mut pick = |gib: u64| {
        host.vram_bytes = gib << 30;
        family.pick(None, 5, |_| None, Some(&host)).err()
    };
    assert_eq!((pick(31), pick(24)), (None, Some(Miss::Memory(9))));
}
