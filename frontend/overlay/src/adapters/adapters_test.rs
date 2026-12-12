use super::*;
use tessera_testkit::Scratch;

#[test]
fn catalog_versions() {
    let dir = Scratch::new("lora-library");
    let file = dir.join("line.safetensors");
    fs::write(&file, b"one").unwrap();
    let catalog = Catalog::open(&dir).unwrap();
    let pick = |name: &str, scale| Choice {
        name: name.into(),
        scale,
        revision: None,
    };
    let choose = |v: &[Choice]| catalog.select(v, Policy::Dynamic);
    let line = pick("line", 0.75);
    assert_eq!(catalog.names().unwrap(), ["line"]);
    assert!(choose(&[pick("../line", 1.)]).is_err());
    assert!(choose(&[line.clone(), line.clone()]).is_err());
    assert!(choose(&[pick("line", f32::INFINITY)]).is_err());
    assert!(choose(&[pick("line", 0.)]).unwrap().specs.is_empty());
    let a = choose(std::slice::from_ref(&line)).unwrap();
    assert_eq!(choose(&a.choices).unwrap().key(), a.key());
    let changed = dir.join("replacement");
    fs::write(&changed, b"two").unwrap();
    fs::rename(&changed, &file).unwrap();
    assert!(a.check().is_err());
    assert!(choose(&a.choices).is_err());
    let b = choose(&[line]).unwrap();
    assert_ne!(a.key(), b.key());
    fs::write(dir.join("adapter_config.json"), b"{}").unwrap();
    assert!(b.check().is_err());
    fs::remove_file(&file).unwrap();
    assert!(choose(&b.choices).is_err());
}

#[test]
fn evict_by_name() {
    let mut store = Pool::new(10);
    let first = Choice {
        name: "a".into(),
        scale: 1.,
        revision: None,
    };
    let one = Receipt {
        loras: vec![first],
        mode: Policy::Cached,
        cache_hit: false,
        disk_hit: false,
        reused_graph: false,
    };
    let mut other = one.clone();
    other.loras[0].name = "b".into();
    assert!(store.keep(one.clone(), 6, 1));
    assert!(store.keep(other, 6, 2));
    assert!(store.take(|_, v| *v == 1).is_none());
    assert!(!store.keep(one.clone(), 11, 3));
    assert!(store.keep(one, 3, 4));
    store.evict(Some("a"));
    assert_eq!(store.held(), 6);
    assert_eq!(store.take(|_, _| true), Some(2));
    assert_eq!(store.held(), 0);
}
