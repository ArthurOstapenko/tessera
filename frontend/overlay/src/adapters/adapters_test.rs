use super::*;
use tessera_testkit::Scratch;

/// A one-module LoRA whose factors hold `value`.
fn lora(path: &Path, value: f32) {
    let items: [(&str, &[usize], &[f32]); 2] = [
        ("x.lora_A.weight", &[1, 1], &[value]),
        ("x.lora_B.weight", &[1, 1], &[1.]),
    ];
    crate::overlay_test::save_f32(path, Default::default(), &items);
}

fn pick(name: &str, scale: f32) -> Choice {
    let named = serde_json::from_value(serde_json::json!({"name": name}));
    Choice {
        scale,
        ..named.unwrap()
    }
}

#[test]
fn catalog_versions() {
    let dir = Scratch::new("lora-library");
    let file = dir.join("line.safetensors");
    lora(&file, 1.);
    lora(&dir.join("My Line.safetensors"), 1.);
    let catalog = Catalog::open(&dir).unwrap();
    let choose = |v: &[Choice]| catalog.select(v, Policy::Dynamic);
    let line = pick("line", 0.75);
    assert_eq!(catalog.names().unwrap(), ["line"]);
    assert_eq!(catalog.misnamed().unwrap(), ["My Line.safetensors"]);
    assert!(choose(&[pick("../line", 1.)]).is_err());
    assert!(choose(&[line.clone(), line.clone()]).is_err());
    for scale in [f32::INFINITY, f32::NAN] {
        assert!(choose(&[pick("line", scale)]).is_err(), "{scale}");
    }
    assert!(choose(&[pick("line", -1e30)]).is_ok());
    assert!(choose(&[pick("line", 0.)]).unwrap().specs.is_empty());
    let delta: [(&str, &[usize], &[f32]); 1] = [("x.diff", &[1], &[1.])];
    crate::overlay_test::save_f32(&dir.join("delta.safetensors"), Default::default(), &delta);
    assert!(
        choose(&[pick("delta", 1.)])
            .unwrap_err()
            .to_string()
            .contains("dynamic cannot run it")
    );
    let auto = catalog.select(&[pick("delta", 1.)], Policy::Auto).unwrap();
    assert_eq!(auto.mode(Policy::Dynamic, Policy::Cached), Policy::Cached);
    let only = Modules::new(["x".to_string()]).merge_only(["x".to_string()]);
    let pinned = Catalog::open(&dir).unwrap().named(Arc::new(only));
    let err = pinned
        .select(&[pick("line", 1.)], Policy::Dynamic)
        .unwrap_err();
    assert!(err.to_string().contains("adapts `x`"), "{err}");
    let a = choose(std::slice::from_ref(&line)).unwrap();
    assert_eq!(choose(&a.choices).unwrap().key(), a.key());
    let mut blocks = line.clone();
    blocks.blocks = vec![Block {
        glob: "x".into(),
        scale: 2.,
    }];
    assert_ne!(
        choose(std::slice::from_ref(&blocks)).unwrap().key(),
        a.key()
    );
    // Let the clock pass the file's change time.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut mode = fs::metadata(&file).unwrap().permissions();
    mode.set_readonly(true);
    fs::set_permissions(&file, mode).unwrap();
    assert!(a.check().is_ok());
    let changed = dir.join("replacement");
    lora(&changed, 2.);
    fs::rename(&changed, &file).unwrap();
    assert!(a.check().is_err());
    assert!(choose(&a.choices).is_err());
    let b = choose(&[line]).unwrap();
    assert_ne!(a.key(), b.key());
    fs::write(dir.join("adapter_config.json"), b"{}").unwrap();
    assert!(b.check().is_ok() && choose(&b.choices).is_ok());
    fs::remove_file(&file).unwrap();
    assert!(choose(&b.choices).is_err());
}

/// Trainer folders: `ema`, `checkpoint-N` and `checkpoint-N/ema` only.
#[test]
fn trainer_folders() {
    let dir = Scratch::new("lora-trainer");
    let nested = ["run/checkpoint-5", "run/checkpoint-5/ema", "run/ema"];
    for folder in nested.iter().chain(&["run/other"]) {
        let folder = dir.join(folder);
        fs::create_dir_all(&folder).unwrap();
        lora(&folder.join("pytorch_lora_weights.safetensors"), 1.);
    }
    let catalog = Catalog::open(&dir).unwrap();
    assert_eq!(catalog.names().unwrap(), nested);
    let choose = |name: &str| catalog.select(&[pick(name, 1.)], Policy::Merged);
    for name in nested {
        let path = &choose(name).unwrap().specs[0].path;
        assert!(path.starts_with(dir.join(name)));
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.join("run/ema"), dir.join("run/checkpoint-9")).unwrap();
    for bad in [
        "run/other",
        "run/../run/ema",
        "run/ema/ema",
        "/run",
        "run",
        "run/checkpoint-9",
    ] {
        assert!(choose(bad).is_err(), "{bad}");
    }
    let err = OverlaySpec::new(dir.join("run"), 1.).resolve().unwrap_err();
    assert!(
        err.to_string().ends_with("folders ema, checkpoint-5"),
        "{err}"
    );
}

/// The list skips a folder that cannot be read.
#[cfg(unix)]
#[test]
fn skips_closed_folder() {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    let dir = Scratch::new("lora-closed");
    let closed = dir.join("run");
    fs::DirBuilder::new().mode(0o000).create(&closed).unwrap();
    let names = Catalog::open(&dir).unwrap().names();
    fs::set_permissions(&closed, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(names.unwrap().is_empty());
}

#[test]
fn evict_by_name() {
    let mut store = Pool::new(10);
    let t = std::time::Duration::from_secs(1);
    let first = pick("a", 1.);
    let one = Receipt {
        loras: vec![first],
        mode: Policy::Cached,
        cache_hit: false,
        factor_hit: false,
        disk_hit: false,
        reused_graph: false,
        factor_dtype: None,
    };
    let mut other = one.clone();
    other.loras[0].name = "b".into();
    assert!(store.keep(one.clone(), 6, t, 1));
    assert!(store.keep(other.clone(), 6, t, 2));
    assert!(store.take(|_, v| *v == 1).is_none());
    assert!(!store.keep(one.clone(), 11, t, 3));
    assert!(store.keep(one.clone(), 3, t, 4));
    store.evict(Some("a"));
    assert_eq!(store.held(), 6);
    assert_eq!(store.take(|_, _| true), Some(2));
    assert_eq!(store.held(), 0);
    store.keep(one, 5, t * 10, 5);
    store.keep(other.clone(), 5, t, 6);
    store.trim(5);
    assert_eq!(store.take(|_, _| true), Some(5));
    let mut newer = other.loras.clone();
    newer[0].revision = Some("v2".into());
    store.keep(other, 5, t, 7);
    store.refresh(&newer);
    assert_eq!(store.held(), 0);
}

#[test]
fn snapshot_probe() {
    let dir = Scratch::new("lora-disk");
    let root = dir.join("packed");
    Archive::probe(&root).unwrap();
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    fs::write(dir.join("file"), b"").unwrap();
    assert!(Archive::probe(&dir.join("file/packed")).is_err());
    let (graph, pins) = (tessera_engine::Graph::new(Vec::new()), Default::default());
    let path = |v| {
        Archive::versioned(v, &root, 0, &dir, "key", &graph, &pins)
            .unwrap()
            .path
    };
    assert_ne!(path(1), path(2));
}
