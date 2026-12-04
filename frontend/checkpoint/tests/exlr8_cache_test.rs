//! Tests `exlr8::Release` slice list caching and invalidation.

use std::path::Path;
use tessera_checkpoint::Offer;
use tessera_checkpoint::exlr8::Release;

fn write_f32(path: &Path, name: &str, values: &[f32]) {
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let header = format!(
        r#"{{"{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[0,{}]}}}}"#,
        values.len(),
        data.len()
    );
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn slices_cache_invalidates() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-cache", std::process::id()));
    write_f32(
        &dir.join("dense/exlr8-vocab.safetensors"),
        "norm.weight",
        &[1.0, 2.0],
    );
    write_f32(
        &dir.join("dense/exlr8-dense-000.safetensors"),
        "a.weight",
        &[1.0, 2.0],
    );
    let release = Release::open(&dir);
    let first = release.slices();
    write_f32(
        &dir.join("dense/exlr8-dense-001.safetensors"),
        "b.weight",
        &[3.0, 4.0],
    );
    let second = release.slices();
    assert_eq!(first.len(), second.len());
    assert!(second.iter().all(|s| s.name != "model.layers.1.b.weight"));
    let release = release.width(2);
    let refreshed = release.slices();
    assert!(
        refreshed
            .iter()
            .any(|s| s.name == "model.layers.1.b.weight")
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dense_vocab_prefix() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-vocab-pfx", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let rec: Vec<u8> = [3i64, 1, 32, 0, 0, 0, 0, 0]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let fp8 = vec![0x38u8; 32]; // 1.0 in e4m3
    let e8m0 = vec![127u8; 1]; // scale 1.0
    let norm: Vec<u8> = [0.5f32, 1.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut data = Vec::new();
    let mut add = |b: &[u8]| {
        let lo = data.len();
        data.extend_from_slice(b);
        (lo, data.len())
    };
    let (r0, r1) = add(&rec);
    let (f0, f1) = add(&fp8);
    let (e0, e1) = add(&e8m0);
    let (n0, n1) = add(&norm);
    let header = format!(
        r#"{{"__metadata__":{{"format":"exlr8-v2","hf_names":"{{}}"}},"fc.record":{{"dtype":"I64","shape":[8],"data_offsets":[{r0},{r1}]}},"fc.fp8":{{"dtype":"U8","shape":[1,32],"data_offsets":[{f0},{f1}]}},"fc.e8m0":{{"dtype":"U8","shape":[1,1],"data_offsets":[{e0},{e1}]}},"norm.weight":{{"dtype":"F32","shape":[2],"data_offsets":[{n0},{n1}]}}}}"#
    );
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&data);
    let path = dir.join("dense/exlr8-vocab.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();

    let release = Release::open(&dir);
    let slices = release.slices();
    assert!(slices.iter().any(|s| s.name == "model.fc.weight"));
    assert!(slices.iter().any(|s| s.name == "model.norm.weight"));
    assert_eq!(release.floats("model.norm.weight").unwrap(), [0.5, 1.5]);
    assert_eq!(release.floats("model.fc.weight").unwrap(), vec![1.0; 32]);
    assert_eq!(release.packed("model.fc.weight", None).unwrap().len(), 33);
    std::fs::remove_dir_all(dir).unwrap();
}
