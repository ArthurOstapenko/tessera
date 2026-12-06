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

#[test]
fn exlr8_raw_span_inode() {
    use std::os::unix::fs::FileExt;
    use tessera_checkpoint::Offer;

    let dir = tessera_testkit::Scratch::new("exlr8-raw-span");
    let rec_bf16: Vec<u8> = [6i64, 2, 4, 0, 0, 0, 0, 0]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let bad_rec: Vec<u8> = [99i64, 2].into_iter().flat_map(i64::to_le_bytes).collect();
    let bf16_a: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(1)).collect();
    let bf16_b: Vec<u8> = (0..16u8).map(|b| b.wrapping_add(33)).collect();
    let mut data = Vec::new();
    let mut add = |b: &[u8]| {
        let lo = data.len();
        data.extend_from_slice(b);
        (lo, data.len())
    };
    let (r0, r1) = add(&rec_bf16);
    let (a0, a1) = add(&bf16_a);
    let rec_fp8: Vec<u8> = [5i64, 2, 4, 0, 0, 0, 0, 0]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    let (br0, br1) = add(&bad_rec);
    let (b0, b1) = add(&bf16_b);
    let (cr0, cr1) = add(&rec_fp8);
    let (cc0, cc1) = add(&999u64.to_le_bytes());
    let (cf0, cf1) = add(&[0x38u8; 8]);
    let sc: Vec<u8> = [1.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let (cs0, cs1) = add(&sc);
    let (cw0, cw1) = add(&bf16_b);
    let header = format!(
        "{{\"__metadata__\":{{\"format\":\"exlr8-v4\",\"hf_names\":\"{{}}\"}},\
\"a.record\":{{\"dtype\":\"I64\",\"shape\":[8],\"data_offsets\":[{r0},{r1}]}},\
\"a.bf16\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[{a0},{a1}]}},\
\"b.record\":{{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[{br0},{br1}]}},\
\"b.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[{b0},{b1}]}},\
\"c.record\":{{\"dtype\":\"I64\",\"shape\":[8],\"data_offsets\":[{cr0},{cr1}]}},\
\"c.checksum\":{{\"dtype\":\"U64\",\"shape\":[1],\"data_offsets\":[{cc0},{cc1}]}},\
\"c.fp8\":{{\"dtype\":\"U8\",\"shape\":[2,4],\"data_offsets\":[{cf0},{cf1}]}},\
\"c.scale\":{{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[{cs0},{cs1}]}},\
\"c.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[{cw0},{cw1}]}}}}",
    );
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(&data);
    let path = dir.join("dense/exlr8-vocab.safetensors");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, &raw).unwrap();
    let qh_hdr = r#"{"__metadata__":{"format":"exlr8-v4-manifest","manifest":"{}"},"vocab.c.scale":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let mut qh = (qh_hdr.len() as u64).to_le_bytes().to_vec();
    qh.extend_from_slice(qh_hdr.as_bytes());
    qh.extend_from_slice(&sc);
    let qpath = dir.join("manifests/exlr8-manifest-q.safetensors");
    std::fs::create_dir_all(qpath.parent().unwrap()).unwrap();
    std::fs::write(&qpath, &qh).unwrap();

    let release = Release::open(&dir).manifest("q").unwrap();
    // Record-backed BF16 resolves through .bf16.
    let sa = release.raw_span("model.a.weight").unwrap().unwrap();
    assert_eq!(
        (sa.dtype.as_str(), sa.shape, sa.bytes),
        ("BF16", vec![2, 4], 16)
    );
    // Corrupt side record falls back to physical BF16 .weight.
    let sb = release.raw_span("model.b.weight").unwrap().unwrap();
    assert_eq!(
        (sb.dtype.as_str(), sb.shape, sb.bytes),
        ("BF16", vec![2, 4], 16)
    );
    // Valid record with failing checksum propagates error without fallback.
    assert!(release.raw_span("model.c.weight").is_err());

    // Atomic rename keeps pinned handles reading original bytes.
    let repl = dir.join("dense/repl.safetensors");
    std::fs::write(&repl, vec![0xEEu8; raw.len()]).unwrap();
    std::fs::rename(&repl, &path).unwrap();
    let (mut got_a, mut got_b) = ([0u8; 16], [0u8; 16]);
    sa.file
        .unwrap()
        .read_exact_at(&mut got_a, sa.offset)
        .unwrap();
    sb.file
        .unwrap()
        .read_exact_at(&mut got_b, sb.offset)
        .unwrap();
    assert_eq!(got_a, bf16_a.as_slice());
    assert_eq!(got_b, bf16_b.as_slice());
}
