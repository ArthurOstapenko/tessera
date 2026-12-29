use super::*;
use std::fs;
use tessera_engine::nemotron_h;
use tessera_testkit::Scratch;

#[test]
fn sequence_files() {
    let dir = Scratch::new("seqs");
    let base = dir.canonicalize().unwrap();
    let path = base.join("seqs.json");
    let file = base.join("ids");
    fs::create_dir(base.join("sub")).unwrap();
    fs::write(&file, "1,2,3\n").unwrap();
    let list = json!([{"file":"./ids","label":1,"tokens":3,"start":1,"end":3}]);
    let wrapped = json!({"pairs":"pairs.json","pairs_sha256":"hash","seqs":list});
    for doc in [list, wrapped] {
        fs::write(&path, doc.to_string()).unwrap();
        let mut seq = sequences(&path).unwrap().pop().unwrap();
        assert_eq!(seq.read(&base).unwrap(), [1, 2, 3]);
        for bad in [
            file.clone(),
            "sub/../ids".into(),
            "../ids".into(),
            "".into(),
        ] {
            seq.file = bad;
            assert!(seq.read(&base).is_err());
        }
    }
    assert!(bounded(&base, PAYLOAD).is_err());
    assert!(bounded(&file, 5).is_err());
    File::create(&path).unwrap().set_len(MANIFEST + 1).unwrap();
    assert!(sequences(&path).is_err());
}

#[test]
fn saved_sums() {
    let dir = Scratch::new("sums");
    let out = dir.join("sums.json");
    let mut g = nemotron_h::stepper(&nemotron_h::Config::small());
    let (_, mut sums) = steer::capture(&mut g).unwrap();
    sums.values[1] = -1.25;
    sums.count = [2., 3.];
    save(&out, &sums, [2, 8, 32], None, Some("set")).unwrap();
    let meta: Value = serde_json::from_slice(&fs::read(out).unwrap()).unwrap();
    assert_eq!(
        meta,
        json!({
            "file":"sums.bin","dtype":"float64-le","sums":{"shape":[2,8,32],"offset":0},
            "count":{"shape":[2],"offset":4096},"hidden_size":32,"layer_count":4,
            "chat_template_sha256":null,"weight_set":"set"
        })
    );
    let data = fs::read(dir.join("sums.bin")).unwrap();
    assert_eq!(data.len(), 4112);
    assert_eq!(data[8..16], (-1.25f64).to_le_bytes());
    assert_eq!(
        data[4096..],
        [2f64, 3.].map(f64::to_le_bytes).as_flattened()[..]
    );
}
