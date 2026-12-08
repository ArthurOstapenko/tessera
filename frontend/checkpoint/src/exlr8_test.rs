use crate::exlr8::{self, Release};
use crate::exlr8_fixture::{
    e4m3, floats, halves, ramp, record, serve, trellis_record, write, write_meta,
};
use crate::{Offer, Stored};
use std::path::Path;
use tessera_engine::block::{FP8_G128, INT4_G32, MXFP8};
use tessera_engine::storage::Form;
use tessera_engine::{Bf16, trellis};

/// Each format decodes as the release's README says.
#[test]
fn glm_dense_formats() {
    let dir = tessera_testkit::scratch(&format!("{}-glm-exlr8", std::process::id()));
    let fp8 = ramp(2 * 128, 7);
    let (e8m0, block) = (vec![126u8, 128, 127, 129], [0.5f32]);
    let (q4, s4) = (ramp(2 * 32, 11), [0.5f32, 1.0, 2.0, 4.0]);
    let (q4_in, s4_in) = (
        ramp(2 * 64, 13),
        [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    );
    let mut tr = record(1, 128, 128, 1);
    tr[24..32].copy_from_slice(&2i64.to_le_bytes());
    write(
        &dir.join("dense/exlr8-dense-000.safetensors"),
        &[
            ("mx.record", "I64", vec![8], record(3, 2, 64, 0)),
            ("mx.fp8", "U8", vec![2, 64], fp8[..128].to_vec()),
            ("mx.e8m0", "U8", vec![2, 2], e8m0.clone()),
            ("blk.record", "I64", vec![8], record(4, 2, 128, 0)),
            ("blk.fp8", "U8", vec![2, 128], fp8.clone()),
            ("blk.scale", "F32", vec![1, 1], floats(&block)),
            ("q.record", "I64", vec![8], record(2, 2, 64, 1)),
            ("q.q4", "U8", vec![2, 32], q4.clone()),
            ("q.s4", "F16", vec![2, 2], halves(&s4)),
            ("qi.record", "I64", vec![8], record(2, 2, 128, 2)),
            ("qi.q4", "U8", vec![1, 2, 64], q4_in.clone()),
            ("qi.s4", "F16", vec![1, 2, 4], halves(&s4_in)),
            ("tr.record", "I64", vec![8], tr),
            ("tr.trellis", "U8", vec![1, 4096], ramp(4096, 3)),
            ("tr.suh", "F16", vec![128], halves(&[0.5; 128])),
            ("tr.svh", "F16", vec![128], halves(&[2.0; 128])),
        ],
    );
    let lm = [
        ("lm_head.record", "I64", vec![8], record(7, 2, 2, 0)),
        (
            "lm_head.fp32",
            "F32",
            vec![2, 2],
            floats(&[1.0, 2.0, 3.0, 4.0]),
        ),
        ("norm.weight", "F32", vec![2], floats(&[0.5, 0.25])),
    ];
    write(&dir.join("dense/exlr8-vocab.safetensors"), &lm);
    let release = Release::open(&dir);
    let slices = release.slices();
    let found = |name: &str| slices.iter().find(|s| s.name == name).unwrap();
    // Each matrix comes in the most compact form tessera reads.
    let turned = Stored::Form(&tessera_engine::trellis::TRELLIS_K2_ROT);
    for (n, want) in [
        ("model.layers.0.qi.weight", Stored::Form(&INT4_G32)),
        ("model.layers.0.mx.weight", Stored::Form(&MXFP8)),
        ("model.layers.0.blk.weight", Stored::BF16),
        ("lm_head.weight", Stored::F32),
        ("model.layers.0.tr.weight", turned),
    ] {
        assert_eq!(found(n).stored, want, "{n}");
    }
    for (n, want) in [
        ("model.layers.0.mx.weight", &[2, 64][..]),
        ("model.layers.0.qi.weight", &[2, 128]),
        ("lm_head.weight", &[2, 2]),
        ("model.norm.weight", &[2]),
    ] {
        assert_eq!(found(n).shape, want, "{n}");
    }
    let read = |name: &str| release.floats(name).unwrap();
    let (mx, blk) = (
        read("model.layers.0.mx.weight"),
        read("model.layers.0.blk.weight"),
    );
    let (q, qi) = (
        read("model.layers.0.q.weight"),
        read("model.layers.0.qi.weight"),
    );
    for o in 0..2 {
        for i in 0..128 {
            let (at, nib) = (o * 128 + i, |b: u8| {
                f32::from((b >> (4 * (i % 2))) & 0xF) - 8.0
            });
            assert_eq!(blk[at], e4m3(fp8[at]) * 0.5, "block {o} {i}");
            assert_eq!(qi[at], nib(q4_in[o * 64 + i / 2]) * s4_in[o * 4 + i / 32]);
            if i < 64 {
                let sc = 2f32.powi(i32::from(e8m0[o * 2 + i / 32]) - 127);
                assert_eq!(mx[o * 64 + i], e4m3(fp8[o * 64 + i]) * sc);
                assert_eq!(q[o * 64 + i], nib(q4[o * 32 + i / 2]) * s4[o * 2 + i / 32]);
            }
        }
    }
    assert_eq!(read("lm_head.weight"), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(read("model.norm.weight"), [0.5, 0.25]);
    // Trellis stays packed, its rotations after the codes.
    let file = release.packed("model.layers.0.tr.weight", None).unwrap();
    let codes = trellis::packed(128, 128, 1, &ramp(4096, 3));
    let whole = [codes, halves(&[0.5; 128]), halves(&[2.0; 128])].concat();
    assert_eq!(file, whole);
    let cut = release
        .packed("model.layers.0.tr.weight", Some((0, 128)))
        .unwrap();
    assert_eq!(cut, whole);
    // Block formats stay packed, whole or by row.
    let forms = [
        ("q", &q, &INT4_G32 as &dyn Form),
        ("qi", &qi, &INT4_G32),
        ("mx", &mx, &MXFP8),
    ];
    for (name, want, form) in forms {
        let name = format!("model.layers.0.{name}.weight");
        let bytes = release.packed(&name, None).unwrap();
        assert_eq!(&form.unpack_all(&bytes), want, "{name}");
        let row = release.packed(&name, Some((1, 1))).unwrap();
        assert_eq!(form.unpack_all(&row), want[want.len() / 2..], "{name} row");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Owned tensor entry for synthetic safetensors fixtures.
type Entry = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_entries(path: &Path, meta: &[(&str, &str)], items: &[Entry]) {
    let refs: Vec<_> = items
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    if meta.is_empty() {
        write(path, &refs);
    } else {
        write_meta(path, meta, &refs);
    }
}

fn pmcgx_pair(stem: &str, k2: Vec<u8>, k3: Vec<u8>, side: &[u8]) -> Vec<Entry> {
    [(2i64, k2), (3, k3)]
        .into_iter()
        .flat_map(|(k, c)| {
            [
                (
                    format!("{stem}.k{k}.record"),
                    "I64",
                    vec![8],
                    trellis_record(k),
                ),
                (
                    format!("{stem}.k{k}.trellis.pmcgx"),
                    "U8",
                    vec![1, c.len()],
                    c,
                ),
                (format!("{stem}.k{k}.suh"), "F16", vec![128], side.to_vec()),
                (format!("{stem}.k{k}.svh"), "F16", vec![128], side.to_vec()),
            ]
        })
        .collect()
}

/// v4: the manifest picks widths, and metadata gives names.
#[test]
fn v4_release() {
    let dir = tessera_testkit::scratch(&format!("{}-v4-exlr8", std::process::id()));
    let (k2, k3) = (ramp(4096, 3), ramp(6144, 5));
    let bf16 = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    let side = halves(&[0.5; 128]);
    let mut dense = pmcgx_pair("q", k2, k3.clone(), &side);
    dense.extend([
        ("g.record".into(), "I64", vec![8], record(6, 2, 2, 0)),
        ("g.bf16".into(), "BF16", vec![2, 2], bf16.clone()),
        ("b.record".into(), "I64", vec![8], record(4, 2, 2, 0)),
        (
            "b.fp8".into(),
            "U8",
            vec![2, 2],
            vec![0x38, 0x40, 0x38, 0x40],
        ),
        ("b.scale".into(), "F32", vec![1, 1], floats(&[2.0])),
        ("resid.scale".into(), "F32", vec![2], floats(&[5.0, 6.0])),
    ]);
    write_entries(
        &dir.join("dense/exlr8-dense-000.safetensors"),
        &[("tensor_prefix", "model.text.layers.")],
        &dense,
    );
    let names = r#"{"embed_tokens": "model.text.embed_tokens"}"#;
    write_meta(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[("hf_names", names)],
        &[
            ("embed_tokens.record", "I64", vec![8], record(7, 1, 2, 0)),
            ("embed_tokens.fp32", "F32", vec![1, 2], floats(&[1.0, 2.0])),
        ],
    );
    let extra = "model.text.extra.weight";
    write(
        &dir.join("dense/exlr8-extra-more.safetensors"),
        &[(extra, "F32", vec![2], floats(&[3.0, 4.0]))],
    );
    for (name, needs) in [("k3", "k3 pmcgx"), ("k5", "k5 pmcgx")] {
        let p = dir.join(format!("manifests/exlr8-manifest-{name}.json"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        let body = format!(r#"{{"requires":{{"trellis":["{needs}"]}},"dense":{{"0":{{"q":3}}}}}}"#);
        std::fs::write(p, body).unwrap();
    }
    assert_eq!(Release::open(&dir).manifests(), ["k3", "k5"]);
    assert!(Release::open(&dir).manifest("k5").is_err());
    let release = Release::open(&dir).manifest("k3").unwrap();
    let slices = release.slices();
    let found = |n: &str| slices.iter().find(|s| s.name == n).map(|s| s.stored);
    let at = |s: &str| format!("model.text.layers.0.{s}");
    let fl = |n: &str| release.floats(n).unwrap();
    let q = at("q.weight");
    for (n, want) in [
        (
            q.as_str(),
            Some(Stored::Form(&trellis::TRELLIS_K3_PMCGX_ROT)),
        ),
        (
            &at("q.codes"),
            Some(Stored::Form(&trellis::TRELLIS_K3_PMCGX)),
        ),
        (&at("b.scale"), None),
        (&at("resid.scale"), Some(Stored::F32)),
    ] {
        assert_eq!(found(n), want, "{n}");
    }
    assert!(slices.iter().all(|s| !s.name.contains(".k2")));
    assert_eq!(fl(&at("resid.scale")), [5.0, 6.0]);
    assert_eq!(fl("model.text.embed_tokens.weight"), [1.0, 2.0]);
    assert_eq!(fl(extra), [3.0, 4.0]);
    assert_eq!(Offer::packed(&release, &at("g.weight")).unwrap(), bf16);
    let fp8_all = Offer::packed(&release, &at("b.weight")).unwrap();
    let fp8_row = Offer::packed_rows(&release, &at("b.weight"), (1, 1)).unwrap();
    assert_eq!((fp8_all.len(), fp8_row.as_slice()), (8, &fp8_all[4..8]));
    let codes = trellis::TRELLIS_K3_PMCGX.unpack_all(&trellis::packed(128, 128, 1, &k3));
    let want = trellis::rotated(&codes, 128, 128, &[0.5; 128], &[0.5; 128]);
    assert_eq!(release.floats(&q).unwrap(), want);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn remote_manifest_loads() {
    let dir = tessera_testkit::scratch(&format!("{}-remote-exlr8", std::process::id()));
    write(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[("embed_tokens.weight", "F32", vec![2], floats(&[1.0, 2.0]))],
    );
    let dense = pmcgx_pair("q", ramp(4096, 3), ramp(6144, 5), &halves(&[0.5; 128]));
    write_entries(&dir.join("dense/exlr8-dense-000.safetensors"), &[], &dense);
    let mpath = dir.join("manifests/exlr8-manifest-k3.json");
    std::fs::create_dir_all(mpath.parent().unwrap()).unwrap();
    std::fs::write(&mpath, r#"{"dense": {"0": {"q": 3}}}"#).unwrap();
    let (base, server) = serve(dir.clone());
    let release = Release::from_url(&base).manifest("k3").unwrap();
    let slices = release.slices();
    let found = slices
        .iter()
        .find(|s| s.name == "model.layers.0.q.weight")
        .map(|s| s.stored);
    assert_eq!(found, Some(Stored::Form(&trellis::TRELLIS_K3_PMCGX_ROT)));
    assert!(slices.iter().all(|s| !s.name.contains(".k2")));
    let _ = ureq::get(&format!("{base}/stop")).call();
    server.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

/// Builds a synthetic `qwen3_vl` multi-group exlr8 v2 release.
fn write_qwen3_vl(dir: &Path) {
    let bf16 = |xs: &[f32]| -> Vec<u8> {
        xs.iter()
            .flat_map(|x| Bf16::from(*x).0.to_le_bytes())
            .collect()
    };
    let tr4 = |side: i64| {
        let mut r = record(1, 128, 128, side);
        r[24..32].copy_from_slice(&4i64.to_le_bytes());
        r
    };
    let meta = [("format", "exlr8-v2"), ("model_profile", "qwen3_vl")];
    let side = halves(&[0.5; 128]);
    let add_tr = |dst: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                  stem: &str,
                  s: i64,
                  c: Vec<u8>| {
        dst.extend([
            (format!("{stem}.record"), "I64", vec![8], tr4(s)),
            (format!("{stem}.trellis"), "U8", vec![1, 8192], c),
            (format!("{stem}.suh"), "F16", vec![128], side.clone()),
            (format!("{stem}.svh"), "F16", vec![128], side.clone()),
        ]);
    };
    let wm = |rel: &str, items: &[(String, &str, Vec<usize>, Vec<u8>)]| {
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = items
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_meta(&dir.join(rel), &meta, &refs);
    };
    write_meta(
        &dir.join("exlr8-vocab.safetensors"),
        &meta,
        &[
            ("embed_tokens.record", "I64", vec![8], record(5, 4, 4, 1)),
            ("embed_tokens.checksum", "U64", vec![1], vec![0u8; 8]),
            ("__pad.0", "U8", vec![8], vec![0u8; 8]),
            ("embed_tokens.fp8", "U8", vec![4, 4], ramp(16, 7)),
            (
                "embed_tokens.scale",
                "F32",
                vec![4],
                floats(&[0.5, 1.0, 2.0, 4.0]),
            ),
            ("norm.weight", "BF16", vec![4], bf16(&[1.0, 2.0, 3.0, 4.0])),
        ],
    );
    let mut t0 = Vec::new();
    add_tr(&mut t0, "self_attn.q_proj", 1, ramp(8192, 3));
    add_tr(&mut t0, "self_attn.o_proj", 2, ramp(8192, 5));
    t0.push((
        "self_attn.q_norm.weight".into(),
        "BF16",
        vec![4],
        bf16(&[1.5; 4]),
    ));
    wm("exlr8-dense-text-000.safetensors", &t0);
    write_meta(
        &dir.join("exlr8-dense-text-001.safetensors"),
        &meta,
        &[
            ("mlp.gate_proj.record", "I64", vec![8], record(2, 2, 64, 1)),
            ("mlp.gate_proj.q4", "U8", vec![2, 32], ramp(64, 11)),
            (
                "mlp.gate_proj.s4",
                "F16",
                vec![2, 2],
                halves(&[0.5, 1.0, 2.0, 4.0]),
            ),
            ("mlp.down_proj.record", "I64", vec![8], record(2, 2, 128, 2)),
            ("mlp.down_proj.q4", "U8", vec![1, 2, 64], ramp(128, 13)),
            (
                "mlp.down_proj.s4",
                "F16",
                vec![1, 2, 4],
                halves(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            ),
        ],
    );
    let mut v0 = Vec::new();
    add_tr(&mut v0, "attn.qkv", 1, ramp(8192, 9));
    v0.extend([
        (
            "mlp.linear_fc1.record".into(),
            "I64",
            vec![8],
            record(5, 6, 4, 1),
        ),
        ("mlp.linear_fc1.fp8".into(), "U8", vec![6, 4], ramp(24, 5)),
        (
            "mlp.linear_fc1.scale".into(),
            "F32",
            vec![6],
            floats(&[0.25; 6]),
        ),
        ("norm1.bias".into(), "BF16", vec![4], bf16(&[0.5; 4])),
    ]);
    wm("exlr8-dense-vision-000.safetensors", &v0);
    let mut g0 = vec![
        (
            "model.visual.patch_embed.proj.weight".into(),
            "BF16",
            vec![2, 3, 2, 2, 2],
            bf16(&[0.25; 48]),
        ),
        (
            "model.visual.pos_embed.record".into(),
            "I64",
            vec![8],
            record(6, 4, 4, 0),
        ),
        (
            "model.visual.pos_embed.bf16".into(),
            "BF16",
            vec![4, 4],
            bf16(&[2.0; 16]),
        ),
    ];
    add_tr(&mut g0, "model.visual.merger.linear_fc2", 2, ramp(8192, 11));
    wm("exlr8-dense-global-000.safetensors", &g0);
}

fn check_qwen3_vl(release: &Release) {
    let slices = release.slices();
    let find = |n: &str| slices.iter().find(|s| s.name == n).expect(n);
    assert!(
        slices
            .iter()
            .all(|s| !s.name.contains("checksum") && !s.name.contains("__pad"))
    );
    let k4 = Stored::Form(&trellis::TRELLIS_K4_ROT);
    let i4 = Stored::Form(&INT4_G32);
    for (n, want) in [
        ("model.language_model.embed_tokens.weight", Stored::BF16),
        ("model.language_model.norm.weight", Stored::BF16),
        ("model.language_model.layers.0.self_attn.q_proj.weight", k4),
        ("model.language_model.layers.0.self_attn.o_proj.weight", k4),
        ("model.language_model.layers.1.mlp.gate_proj.weight", i4),
        ("model.language_model.layers.1.mlp.down_proj.weight", i4),
        ("model.visual.blocks.0.attn.qkv.weight", k4),
        ("model.visual.blocks.0.mlp.linear_fc1.weight", Stored::BF16),
        ("model.visual.merger.linear_fc2.weight", k4),
    ] {
        assert_eq!(find(n).stored, want, "{n}");
    }
    for (n, want) in [
        ("model.visual.blocks.0.mlp.linear_fc1.weight", &[6, 4][..]),
        ("model.visual.patch_embed.proj.weight", &[2, 3, 2, 2, 2]),
        ("model.visual.pos_embed.weight", &[4, 4]),
    ] {
        assert_eq!(find(n).shape, want, "{n}");
    }
    // Streaming FP8_ROW matches floats, whole and row-sliced.
    let emb_f = release
        .floats("model.language_model.embed_tokens.weight")
        .unwrap();
    let emb_p = Offer::packed(release, "model.language_model.embed_tokens.weight").unwrap();
    let emb_r =
        Offer::packed_rows(release, "model.language_model.embed_tokens.weight", (1, 2)).unwrap();
    assert_eq!(emb_p.len(), 32);
    assert_eq!(emb_r, &emb_p[8..24]);
    let got: Vec<f32> = emb_p
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(Bf16(u16::from_le_bytes(*b))))
        .collect();
    let want: Vec<f32> = emb_f.iter().map(|x| f32::from(Bf16::from(*x))).collect();
    assert_eq!(got, want);
    let fl = |n: &str| release.floats(n).unwrap();
    assert_eq!(fl("model.language_model.norm.weight"), [1.0, 2.0, 3.0, 4.0]);
    let pp = Offer::packed(release, "model.visual.patch_embed.proj.weight").unwrap();
    assert_eq!(pp.len(), 96);
    assert_eq!(fl("model.visual.pos_embed.weight"), [2.0; 16]);
    // Side-IN trellis and int4_g32 unpack bit-exact.
    let o = "model.language_model.layers.0.self_attn.o_proj.weight";
    assert_eq!(
        trellis::TRELLIS_K4_ROT.unpack_all(&Offer::packed(release, o).unwrap()),
        fl(o)
    );
    let d = "model.language_model.layers.1.mlp.down_proj.weight";
    assert_eq!(
        INT4_G32.unpack_all(&Offer::packed(release, d).unwrap()),
        fl(d)
    );
    assert_eq!(fl("model.visual.blocks.0.norm1.bias"), [0.5; 4]);
}

fn check_fp8_lut(dir: &Path) {
    let (rows, inp) = (257usize, 384usize);
    let codes: Vec<u8> = (0..rows * inp).map(|i| ((i * 37) % 256) as u8).collect();
    let scales: Vec<f32> = (0..rows).map(|r| 0.01 * (r as f32 + 1.0)).collect();
    let pdir = dir.join("lut");
    let rec = record(5, rows, inp, 1);
    write(
        &pdir.join("dense/exlr8-vocab.safetensors"),
        &[
            ("embed_tokens.record", "I64", vec![8], rec),
            ("embed_tokens.fp8", "U8", vec![rows, inp], codes.clone()),
            ("embed_tokens.scale", "F32", vec![rows], floats(&scales)),
        ],
    );
    let packed = Offer::packed(&Release::open(&pdir), "model.embed_tokens.weight").unwrap();
    let want: Vec<u8> = (0..rows * inp)
        .flat_map(|i| Bf16::from(e4m3(codes[i]) * scales[i / inp]).0.to_le_bytes())
        .collect();
    assert_eq!(packed, want);
}

#[test]
fn qwen3_vl_release() {
    let dir = tessera_testkit::scratch(&format!("{}-qwen3vl-exlr8", std::process::id()));
    write_qwen3_vl(&dir);
    assert!(exlr8::is_release(&dir));
    check_qwen3_vl(&Release::open(&dir));
    check_fp8_lut(&dir);
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_group_profiles() {
    let dir = tessera_testkit::scratch(&format!("{}-profiles", std::process::id()));
    let (asr, parse) = (dir.join("asr"), dir.join("parse"));
    let hf = r#"{"embed_tokens":"thinker.model.embed_tokens","norm.weight":"thinker.model.norm.weight"}"#;
    let am = [
        ("format", "exlr8-v2"),
        ("model_profile", "qwen3_asr"),
        ("hf_names", hf),
    ];
    let f4 = |n, v: f32| [(n, "F32", vec![4], floats(&[v; 4]))];
    write_meta(
        &asr.join("exlr8-vocab.safetensors"),
        &am,
        &f4("norm.weight", 1.0),
    );
    write_meta(
        &asr.join("exlr8-dense-audio-000.safetensors"),
        &am[..2],
        &f4("q.bias", 0.5),
    );
    write_meta(
        &asr.join("exlr8-dense-text-000.safetensors"),
        &am[..2],
        &f4("ln.weight", 2.0),
    );
    let r = Release::open(&asr);
    for (n, v) in [
        ("thinker.model.norm.weight", 1.0),
        ("thinker.audio_tower.layers.0.q.bias", 0.5),
        ("thinker.model.layers.0.ln.weight", 2.0),
    ] {
        assert_eq!(r.floats(n).unwrap(), [v; 4], "{n}");
    }
    let pm = [
        ("format", "exlr8-v2"),
        ("model_profile", "nemotron_parse"),
        ("hf_names", r#"{"embed_tokens":"decoder.embed_tokens"}"#),
    ];
    let vals: Vec<f32> = (0..8).map(|i| i as f32 + 0.25).collect();
    let emb = [("embed_tokens.weight", "F32", vec![2, 4], floats(&vals))];
    write_meta(&parse.join("exlr8-vocab.safetensors"), &pm, &emb);
    let glob = [
        ("h.record", "I64", vec![8], record(7, 2, 4, 0)),
        ("h.fp32", "F32", vec![2, 4], floats(&vals)),
    ];
    write_meta(
        &parse.join("exlr8-dense-global-000.safetensors"),
        &pm[..2],
        &glob,
    );
    write_meta(
        &parse.join("exlr8-dense-vision-000.safetensors"),
        &pm[..2],
        &f4("n.weight", 3.0),
    );
    let p = Release::open(&parse);
    let vis_n = "encoder.model_encoder.radio_model.model.blocks.0.n.weight";
    assert_eq!(p.floats(vis_n).unwrap(), [3.0; 4]);
    assert_eq!(Offer::packed(&p, "h.weight").unwrap(), floats(&vals));
    assert_eq!(
        Offer::packed_rows(&p, "h.weight", (1, 1)).unwrap(),
        floats(&vals[4..])
    );
    check_fp8_g128(&dir.join("g128"));
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_fp8_g128(dir: &std::path::Path) {
    let (out, inp) = (16usize, 256usize);
    let vc: Vec<u8> = (0..out * inp).map(|i| ((i % 7) as u8) << 4).collect();
    let vs: Vec<f32> = (0..out).map(|r| 0.001 * (r as f32 + 1.0)).collect();
    let meta = [
        ("format", "exlr8-v2"),
        ("model_profile", "nemotron_parse"),
        ("hf_names", r#"{"embed_tokens":"decoder.embed_tokens"}"#),
    ];
    let rec = record(5, out, inp, 0);
    let ts = [
        ("embed_tokens.record", "I64", vec![8], rec),
        ("embed_tokens.fp8", "U8", vec![out, inp], vc),
        ("embed_tokens.scale", "F32", vec![out], floats(&vs)),
    ];
    write_meta(&dir.join("exlr8-vocab.safetensors"), &meta, &ts);
    let r = Release::open(dir);
    let n = "decoder.embed_tokens.weight";
    let s = r.slices().into_iter().find(|s| s.name == n).unwrap();
    assert_eq!(s.stored, Stored::Form(&FP8_G128));
    let ep = Offer::packed(&r, n).unwrap();
    assert_eq!(FP8_G128.unpack_all(&ep), r.floats(n).unwrap());
    assert_eq!(Offer::packed_rows(&r, n, (3, 4)).unwrap(), &ep[792..1848]);
}

/// Shared expert missing-code, partial-manifest, extra-projection, and routed-only cases.
pub(crate) fn check_shared_layout_diagnostics(dir: &Path) {
    use crate::exlr8_experts_test::{
        form_name, write_dense_stubs, write_layer_projs, write_manifest,
    };
    let sub = dir.join("shared");
    write_dense_stubs(&sub, 2);
    write_layer_projs(&sub, 1, &[2, 3, 4], ".mul1", false);
    let ms = [
        (
            "ergo",
            r#"{"layers":{"1":{"up":2,"down":2,"shared":{"up":4,"down":4}}}}"#,
        ),
        (
            "partial",
            r#"{"layers":{"1":{"up":2,"down":2,"shared":{"up":4}}}}"#,
        ),
        (
            "gate",
            r#"{"layers":{"1":{"up":2,"down":2,"shared":{"up":4,"down":4,"gate":5}}}}"#,
        ),
    ];
    ms.iter().for_each(|(n, b)| write_manifest(&sub, n, b));
    let ok = Release::open(&sub).manifest("partial").unwrap();
    assert!(ok.notes().is_empty());
    let at = "model.layers.1.mlp.shared_experts.";
    assert_eq!(
        form_name(&ok, &format!("{at}up_proj.weight")),
        "trellis_k4_mul1_rot"
    );
    assert_eq!(
        form_name(&ok, &format!("{at}down_proj.weight")),
        "trellis_k3_mul1_rot"
    );
    let expect = |r: Release, msg: &str| {
        assert!(r.slices().iter().all(|s| !s.name.contains("layers.1.mlp.")));
        assert_eq!(r.notes(), [msg]);
    };
    let no3 = "layer 1: experts/exlr8-layer-001.index.safetensors has no experts/exlr8-layer-001.k3.safetensors";
    let no4 = "layer 1: experts/exlr8-layer-001.index.safetensors has no experts/exlr8-layer-001.k4.safetensors";
    std::fs::remove_file(sub.join("experts/exlr8-layer-001.k3.safetensors")).unwrap();
    expect(Release::open(&sub).manifest("partial").unwrap(), no3);
    expect(
        Release::open(&sub).manifest("gate").unwrap(),
        "layer 1: shared.gate absent in index",
    );
    expect(Release::open(&sub).width(2), no3);
    std::fs::remove_file(sub.join("experts/exlr8-layer-001.k4.safetensors")).unwrap();
    expect(Release::open(&sub).manifest("ergo").unwrap(), no4);
    let write_routed = |base: &Path, extra: &[(&str, &str, Vec<usize>, Vec<u8>)]| {
        write_dense_stubs(base, 2);
        let z = halves(&vec![1.0; 256]);
        let mut idx = vec![
            ("signs.in", "I8", vec![128], vec![1u8; 128]),
            ("signs.out", "I8", vec![128], vec![1u8; 128]),
            ("k2.up.svh", "F16", vec![2, 128], z.clone()),
            ("k2.down.suh", "F16", vec![2, 128], z),
        ];
        idx.extend_from_slice(extra);
        write(
            &base.join("experts/exlr8-layer-001.index.safetensors"),
            &idx,
        );
        let c = vec![0u8; 2 * 128 * 128 * 4 / 16];
        let ts = [
            ("trellis.up.mul1", "U8", vec![c.len()], c.clone()),
            ("trellis.down.mul1", "U8", vec![c.len()], c),
        ];
        write(&base.join("experts/exlr8-layer-001.k2.safetensors"), &ts);
    };
    let ro = dir.join("routed_only");
    write_routed(&ro, &[]);
    let ro_rel = Release::open(&ro).width(2);
    let rs = ro_rel.slices();
    assert!(ro_rel.notes().is_empty() && rs.iter().any(|s| s.name.ends_with("experts.up.weight")));
    assert!(rs.iter().all(|s| !s.name.contains("shared_experts.")));
    let (part, b1, z1) = (
        dir.join("partial_side"),
        halves(&[1.0]),
        halves(&vec![1.0; 128]),
    );
    let sh_idx = [
        ("shared.k3.up.svh", "F16", vec![1, 128], z1),
        ("shared.k3.up.su_block", "F16", vec![1, 1], b1.clone()),
        ("shared.k3.down.sv_block", "F16", vec![1, 1], b1),
    ];
    write_routed(&part, &sh_idx);
    let c3 = vec![0u8; 128 * 128 * 6 / 16];
    let sh_k3 = [
        ("shared.trellis.up.mul1", "U8", vec![c3.len()], c3.clone()),
        ("shared.trellis.down.mul1", "U8", vec![c3.len()], c3),
    ];
    write(&part.join("experts/exlr8-layer-001.k3.safetensors"), &sh_k3);
    let miss = "layer 1: experts/exlr8-layer-001.index.safetensors lacks shared.k3.down.suh";
    expect(Release::open(&part).width(2), miss);
}

fn check_mtp_extra() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-mtp", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (qn, mtp_norm, mtp_fc) = (
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.fc_hidden.weight",
    );
    let v = [("embed_tokens.weight", "F32", vec![2], floats(&[1.0, 2.0]))];
    let d = [(qn, "F32", vec![2], floats(&[0.5, 0.5]))];
    let m = [
        (mtp_norm, "F32", vec![2], floats(&[-0.5, 0.25])),
        (mtp_fc, "F32", vec![2, 2], floats(&[1.0, 2.0, 3.0, 4.0])),
    ];
    write(&dir.join("dense/exlr8-vocab.safetensors"), &v);
    write(&dir.join("dense/exlr8-dense.safetensors"), &d);
    write(&dir.join("dense/exlr8-mtp.safetensors"), &m);
    let release = Release::open(&dir);
    let slices = release.slices();
    assert!(slices.iter().any(|s| s.name == mtp_norm) && slices.iter().any(|s| s.name == mtp_fc));
    assert_eq!(release.floats(mtp_norm).unwrap(), [-0.5, 0.25]);
    assert_eq!(release.floats(mtp_fc).unwrap(), [1.0, 2.0, 3.0, 4.0]);
    let loc = release.raw_location(mtp_norm).unwrap().unwrap();
    assert!(loc.path.ends_with("dense/exlr8-mtp.safetensors") && loc.shape == [2]);
    std::fs::remove_dir_all(dir).unwrap();
}

fn check_qwen4_groups() {
    use crate::exlr8_experts_test::{form_name, write_layer_projs, write_manifest};

    let dir = tessera_testkit::scratch(&format!("{}-qwen4-groups", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let side = halves(&[0.5; 128]);
    let meta = [("format", "exlr8-v2"), ("model_profile", "qwen4_moe")];
    let f2 = |n, v: [f32; 2]| (n, "F32", vec![2], floats(&v));
    let mut dense = pmcgx_pair("self_attn.q_proj", ramp(6144, 5), ramp(8192, 9), &side);
    for (n, _, _, b) in &mut dense {
        *n = n.replace(".k3.", ".k4.").replace(".k2.", ".k3.");
        if n.ends_with(".k3.record") {
            *b = trellis_record(3);
        } else if n.ends_with(".k4.record") {
            *b = trellis_record(4);
        }
    }
    dense.push((
        "self_attn.q_norm.weight".into(),
        "F32",
        vec![2],
        floats(&[0.1, 0.2]),
    ));
    write_entries(
        &dir.join("dense/exlr8-dense-text-000.safetensors"),
        &meta,
        &dense,
    );
    write_meta(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &meta,
        &[
            f2("embed_tokens.weight", [1.0, 2.0]),
            f2("lm_head.weight", [3.0, 4.0]),
        ],
    );
    write_meta(
        &dir.join("dense/exlr8-dense-vision-000.safetensors"),
        &meta,
        &[f2("norm1.weight", [0.75, 1.25])],
    );
    write_meta(
        &dir.join("dense/exlr8-dense-global-000.safetensors"),
        &meta,
        &[f2("model.visual.pos_embed.weight", [5.0, 6.0])],
    );
    write(
        &dir.join("dense/exlr8-mtp.safetensors"),
        &[f2("mtp.pre_fc_norm_hidden.weight", [-0.25, -0.5])],
    );
    write_layer_projs(&dir, 0, &[4], ".pmcgx", true);
    write_manifest(
        &dir,
        "k4",
        r#"{"requires":{"trellis":["k4 pmcgx"]},"dense":{"0":{"self_attn.q_proj":4}},
            "layers":{"0":{"gate":4,"up":4,"down":4,"shared":{"gate":4,"up":4,"down":4}}}}"#,
    );

    let rel = exlr8::open_manifest(&dir, None).unwrap();
    assert!(rel.notes().is_empty(), "{:?}", rel.notes());
    let q_name = "model.language_model.layers.0.self_attn.q_proj.weight";
    assert_eq!(form_name(&rel, q_name), "trellis_k4_pmcgx_rot");
    assert!(rel.slices().iter().all(|s| !s.name.contains(".k3")));
    for (n, want) in [
        ("model.language_model.embed_tokens.weight", [1.0, 2.0]),
        ("lm_head.weight", [3.0, 4.0]),
        (
            "model.language_model.layers.0.self_attn.q_norm.weight",
            [0.1, 0.2],
        ),
        ("model.visual.blocks.0.norm1.weight", [0.75, 1.25]),
        ("model.visual.pos_embed.weight", [5.0, 6.0]),
        ("mtp.pre_fc_norm_hidden.weight", [-0.25, -0.5]),
    ] {
        assert_eq!(rel.floats(n).unwrap(), want, "{n}");
    }

    let gate = "model.language_model.layers.0.mlp.experts.gate.weight";
    let shared_gate = "model.language_model.layers.0.mlp.shared_experts.gate_proj.weight";
    assert_eq!(form_name(&rel, gate), "trellis_k4_pmcgx");
    assert_eq!(form_name(&rel, shared_gate), "trellis_k4_pmcgx_rot");
    let whole_gate = Offer::packed(&rel, gate).unwrap();
    let cut_gate = rel.packed_axes(gate, (1, 1), (1, 0, 128)).unwrap();
    let k4_form = trellis::form_for(4, trellis::Codebook::Pmcgx).unwrap();
    assert_eq!(
        Some(cut_gate),
        k4_form.share(&whole_gate, [1, 2, 128 * 128], [1, 1])
    );

    let wf = |sub: &Path, prof: &str, items: &[(&str, &str, [f32; 2])]| {
        let m = [("format", "exlr8-v2"), ("model_profile", prof)];
        let mut by: std::collections::BTreeMap<&str, Vec<_>> = Default::default();
        for &(file, name, v) in items {
            by.entry(file)
                .or_default()
                .push((name, "F32", vec![2], floats(&v)));
        }
        for (file, ts) in by {
            write_meta(&sub.join(format!("{file}.safetensors")), &m, &ts);
        }
    };
    let cf = |r: &Release, want: &[(&str, [f32; 2])]| {
        assert!(r.notes().is_empty(), "{:?}", r.notes());
        for &(n, v) in want {
            assert_eq!(r.floats(n).unwrap(), v, "{n}");
        }
    };

    // Dense `qwen4` profile works without experts.
    let q4_dir = dir.join("qwen4_dense");
    wf(
        &q4_dir,
        "qwen4",
        &[
            ("exlr8-vocab", "embed_tokens.weight", [2.0, 3.0]),
            ("exlr8-dense-text-000", "mlp.gate_proj.weight", [7.0, 8.0]),
            ("exlr8-dense-vision-000", "norm1.bias", [9.0, 10.0]),
        ],
    );
    let q4_l0 = "model.language_model.layers.0.mlp.gate_proj.weight";
    cf(
        &Release::open(&q4_dir),
        &[
            (q4_l0, [7.0, 8.0]),
            ("model.visual.blocks.0.norm1.bias", [9.0, 10.0]),
        ],
    );

    // Text-only `qwen4_moe_text` profile uses `model.layers.` prefix.
    let qt_dir = dir.join("qwen4_text");
    wf(
        &qt_dir,
        "qwen4_moe_text",
        &[
            ("dense/exlr8-vocab", "embed_tokens.weight", [4.0, 5.0]),
            ("dense/exlr8-vocab", "lm_head.weight", [6.0, 7.0]),
            (
                "dense/exlr8-dense-text-000",
                "self_attn.q_norm.weight",
                [1.5, 2.5],
            ),
        ],
    );
    cf(
        &Release::open(&qt_dir),
        &[
            ("model.embed_tokens.weight", [4.0, 5.0]),
            ("lm_head.weight", [6.0, 7.0]),
            ("model.layers.0.self_attn.q_norm.weight", [1.5, 2.5]),
        ],
    );

    // Sparse `fish_omni` profile disambiguates `gdn`/`attn` and tower groups.
    let fo_dir = dir.join("fish_omni");
    let cb = "audio_decoder.codebook_embeddings.weight";
    wf(
        &fo_dir,
        "fish_omni",
        &[
            ("exlr8-vocab", "embed_tokens.weight", [1.0, 2.0]),
            ("exlr8-vocab", "lm_head.weight", [3.0, 4.0]),
            ("exlr8-vocab", "norm.weight", [0.5, 0.25]),
            ("exlr8-dense-gdn-000", "linear_attn.dt_bias", [0.1, 0.2]),
            (
                "exlr8-dense-attn-003",
                "self_attn.q_norm.weight",
                [0.3, 0.4],
            ),
            ("exlr8-dense-mtp_shared-000", "enorm.weight", [0.5, 0.6]),
            ("exlr8-dense-mtp-000", "hnorm.weight", [0.7, 0.8]),
            ("exlr8-dense-global-000", cb, [0.9, 1.1]),
        ],
    );
    write_layer_projs(&fo_dir, 0, &[4], ".pmcgx", true);
    let m = r#"{"layers":{"0":{"gate":[[4,4,4,4],[4,4,4,4]],"up":[[4,4,4,4],[4,4,4,4]],"down":[4,4],"shared":{"gate":[4,4,4,4],"up":[4,4,4,4],"down":4}}}}"#;
    write_manifest(&fo_dir, "bit400", m);
    let fo = exlr8::open_manifest(&fo_dir, Some("bit400")).unwrap();
    let g0 = "model.language_model.layers.0.linear_attn.dt_bias";
    let a3 = "model.language_model.layers.3.self_attn.q_norm.weight";
    cf(
        &fo,
        &[
            ("model.language_model.embed_tokens.weight", [1.0, 2.0]),
            ("lm_head.weight", [3.0, 4.0]),
            ("model.language_model.norm.weight", [0.5, 0.25]),
            (g0, [0.1, 0.2]),
            (a3, [0.3, 0.4]),
            ("audio_decoder_mtp_shared.layers.0.enorm.weight", [0.5, 0.6]),
            ("audio_decoder_mtp.layers.0.hnorm.weight", [0.7, 0.8]),
            (cb, [0.9, 1.1]),
        ],
    );
    assert_eq!(form_name(&fo, gate), "trellis_k4_pmcgx");
    assert_eq!(form_name(&fo, shared_gate), "trellis_k4_pmcgx_rot");

    // Dense manifest overrides fail closed on multi-group layouts.
    let bad_meta = r#"{"layers":{"0":{"gate":4,"up":4,"down":4}}}"#;
    write_meta(
        &dir.join("manifests/exlr8-manifest-badqh.safetensors"),
        &[("format", "exlr8-v4-manifest"), ("manifest", bad_meta)],
        &[("dense.L000.self_attn.q_proj.k4.suh", "F16", vec![128], side)],
    );
    let err = Release::open(&dir).manifest("badqh").err().unwrap();
    assert!(err.to_string().contains("multi-group"), "{err}");

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn group_profiles() {
    check_group_profiles();
    check_mtp_extra();
    check_qwen4_groups();
}
