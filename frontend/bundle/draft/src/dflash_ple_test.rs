use crate::dflash_ple::resolve_target_vocab as resolve;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::dflash::{TargetVocab, TargetVocabVariant};

struct Mem(Vec<(Slice, Vec<u8>)>);

impl Mem {
    fn get(&self, n: &str) -> &(Slice, Vec<u8>) {
        self.0.iter().find(|(s, _)| s.name == n).unwrap()
    }
}

impl Offer for Mem {
    fn slices(&self) -> Vec<Slice> {
        self.0.iter().map(|(s, _)| s.clone()).collect()
    }
    fn floats(&self, n: &str) -> Result<Vec<f32>, Error> {
        Ok(self.get(n).1.iter().map(|&b| b as f32).collect())
    }
    fn float_rows(&self, _: &str, _: (usize, usize)) -> Result<Vec<f32>, Error> {
        unreachable!()
    }
    fn packed(&self, n: &str) -> Result<Vec<u8>, Error> {
        Ok(self.get(n).1.clone())
    }
    fn share_align(&self, _: &str) -> Option<[usize; 2]> {
        Some([64, 128])
    }
    fn packed_axis(&self, n: &str, ax: u32, (s, c): (usize, usize)) -> Result<Vec<u8>, Error> {
        let (sl, b) = self.get(n);
        assert_eq!(ax, 1);
        let cols = sl.shape[1];
        Ok((0..sl.shape[0])
            .flat_map(|r| b[r * cols + s..r * cols + s + c].iter().copied())
            .collect())
    }
}

#[test]
fn target_vocab_resolution() {
    let d = tessera_testkit::Scratch::new("tv-res");
    let (tgt, drf, f) = (d.join("tgt"), d.join("drf"), "t/v.safetensors");
    let put = |p: std::path::PathBuf, b: &[u8]| {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b).unwrap();
        p
    };
    let v0 = "dense/exlr8-vocab.safetensors";
    let bf = "dense/bf16/exlr8-vocab.safetensors";
    let base = put(tgt.join(v0), b"stock-vocab");
    let over = put(drf.join(f), b"override-vocab");
    let obf = put(drf.join(bf), b"bf16-over");
    let hb = "8cdbbb887e6604579c05941332ebc06ccea9c25e1769ed663a3db2d28015ee31";
    let ho = "5e18054ddb1d27cab7a67ac326d1f29869915398aaed33f622bb960f6bef3447";
    let hbb = "2c4fff787e9798d33be125f06be0c238a5a7e283c1f3c07398a98626a8dfd3b3";
    let hbo = "5fcc6ae9fc61d7923c636879533a3d610e9a7ea660bbd1db51c5d894ada5dc46";
    put(tgt.join(format!("hashes/{v0}.sha256")), hb.as_bytes());
    let mv = |a: [&str; 3]| TargetVocabVariant {
        file: a[0].into(),
        sha256: a[1].into(),
        base_sha256: a[2].into(),
    };
    let mk = |p, vs: &[[&str; 3]]| TargetVocab {
        primary: mv(p),
        variants: vs.iter().copied().map(mv).collect(),
    };
    let (sub, z, cold) = (drf.join("drafter"), "0".repeat(64), d.join("cold"));
    let (h, n, dr) = (d.join("hf-headers"), "exlr8-vocab.safetensors", "drafter");
    let (hbf, m4) = (h.join("bf16"), "manifests/exlr8-manifest-bit429.json");
    let (dual, one) = (mk([f, ho, hb], &[[bf, hbo, hbb]]), mk([f, ho, hb], &[]));
    put(sub.join(f), b"drafter-own-vocab");
    for r in [&cold, &tgt, &hbf] {
        put(r.join(bf), b"bf16-base");
        put(r.join(format!("hashes/{bf}.sha256")), hbb.as_bytes());
        put(r.join(m4), br#"{"dense":["bf16"]}"#);
    }
    put(tgt.join("manifests/exlr8-manifest-bit201.json"), b"{}");
    let (m0, m1, td) = (Some("bit201"), Some("bit429"), [&tgt, &drf, &drf]);
    let (v, a, b, c) = (put(h.join(n), b"h"), h.join("b"), h.join("r"), h.join("s"));
    let (hn, hf) = (mk([n, &z, &z], &[]), mk([f, &z, &z], &[]));
    let (ad, bd, cd) = (a.join(dr), b.join(dr), c.join(dr));
    put(ad.join(f), b"d");
    for (dirs, m, tv, want) in [
        (td, m0, &one, over.clone()),
        ([&tgt, &sub, &drf], m0, &one, over.clone()),
        ([&cold, &sub, &drf], m1, &dual, obf.clone()),
        ([&tgt, &sub, &drf], m0, &dual, over),
        ([&tgt, &sub, &drf], m1, &dual, obf),
        ([&h, &h, &h], None, &hn, v),
        ([&h, &ad, &a], None, &hf, put(a.join(f), b"r")),
        ([&h, &bd, &b], None, &hf, put(b.join(f), b"r")),
        ([&h, &cd, &c], None, &hf, put(cd.join(f), b"s")),
        ([&hbf, &bd, &b], m1, &dual, put(b.join(bf), b"r")),
    ] {
        assert_eq!(resolve(dirs.map(AsRef::as_ref), m, tv).unwrap(), want);
    }
    assert_eq!(std::fs::read(&base).unwrap(), b"stock-vocab");
    for (dirs, m, tv, w) in [
        (td, m0, mk([f, ho, &z], &[]), "base"),
        (td, m0, mk([f, &z, hb], &[]), "override"),
        (td, m0, mk(["x", ho, hb], &[]), "not found"),
        ([&tgt, &sub, &drf], m1, one, "base"),
        ([&h, &h.join(dr), &h], None, hn, "not found"),
    ] {
        let err = resolve(dirs.map(AsRef::as_ref), m, &tv).unwrap_err();
        assert!(err.to_string().contains(w), "{err}");
    }
}

#[test]
fn read_d2t_checks() {
    use crate::dflash_ple::read_d2t;
    let (d, empty) = (tessera_testkit::Scratch::new("d2t"), Mem(Vec::new()));
    let put = |dt: &str, raw: &[u8]| {
        let n = raw.len();
        let mut h = format!(r#"{{"d2t":{{"dtype":"{dt}","shape":[3],"data_offsets":[0,{n}]}}}}"#)
            .into_bytes();
        h.resize(h.len().next_multiple_of(8), b' ');
        let buf = [(h.len() as u64).to_le_bytes().as_slice(), &h, raw].concat();
        std::fs::write(d.join("d2t.safetensors"), buf).unwrap();
    };
    let b = |xs: &[u32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let i = |xs: &[i32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let l = |xs: &[i64]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    for (dt, raw, ok) in [
        ("U32", b(&[2, 9, 15]), Some(vec![2, 9, 15])),
        ("I32", i(&[1, 4, 8]), Some(vec![1, 4, 8])),
        ("I32", i(&[1, -1, 8]), None),
        ("I64", l(&[0, 7, 14]), Some(vec![0, 7, 14])),
    ] {
        put(dt, &raw);
        assert_eq!(read_d2t(&d, &empty, 3, 16).ok(), ok);
    }
    put("U32", &b(&[2, 9, 15]));
    assert!(read_d2t(&d, &empty, 3, 15).is_err() && read_d2t(&d, &empty, 4, 16).is_err());
}

#[test]
fn overlay_d2t_head() {
    use crate::dflash::Overlay;
    let mk = |n: &str, r: usize, c: usize, k: u8| {
        let sl = tessera_bundle_core::testing::slice(n, [r, c], Stored::BF16);
        (sl, (0..r * c).map(|i| k + i as u8).collect())
    };
    let (h, e) = ("lm_head.weight", "embed_tokens.weight");
    let tgt = Mem(vec![mk(e, 6, 4, 100), mk(h, 6, 4, 0)]);
    let drf = Mem(vec![mk("norm.weight", 1, 4, 50)]);
    let ov = Overlay::with_d2t(&drf, &tgt, Some(&[5, 1, 3]));
    let sh = |n: &str| ov.slices().into_iter().find(|s| s.name == n).unwrap().shape;
    assert_eq!((sh(h), sh(e)), (vec![3, 4], vec![6, 4]));
    let f_all = [20., 21., 22., 23., 4., 5., 6., 7., 12., 13., 14., 15.];
    let p_all = [20, 21, 22, 23, 4, 5, 6, 7, 12, 13, 14, 15];
    assert_eq!(ov.floats(h).unwrap(), f_all);
    assert_eq!(ov.float_rows(h, (1, 2)).unwrap(), &f_all[4..]);
    assert_eq!(ov.packed(h).unwrap(), p_all);
    assert_eq!(ov.packed_rows(h, (0, 2)).unwrap(), &p_all[..8]);
    let ax = ov.packed_axis(h, 1, (1, 2)).unwrap();
    let axes = ov.packed_axes(h, (1, 2), (1, 2, 2)).unwrap();
    assert_eq!((ax, axes), (vec![21, 22, 5, 6, 13, 14], vec![6, 7, 14, 15]));
    assert!(ov.raw_span(h).unwrap().is_none());
    let own = Mem(vec![mk(h, 3, 4, 90)]);
    let own_ov = Overlay::with_d2t(&own, &tgt, Some(&[5, 1, 3]));
    assert_eq!(own_ov.packed(h).unwrap()[0], 90);
    let align = (ov.share_align(h), ov.share_align(e));
    assert_eq!(align, (Some([1, 128]), Some([64, 128])));
}

#[test]
fn mistral5_target_spec() {
    use crate::dflash_ple::{shared_rules, target_mixes, target_spec};
    use tessera_bundle_core::{Overrides, testing::slice};
    let dir = tessera_testkit::Scratch::new("dflash-mistral5-spec");
    let ov = Overrides::default();
    let params = r#"{"dim":3072,"vocab_size":262144,"n_heads":16,"n_kv_heads":1,"head_dim":256,"hidden_dim":12288,"norm_eps":1e-5,"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-","gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64},"dsa":{"n_heads":4,"head_dim":128,"topk":2048},"moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768},"residual":{"wide_residual":{"num_residuals":3}}}"#;
    std::fs::write(dir.join("params.json"), params).unwrap();
    let sp = target_spec(&dir, &ov).unwrap();
    let got = (sp.vocab, sp.hidden, sp.layers, sp.tied);
    assert_eq!(got, (262_144, 3072, 40, false));
    assert!(!target_mixes(&dir, &ov).unwrap());
    let s = |n| slice(n, [262_144, 3072], Stored::BF16);
    let rules = shared_rules(&[s("mm_embeddings.tok_embeddings.weight"), s("output.weight")]);
    assert!(rules.contains(&("embed".into(), "mm_embeddings.tok_embeddings".into())));
    assert!(rules.contains(&("head".into(), "output".into())));
    let ldir = tessera_testkit::Scratch::new("dflash-loop-spec");
    let lcfg = r#"{"text_config":{"vocab_size":154880,"hidden_size":6144,"num_hidden_layers":78,"loop_layers":28,"loop_cycles":2}}"#;
    std::fs::write(ldir.join("config.json"), lcfg).unwrap();
    assert_eq!(target_spec(&ldir, &ov).unwrap().layers, 106);
    let em = "model.language_model.embed_tokens";
    assert!(shared_rules(&[s(&format!("{em}.weight"))]).contains(&("embed".into(), em.into())));

    // Readout tap_mode accepts Mistral 5 sublayer ids up to 72.
    let ddir = tessera_testkit::Scratch::new("dflash-mistral5-readout");
    let draft_json = r#"{"vocab_size":262144,"hidden_size":3072,"intermediate_size":9216,"num_hidden_layers":5,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,"rms_norm_eps":1e-5,"rope_theta":1000000.0,"tie_word_embeddings":false,"is_causal":true,"use_sliding_window":true,"sliding_window":2048,"block_size":16,"dflash_config":{"arch":"A","block_size":16,"mask_token_id":262143,"tap_mode":"readout","target_layer_ids":[5,21,39,57,72],"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":32}}"#;
    std::fs::write(ddir.join("config.json"), draft_json).unwrap();
    let cfg = crate::dflash_ple::read_plain_config([&dir, &ddir], &ov, &ov, sp, false, [1, 4096])
        .unwrap();
    assert!(cfg.readout_taps && cfg.causal && cfg.sliding_window == Some(2048));
    assert_eq!(cfg.tap_layers(), vec![4006, 4022, 4040, 4058, 4073]);
    std::fs::write(ddir.join("config.json"), draft_json.replace("72]", "73]")).unwrap();
    assert!(
        crate::dflash_ple::read_plain_config([&dir, &ddir], &ov, &ov, sp, false, [1, 4096])
            .is_err()
    );
}
