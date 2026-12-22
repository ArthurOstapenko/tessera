use crate::testing::fixtures::{
    GGUF_IDS as IDS, READ_MODES, big_f32, check_readers, gguf_nested as nested,
    gguf_sample as sample, gguf_scalars as scalars,
};
use crate::testing::{bf16_bytes, floats};
use crate::{Error, Gguf, GgufTensor, GgufType, Meta, Offer, Stored, write_gguf};

fn open(bytes: &[u8]) -> Result<Gguf, Error> {
    let path = tessera_testkit::stage("checkpoint.gguf", bytes);
    let result = Gguf::open(&path);
    std::fs::remove_file(path).unwrap();
    result
}

fn metadata(g: &Gguf) {
    for (ty, expected) in IDS.into_iter().zip(scalars()) {
        assert_eq!(g.meta(&format!("t{ty}")), Some(&expected));
    }
    assert_eq!(g.str("t8"), Some("hello"));
    assert_eq!(g.strs("strings").unwrap(), ["hello"]);
    assert_eq!(g.u32s("integers").unwrap(), [1, 2]);
    assert_eq!(g.u64("positive"), Some(3));
    assert_eq!(g.u64("t5"), None);
    assert_eq!(g.u64("t4"), Some(11));
    assert_eq!(g.u64("t10"), Some(13));
    assert_eq!(g.f32("t12"), Some(2.5));
    assert_eq!(g.f32("t6"), Some(1.5));
    assert_eq!(g.meta("empty"), Some(&Meta::Array(vec![])));
    assert_eq!(g.meta("nested"), Some(&nested()));
}

fn rejected(bytes: &[u8]) {
    assert!(matches!(open(bytes), Err(Error::Format(_))));
}

fn table_at(bytes: &[u8]) -> usize {
    bytes
        .windows(9)
        .position(|w| w == [1, 0, 0, 0, 0, 0, 0, 0, b'f'])
        .unwrap()
}

#[test]
fn reads_gguf() {
    for alignment in [1, 32, 64] {
        let bytes = sample(alignment);
        let g = open(&bytes).unwrap();
        metadata(&g);
        assert_eq!(g.floats("f").unwrap(), [1.25, -2.5]);
        assert_eq!(g.floats("h").unwrap(), [1., -2.]);
        assert_eq!(g.floats("b").unwrap(), [1.5, -2.25]);
        assert_eq!(g.bytes("q8").unwrap(), (GgufType::Q8_0, 32, vec![23; 34]));
        assert_eq!(g.bytes("q4").unwrap(), (GgufType::Q4_0, 32, vec![45; 18]));
        assert_eq!(
            g.bytes("rfp4").unwrap(),
            (GgufType::Q4_0RocmFp4, 32, vec![12; 18])
        );
        assert_eq!(
            g.bytes("rfp4f").unwrap(),
            (GgufType::Q4_0RocmFp4Fast, 32, vec![34; 17])
        );
        assert_eq!(
            g.bytes("rfp2").unwrap(),
            (GgufType::Q2_0RocmFpX, 32, vec![56; 10])
        );
        assert_eq!(g.dims("q8").unwrap(), [32]);
        assert!(matches!(g.floats("q4"), Err(Error::DType(_))));
        assert!(matches!(g.elements("absent"), Err(Error::Missing(_))));
        assert!(g.has("q8") && !g.has("absent"));
        let slices = g.slices();
        let names: Vec<&str> = slices.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["b", "f", "h", "q4", "q8", "rfp2", "rfp4", "rfp4f"]);
        assert_eq!((slices[0].elements(), slices[0].stored), (2, Stored::BF16));
        let q8 = &slices[4];
        assert_eq!(
            (q8.elements(), q8.stored),
            (32, Stored::Form(&tessera_engine::block::Q8_0))
        );
        assert_eq!(
            slices[5].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP2)
        );
        assert_eq!(
            slices[6].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP4)
        );
        assert_eq!(
            slices[7].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP4_FAST)
        );
        assert_eq!(Offer::packed(&g, "b").unwrap().len(), 4);
        assert_eq!(Offer::packed(&g, "q8").unwrap(), vec![23; 34]);
        assert!(matches!(Offer::packed(&g, "f"), Err(Error::DType(_))));
        let mut v2 = bytes.clone();
        v2[4] = 2;
        assert!(open(&v2).is_ok());
    }
}

#[test]
fn rejects_damage() {
    let good = sample(64);
    for end in 0..good.len() {
        rejected(&good[..end]);
    }
    let at = table_at(&good);
    for (i, value) in [(0, 0), (4, 4), (8, 255), (24, 255), (at + 8, 255)] {
        let mut bad = good.clone();
        bad[i] = value;
        rejected(&bad);
    }
    for alignment in [0, 3] {
        rejected(&sample(alignment));
    }
    for (lo, hi) in [(9, 13), (13, 21), (25, 33)] {
        let mut bad = good.clone();
        bad[at + lo..at + hi].copy_from_slice(&u64::MAX.to_le_bytes()[..hi - lo]);
        rejected(&bad);
    }
    let mut bad = good.clone();
    bad[at + 21..at + 25].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(open(&bad), Err(Error::DType(s)) if s.contains("f") && s.contains("99")));
    bad[at + 21..at + 25].copy_from_slice(&107u32.to_le_bytes());
    assert!(matches!(open(&bad), Err(Error::DType(s)) if s.contains("107") && s.contains("111")));
    // Trailing payload, zero-padded end, and non-zero padding.
    let mut tail = good.clone();
    tail.extend_from_slice(b"powershell -w hidden");
    rejected(&tail);
    let mut padded = good.clone();
    padded.resize(good.len().next_multiple_of(64), 0);
    assert!(open(&padded).is_ok());
    padded.push(0);
    rejected(&padded);
    let mut dirty = good.clone();
    dirty[good.len() - 19] = 1;
    rejected(&dirty);
}

#[test]
fn reads_and_max_readers() {
    use tessera_engine::Reads;
    let f = [1.25f32, -2.5, 3.0, -4.5, 5.25, -6.75];
    let (fb, bb, bc) = (floats(&f), bf16_bytes(&f), bf16_bytes(&[0.0; 6]));
    let big = big_f32();
    let t = |n: &str, ty, d: &[u64], bytes| GgufTensor {
        name: n.into(),
        ty,
        dims: d.into(),
        bytes,
    };
    let m = [("general.alignment".into(), Meta::U32(32))];
    let raw = write_gguf(
        &m,
        &[
            t("f", GgufType::F32, &[2, 3], fb.clone()),
            t("b", GgufType::BF16, &[2, 3], bb.clone()),
            t("b2", GgufType::BF16, &[2, 3], bb.clone()),
            t("b3", GgufType::BF16, &[2, 3], bc),
            t("big", GgufType::F32, &[big.len() as u64], floats(&big)),
        ],
    );
    let p = tessera_testkit::stage("gguf_reads.gguf", &raw);
    let want = check_readers(&p);
    for &r in READ_MODES {
        let g = Gguf::open_with(&p, r).unwrap();
        assert!((g.reads(), g.max_readers(), Offer::max_readers(&g)) == (r, want, want));
        assert!(g.bytes("f").unwrap().2 == fb && g.floats("f").unwrap() == f);
        assert!(Offer::float_rows(&g, "f", (1, 2)).unwrap() == f[2..6]);
        assert!(Offer::packed(&g, "b").unwrap() == bb);
        assert!(Offer::packed_rows(&g, "b", (1, 2)).unwrap() == bb[4..12]);
        assert!(g.same_bytes("b", "b2").unwrap() && !g.same_bytes("b", "b3").unwrap());
        assert!(g.floats("big").unwrap() == big);
        let o = crate::open_with(&p, None, r).unwrap();
        assert!(o.max_readers() == want && o.floats("f").unwrap() == f);
        assert!(o.packed("b").unwrap() == bb && o.floats("big").unwrap() == big);
    }
    let w = |v| write_gguf(&m, &[t("f", GgufType::F32, &[4], floats(&[v; 4]))]);
    let orig = tessera_testkit::stage("g_d1.gguf", &w(1.0));
    let repl = tessera_testkit::stage("g_d2.gguf", &w(2.0));
    let g = Gguf::open_with(&orig, Reads::Direct).unwrap();
    std::fs::rename(&repl, &orig).unwrap();
    assert!(g.floats("f").unwrap() == [1.0; 4]);
    let fresh = Gguf::open_with(&orig, Reads::Direct).unwrap();
    assert!(fresh.floats("f").unwrap() == [2.0; 4]);
    let _ = [p, orig].map(std::fs::remove_file);
}
