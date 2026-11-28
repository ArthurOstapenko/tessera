use tessera_engine_comm::{Reader, Writer};

#[test]
fn words_roundtrip_bounds() {
    let u32s: Vec<u32> = (0..257u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let u64s: Vec<u64> = (0..129u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let f64s: Vec<f64> = (0..65).map(|i| i as f64 * 0.125 - 4.0).collect();

    let mut w = Writer::default();
    w.u32s(&u32s)
        .u64s(&u64s)
        .f64s(&f64s)
        .u32s(&[])
        .bytes(b"hello");
    assert_eq!(&w.0[..4], &(u32s.len() as u32).to_le_bytes());
    assert_eq!(&w.0[4..8], &u32s[0].to_le_bytes());

    let mut r = Reader(&w.0);
    assert_eq!(r.u32s().unwrap(), u32s);
    assert_eq!(r.u64s().unwrap(), u64s);
    assert_eq!(r.f64s().unwrap(), f64s);
    assert_eq!(r.u32s().unwrap(), Vec::<u32>::new());
    assert_eq!(r.bytes().unwrap(), b"hello");
    assert!(r.is_empty());

    // Truncated huge counts fail immediately without allocating.
    let mut bad = Writer::default();
    bad.u32(u32::MAX);
    assert!(Reader(&bad.0).u32s().is_none());
    assert!(Reader(&bad.0).u64s().is_none());
    assert!(Reader(&bad.0).f64s().is_none());

    let short = &w.0[..w.0.len() - 1];
    let mut rs = Reader(short);
    assert_eq!(rs.u32s().unwrap(), u32s);
    assert_eq!(rs.u64s().unwrap(), u64s);
    assert_eq!(rs.f64s().unwrap(), f64s);
    assert_eq!(rs.u32s().unwrap(), Vec::<u32>::new());
    assert!(rs.bytes().is_none());
}
