//! Layout and ROCm probes for the on-GPU sampler.

use tessera_gpukit::sample::SampleRow;

#[test]
fn sample_row_layout() {
    assert_eq!(std::mem::size_of::<SampleRow>(), 20);
    assert_eq!(std::mem::align_of::<SampleRow>(), 4);
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_lane_probe() {
    use tessera_gpukit::Error;
    use tessera_gpukit::rocm::lanes_checked;
    let failed = Error::Rocm("hiprtc: bad target".into());
    let text = lanes_checked(Err(failed)).unwrap_err().to_string();
    assert!(text.contains("warpSize read failed"), "{text}");
    assert!(text.contains("bad target"), "{text}");
    assert!(lanes_checked(Ok(0)).is_err());
    assert_eq!(lanes_checked(Ok(32)).unwrap(), 32);
}

#[cfg(feature = "rocm")]
#[test]
fn rocm_gcn_arch_parse() {
    use std::ffi::c_char;
    use tessera_gpukit::rocm::parse_arch;

    let c_buf = |text: &str| {
        let mut buf = [0 as c_char; 256];
        for (dst, &b) in buf.iter_mut().zip(text.as_bytes()) {
            *dst = b as c_char;
        }
        buf
    };
    assert_eq!(
        parse_arch(&c_buf("gfx1151")),
        Some(("gfx1151".into(), "gfx1151".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx1201")),
        Some(("gfx1201".into(), "gfx1201".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx942:sramecc+:xnack-")),
        Some(("gfx942".into(), "gfx942:sramecc+:xnack-".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx90a:sramecc+:xnack+")),
        Some(("gfx90a".into(), "gfx90a:sramecc+:xnack+".into()))
    );
    assert_eq!(
        parse_arch(&c_buf("gfx11-generic")),
        Some(("gfx11-generic".into(), "gfx11-generic".into()))
    );
    let full = [b'a' as c_char; 4];
    assert_eq!(parse_arch(&full), Some(("aaaa".into(), "aaaa".into())));
    for bad in ["", "   ", ":xnack-", "gfx1151:", "../gfx1151", "1151"] {
        assert_eq!(parse_arch(&c_buf(bad)), None, "bad={bad:?}");
    }
    assert_eq!(parse_arch(&[0xffu8 as c_char, 0]), None);
}
