#[test]
fn rocm_lane_probe() {
    use super::context::lanes_checked;
    use crate::Error;
    let failed = Error::Rocm("hiprtc: bad target".into());
    let text = lanes_checked(Err(failed)).unwrap_err().to_string();
    assert!(text.contains("warpSize read failed"), "{text}");
    assert!(text.contains("bad target"), "{text}");
    assert!(lanes_checked(Ok(0)).is_err());
    assert_eq!(lanes_checked(Ok(32)).unwrap(), 32);
}

#[test]
fn rocm_gcn_arch_parse() {
    use super::hip::parse_arch;
    use std::ffi::c_char;

    let c_buf = |text: &str| {
        let mut buf = [0 as c_char; 256];
        for (dst, &b) in buf.iter_mut().zip(text.as_bytes()) {
            *dst = b as c_char;
        }
        buf
    };
    for (text, arch) in [
        ("gfx1151", "gfx1151"),
        ("gfx942:sramecc+:xnack-", "gfx942"),
        ("gfx11-generic", "gfx11-generic"),
    ] {
        assert_eq!(parse_arch(&c_buf(text)), Some((arch.into(), text.into())));
    }
    let full = [b'a' as c_char; 4];
    assert_eq!(parse_arch(&full), Some(("aaaa".into(), "aaaa".into())));
    for bad in ["", "   ", ":xnack-", "gfx1151:", "../gfx1151", "1151"] {
        assert_eq!(parse_arch(&c_buf(bad)), None, "bad={bad:?}");
    }
    assert_eq!(parse_arch(&[0xffu8 as c_char, 0]), None);
}
