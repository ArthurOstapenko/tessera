use crate::limits::{format_limit, too_large};
use crate::parse_size;

#[test]
fn body_limit_formats() {
    for (raw, want) in [
        ("64", Some(64)),
        ("64B", Some(64)),
        ("2k", Some(2 << 10)),
        ("32M", Some(32 << 20)),
        ("256MiB", Some(256 << 20)),
        ("1G", Some(1 << 30)),
        ("0", None),
        ("0M", None),
        ("", None),
        ("-1", None),
        ("+32M", None),
        ("256 M", None),
        ("999999999999T", None),
    ] {
        assert_eq!(parse_size(raw), want, "{raw}");
    }
    for (n, want) in [
        (1, "1 byte"),
        (64, "64 bytes"),
        (64 << 10, "64 KiB"),
        (32 << 20, "32 MiB"),
        (256 << 20, "256 MiB"),
        (1 << 30, "1 GiB"),
    ] {
        assert_eq!(format_limit(n), want, "{n}");
    }
    let oai: serde_json::Value =
        serde_json::from_slice(&too_large("/v1/diarize", 32 << 20)).unwrap();
    assert_eq!(oai["error"]["code"], 413);
    assert_eq!(oai["error"]["type"], "ContentTooLargeError");
    assert_eq!(
        oai["error"]["message"],
        "request body exceeds the 32 MiB limit"
    );
    let ant: serde_json::Value = serde_json::from_slice(&too_large("/v1/messages", 64)).unwrap();
    assert_eq!(ant["type"], "error");
    assert_eq!(ant["error"]["type"], "request_too_large");
    assert_eq!(
        ant["error"]["message"],
        "request body exceeds the 64 bytes limit"
    );
}
