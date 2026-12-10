use super::magic::thumb::{thumbnail, thumbnail_size};
use super::magic::*;
use tessera_tasks::vision::synthetic_rgb;

#[test]
fn reorders_element_keys() {
    let raw = "```json\n{\"aspect_ratio\":\"1:1\",\"compositional_deconstruction\":{\"background\":\"blue\",\"elements\":[{\"desc\":\"sign\",\"text\":\"ПРИВІТ\",\"bbox\":[0,0,100,100],\"type\":\"text\"}]}}\n```";
    let got = parse_t2i_caption(raw, true).unwrap();
    assert_eq!(
        got,
        r#"{"compositional_deconstruction":{"background":"blue","elements":[{"type":"text","text":"ПРИВІТ","desc":"sign"}]}}"#
    );
}

#[test]
fn clamps_lowest_terms_aspect() {
    assert_eq!(lowest_terms_aspect(1920, 1080).unwrap(), "16:9");
    assert_eq!(lowest_terms_aspect(7000, 1000).unwrap(), "6:1");
    assert_eq!(lowest_terms_aspect(100, 900).unwrap(), "1:6");
}

#[test]
fn keeps_brief_whitespace() {
    let raw = r#"{"aspect_ratio":"1:1","prompt":" medium: photograph\n"}"#;
    assert_eq!(parse_brief(raw).unwrap(), " medium: photograph\n");
    assert!(parse_brief(r#"{"prompt":"  "}"#).is_err());
}

#[test]
fn thumbnail_matches_pillow() {
    let sizes = [
        ((4100, 10), (1024, 3)),
        ((1025, 10), (1024, 10)),
        ((3000, 3001), (1024, 1024)),
        ((10, 4100), (2, 1024)),
    ];
    for ((w, h), want) in sizes {
        assert_eq!(thumbnail_size(w, h, 1024), Some(want), "{w}x{h}");
    }
    // Pillow 13 thumbnails of `synthetic_rgb(w, h, 3)`.
    let cases = [
        (
            (37, 23, 8),
            "4173a26073a58173aba273afc473b3e573b95073bd1e73c241a7a560a7a681a7a8a2a7afc4a7b6e5a7b850a7ba1ea7c541dcab60dca981dca0a2dcb0c4dcbee5dcb450dcb61edcca415baf605baf815bb0a25bafc45baee55bae505bb31e5bce4140b36040b58140bea240aec440a0e540a85040af1e40d3",
        ),
        (
            (41, 9, 10),
            "3da3a156a3a471a3aa8ba3ada5a3b1bfa3b5dda3bbdea3be31a3c224a3c63d78a65678a47178aa8b78aaa578b5bf78b5dd78b9de78bb3178c62478c6",
        ),
    ];
    for ((w, h, side), want) in cases {
        let got = thumbnail(&synthetic_rgb(w, h, 3), side);
        let hex: String = got.pixels.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, want, "{w}x{h}");
    }
}
