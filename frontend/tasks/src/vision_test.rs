use super::api::{EmbedMessage, EmbedPart, EncodedImage, Image};
use super::embed::format_chat;
use super::vision::tower::expand_prompt;
use super::vision::{build_visual, decode_image, decode_uri, expand_spans};
use tessera_http::base64;

#[test]
fn decode_and_format() {
    let rgba = Image {
        width: 32,
        height: 32,
        rgba: vec![128u8; 32 * 32 * 4],
    };
    let png_bytes = rgba.png().unwrap();
    let raw = decode_uri(&format!("data:image/png;base64,{}", base64(&png_bytes))).unwrap();
    assert_eq!(raw, png_bytes);
    let rgb = decode_image(&raw).unwrap();
    assert_eq!((rgb.width, rgb.height), (32, 32));
    let msgs = vec![EmbedMessage {
        role: "user".into(),
        parts: vec![EmbedPart::Image(vec![1]), EmbedPart::Text("hi".into())],
    }];
    let (prompt, imgs) = format_chat(&msgs, true);
    assert!(imgs.len() == 1 && prompt.contains("<|vision_start|><|image_pad|><|vision_end|>hi"));
}

#[test]
fn mrope_and_expansion() {
    use tessera_engine::{VisualPrompt, VisualSpan};

    // Two images with newline stride W+1.
    let span = |pos, len, embed_off, grid_h, grid_w, row_stride| VisualSpan {
        pos,
        len,
        embed_off,
        grid_h,
        grid_w,
        row_stride,
    };
    let vp = VisualPrompt {
        embeddings: vec![1.0; 40],
        hidden: 4,
        spans: vec![span(2, 6, 0, 2, 2, 3), span(10, 4, 6, 2, 1, 2)],
    };
    for (pos, want) in [
        (1, [1, 1, 1]),
        (2, [2, 2, 2]),
        (4, [2, 2, 4]),
        (5, [2, 3, 2]),
        (8, [5, 5, 5]),
        (10, [7, 7, 7]),
        (14, [9, 9, 9]),
    ] {
        assert_eq!(vp.mrope_at(pos), want);
    }
    assert!(vp.embed_at(1).is_none() && vp.embed_at(2).is_some() && vp.embed_at(8).is_none());

    // Placeholder expansion of one span with row breaks.
    let (emb, spans) = (vec![0.0; 12], vec![(6, 0, 2, 2, 3)]);
    let (toks, vp) = expand_prompt(vec![10, 99, 11], 99, spans, emb, 2).unwrap();
    assert_eq!(toks, [10, 99, 99, 99, 99, 99, 99, 11]);
    assert_eq!(
        (vp.spans[0].pos, vp.spans[0].len, vp.spans[0].row_stride),
        (1, 6, 3)
    );
    let enc = |v: f32, prepend| EncodedImage {
        embeddings: vec![v; 4],
        hidden: 2,
        len: 2,
        grid_h: 1,
        grid_w: 2,
        row_stride: 2,
        image_token: 99,
        prepend,
    };
    let (e1, e2) = (enc(1.0, false), enc(2.0, false));
    let (et, es) = expand_spans(vec![10, 99, 11, 99], &[&e1, &e2]).unwrap();
    let ev = build_visual(&[&e1, &e2], es).unwrap();
    assert_eq!(et, [10, 99, 99, 11, 99, 99]);
    assert_eq!(
        (ev.spans[0].pos, ev.spans[1].pos, ev.spans[1].embed_off),
        (1, 4, 2)
    );
    assert_eq!(ev.embed_at(4), Some(&[2.0, 2.0][..]));
    let (p1, p2) = (enc(3.0, true), enc(4.0, true));
    let (pt, ps) = expand_spans(vec![10, 99, 11], &[&p1, &p2]).unwrap();
    assert_eq!(
        (pt, ps[0].pos, ps[0].len),
        (vec![99, 99, 99, 99, 10, 11], 0, 4)
    );
}
