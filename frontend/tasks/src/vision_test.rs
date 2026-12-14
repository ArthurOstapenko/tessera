use super::api::{EmbedMessage, EmbedPart, Image};
use super::embed::format_chat;
use super::png;
use super::vision::tower::expand_prompt;
use super::vision::{decode_base64, decode_image, decode_uri};

fn b64_enc(bytes: &[u8]) -> String {
    const ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for g in bytes.chunks(3) {
        let n = (u32::from(g[0]) << 16)
            | (u32::from(*g.get(1).unwrap_or(&0)) << 8)
            | u32::from(*g.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i > g.len() {
                '='
            } else {
                ALPHA[((n >> (18 - 6 * i)) & 63) as usize] as char
            });
        }
    }
    out
}

#[test]
fn tower_disconnect() {
    use super::vision::tower::{ModelJobs, vision_reply};
    use super::worker::Stopped;
    let (tx, rx) = std::sync::mpsc::channel();
    let jobs = ModelJobs::new(tx);
    let ask = || vision_reply(&jobs, Box::new(Vec::new)).unwrap_err();
    let worker = std::thread::spawn(move || {
        let (_, reply) = rx.recv().unwrap();
        reply.send(Err("invalid input".into())).unwrap();
        drop(rx.recv().unwrap());
    });
    assert!(!ask().is::<Stopped>());
    assert!(ask().is::<Stopped>());
    worker.join().unwrap();
    assert!(ask().is::<Stopped>());
}

#[test]
fn decode_and_format() {
    let rgba = Image {
        width: 32,
        height: 32,
        rgba: vec![128u8; 32 * 32 * 4],
    };
    let png_bytes = png::encode(&rgba).unwrap();
    let raw = decode_uri(&format!("data:image/png;base64,{}", b64_enc(&png_bytes))).unwrap();
    assert_eq!(raw, png_bytes);
    assert_eq!(decode_base64(" aGVs\n bG8= ").unwrap(), b"hello");
    assert!(decode_base64("ab=c").is_err() && decode_base64("abc").is_err());
    let big: Vec<u8> = (0..300_000usize).map(|i| (i * 31 + 7) as u8).collect();
    assert_eq!(decode_base64(&b64_enc(&big)).unwrap(), big);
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
}
