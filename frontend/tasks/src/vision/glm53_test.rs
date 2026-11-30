use super::glm53::{PATCH, PATCH_DIM, pack_batch, plan, prepare_rgb, span_of};
use super::synthetic_rgb;
use super::tower::{append_chunk_embeds, expand_prompt};

#[test]
fn span_geometry_checks() {
    for (h, w, want) in [
        (8, 8, 20),
        (16, 16, 72),
        (28, 28, 210),
        (178, 178, 8010),
        (16_000, 2, 16_000),
    ] {
        assert_eq!(span_of(h, w).unwrap(), want);
    }
    for (h, w) in [(0, 8), (7, 8), (6, 6), (180, 180), (16_002, 2)] {
        assert!(span_of(h, w).is_err(), "{h}x{w} should fail");
    }
}

#[test]
fn plan_and_pack_parity() {
    // Small images below 16 tokens scale to multiples of 28.
    let small = plan(50, 50).unwrap();
    assert_eq!((small.target_h, small.target_w), (112, 112));
    assert_eq!((small.content_h, small.content_w), (112, 112));

    // Above 16-token floor: never upscales, zero-pads right/bottom.
    let rect = plan(150, 120).unwrap();
    assert_eq!((rect.target_w, rect.target_h), (168, 140));
    assert_eq!((rect.content_w, rect.content_h), (150, 120));

    let im = synthetic_rgb(150, 120, 3);
    let prep = prepare_rgb(&im.pixels, im.width, im.height).unwrap();
    assert_eq!((prep.vit_h, prep.vit_w), (10, 12));
    // Right and bottom pad border must be black (0u8).
    let last_px = ((140 - 1) * 168 + (168 - 1)) * 3;
    assert_eq!(&prep.rgb[last_px..last_px + 3], [0, 0, 0]);

    let batch = pack_batch(&[prep]);
    assert_eq!(batch.total_m, 30);
    assert_eq!(batch.patches.len(), 30 * 4 * PATCH_DIM);
    assert_eq!(batch.rot_coords.len(), 30 * 4 * 3);
    assert_eq!(batch.bounds.len(), 30 * 4 * 2);
    // First 2x2 merge block coordinates are (0,0), (0,1), (1,0), (1,1).
    assert_eq!(
        &batch.rot_coords[..12],
        [0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0]
    );
    // Temporal frames repeat and match CLIP `(u - mean*255) / (std*255)`.
    let frame = PATCH * PATCH;
    let mean = [0.481_454_66f64, 0.457_827_5, 0.408_210_73];
    let stdv = [0.268_629_54f64, 0.261_302_58, 0.275_777_11];
    let last_base = (batch.total_m * 4 - 1) * PATCH_DIM;
    for c in 0..3 {
        let base = c * 2 * frame;
        assert_eq!(
            &batch.patches[base..base + frame],
            &batch.patches[base + frame..base + 2 * frame]
        );
        let (m, s) = ((mean[c] * 255.0) as f32, (stdv[c] * 255.0) as f32);
        assert!((batch.patches[base] - (im.pixels[c] as f32 - m) / s).abs() < 1e-5);
        assert!((batch.patches[last_base + base + frame - 1] + m / s).abs() < 1e-5);
    }

    // Row-break interleaving and placeholder expansion.
    let (mut emb, mut spans) = (Vec::new(), Vec::new());
    let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    append_chunk_embeds(&[(2, 2)], &raw, 2, Some(&[9.0, 9.0]), &mut emb, &mut spans);
    assert_eq!(
        emb,
        [1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.0]
    );
    let (toks, vp) = expand_prompt(vec![10, 99, 11], 99, spans, emb, 2).unwrap();
    assert_eq!(toks, [10, 99, 99, 99, 99, 99, 99, 11]);
    assert_eq!(
        (vp.spans[0].pos, vp.spans[0].len, vp.spans[0].row_stride),
        (1, 6, 3)
    );
}
