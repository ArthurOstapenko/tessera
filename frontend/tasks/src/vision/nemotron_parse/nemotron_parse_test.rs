use super::{CLIP_MEAN, CLIP_STD, PATCH, PATCH_DIM, interpolate_pos, prepare_rgb};
use crate::vision::synthetic_rgb;

#[test]
fn prepare_and_interpolate_pos() {
    let grid = 8;
    let hidden = 4;
    let mut table = vec![0.0f32; grid * grid * hidden];
    for r in 0..grid {
        for c in 0..grid {
            let base = (r * grid + c) * hidden;
            table[base] = r as f32;
            table[base + 1] = c as f32;
            table[base + 2] = 1.0;
            table[base + 3] = -2.0;
        }
    }

    // 20x30 pads to 32x64 -> 2x4 patches -> 2 merged tokens.
    let im = synthetic_rgb(30, 20, 5);
    let page = prepare_rgb(&im, [2048, 1664], &table, grid, 64).unwrap();
    assert_eq!(page.merged, 2);
    assert_eq!(page.patches.len(), 2 * 4 * PATCH_DIM);
    assert_eq!(page.pos_embed.len(), 2 * 4 * hidden);
    // Bottom-right padded pixel is white (255).
    let last_patch = &page.patches[7 * PATCH_DIM..];
    for ch in 0..3 {
        let want = (1.0 - CLIP_MEAN[ch]) / CLIP_STD[ch];
        let got = last_patch[(ch + 1) * PATCH * PATCH - 1];
        assert!((got - want).abs() < 1e-5);
    }
    // Constant channels stay invariant under interpolation and border clamping.
    for p in 0..8 {
        assert!((page.pos_embed[p * hidden + 2] - 1.0).abs() < 1e-4);
        assert!((page.pos_embed[p * hidden + 3] + 2.0).abs() < 1e-4);
    }
    // Exact grid size preserves coordinates identically.
    let id = interpolate_pos(&table, grid, hidden, grid, grid, grid * PATCH, grid * PATCH);
    for (a, b) in id.iter().zip(&table) {
        assert!((a - b).abs() < 1e-5);
    }
}
