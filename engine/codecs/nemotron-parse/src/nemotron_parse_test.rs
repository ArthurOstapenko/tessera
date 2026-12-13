use super::{CLIP_MEAN, CLIP_STD, PATCH, PATCH_DIM, interpolate_pos, prepare_rgb};
use tessera_codec::synthetic_rgb;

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

fn ref_interpolate_pos(
    pos_table: &[f32],
    grid: usize,
    hidden: usize,
    rows: usize,
    cols: usize,
    content_h: usize,
    content_w: usize,
) -> Vec<f32> {
    let c_rows = content_h.div_ceil(PATCH);
    let c_cols = content_w.div_ceil(PATCH);
    let (wy, wx) = if c_rows.min(c_cols) == 1 {
        (
            super::adaptive_avg(grid, c_rows),
            super::adaptive_avg(grid, c_cols),
        )
    } else {
        (
            super::aa_bilinear(grid, c_rows),
            super::aa_bilinear(grid, c_cols),
        )
    };
    let mut tmp = vec![0.0f32; grid * c_cols * hidden];
    for r in 0..grid {
        for (c, (x0, ws)) in wx.iter().enumerate() {
            for (dx, &w) in ws.iter().enumerate() {
                for d in 0..hidden {
                    tmp[(r * c_cols + c) * hidden + d] +=
                        w * pos_table[(r * grid + x0 + dx) * hidden + d];
                }
            }
        }
    }
    let mut cpos = vec![0.0f32; c_rows * c_cols * hidden];
    for (r, (y0, ws)) in wy.iter().enumerate() {
        for (dy, &w) in ws.iter().enumerate() {
            for i in 0..c_cols * hidden {
                cpos[r * c_cols * hidden + i] += w * tmp[(y0 + dy) * c_cols * hidden + i];
            }
        }
    }
    let (gy, gx) = (
        super::grid_axis(rows, content_h, c_rows),
        super::grid_axis(cols, content_w, c_cols),
    );
    let mut out = vec![0.0f32; rows * cols * hidden];
    for (r, &(y0, y1, wy0, wy1)) in gy.iter().enumerate() {
        for (c, &(x0, x1, wx0, wx1)) in gx.iter().enumerate() {
            for d in 0..hidden {
                let a = wy0 * cpos[(y0 * c_cols + x0) * hidden + d]
                    + wy1 * cpos[(y1 * c_cols + x0) * hidden + d];
                let b = wy0 * cpos[(y0 * c_cols + x1) * hidden + d]
                    + wy1 * cpos[(y1 * c_cols + x1) * hidden + d];
                out[(r * cols + c) * hidden + d] = wx0 * a + wx1 * b;
            }
        }
    }
    out
}

#[test]
fn pos_matches_ref() {
    let (grid, hidden) = (16, 12);
    let table: Vec<f32> = (0..grid * grid * hidden)
        .map(|i| ((i * 37 + 11) % 997) as f32 * 0.002 - 1.0)
        .collect();
    for (ch, cw) in [
        (16usize * 16, 175usize),
        (175, 16 * 16),
        (211, 143),
        (12, 180),
        (16 * 16, 16 * 16),
    ] {
        let rows = ch.div_ceil(PATCH);
        let cols = cw.div_ceil(PATCH * 4) * 4;
        let got = interpolate_pos(&table, grid, hidden, rows, cols, ch, cw);
        let want = ref_interpolate_pos(&table, grid, hidden, rows, cols, ch, cw);
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "ch={ch} cw={cw} max_err={max_err}");
    }
}
