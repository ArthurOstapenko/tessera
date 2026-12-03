//! Nemotron-3.5-Parse image preprocessing and content-normalized 2D positions.

#[cfg(test)]
mod nemotron_parse_test;

use crate::Error;
use crate::vision::{RgbImage, decode_image, resize_bilinear};

pub(crate) const PATCH: usize = 16;
pub(crate) const MERGE_W: usize = 4;
pub(crate) const PATCH_DIM: usize = 3 * PATCH * PATCH;
pub(crate) const CLS_TOKENS: usize = 10;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Preprocessed page ready for C-RADIOv4 vision encoding.
pub(crate) struct PreparedPage {
    pub(crate) merged: usize,
    pub(crate) patches: Vec<f32>,
    pub(crate) pos_embed: Vec<f32>,
    pub(crate) hidden: usize,
}

/// Preprocesses raw image bytes for C-RADIOv4.
pub(crate) fn prepare_bytes(
    bytes: &[u8],
    max_hw: [usize; 2],
    pos_table: &[f32],
    grid: usize,
    max_merged: usize,
) -> Result<PreparedPage, Error> {
    let im = decode_image(bytes)?;
    prepare_rgb(&im, max_hw, pos_table, grid, max_merged)
}

/// Prepares a decoded RGB image for C-RADIOv4 encoding.
pub(crate) fn prepare_rgb(
    im: &RgbImage,
    max_hw: [usize; 2],
    pos_table: &[f32],
    grid: usize,
    max_merged: usize,
) -> Result<PreparedPage, Error> {
    let [max_h, max_w] = max_hw;
    let aspect = im.width as f64 / im.height as f64;
    let (mut nh, mut nw) = (im.height, im.width);
    if im.height > max_h {
        nh = max_h;
        nw = (nh as f64 * aspect) as usize;
    }
    if nw > max_w {
        nw = max_w;
        nh = (nw as f64 / aspect) as usize;
    }
    let (content_h, content_w) = (nh.max(1), nw.max(1));
    let resized = resize_bilinear(&im.pixels, im.width, im.height, content_w, content_h);

    let pad_h = content_h.div_ceil(PATCH) * PATCH;
    let pad_w = content_w.div_ceil(PATCH * MERGE_W) * (PATCH * MERGE_W);
    let rows = pad_h / PATCH;
    let cols = pad_w / PATCH;
    let merged = rows * (cols / MERGE_W);
    if merged > max_merged {
        return Err(format!("image needs {merged} merged tokens (max {max_merged})").into());
    }

    let mut canvas = vec![255u8; pad_h * pad_w * 3];
    for y in 0..content_h {
        let src = &resized[y * content_w * 3..(y + 1) * content_w * 3];
        canvas[y * pad_w * 3..y * pad_w * 3 + content_w * 3].copy_from_slice(src);
    }

    let mut lut = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = (v as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }

    let n_patches = rows * cols;
    let mut patches = vec![0.0f32; n_patches * PATCH_DIM];
    for pr in 0..rows {
        for pc in 0..cols {
            let dst = &mut patches[(pr * cols + pc) * PATCH_DIM..][..PATCH_DIM];
            for py in 0..PATCH {
                let row_off = (pr * PATCH + py) * pad_w + pc * PATCH;
                for px in 0..PATCH {
                    let pix = &canvas[(row_off + px) * 3..];
                    let off = py * PATCH + px;
                    dst[off] = lut[0][pix[0] as usize];
                    dst[PATCH * PATCH + off] = lut[1][pix[1] as usize];
                    dst[2 * PATCH * PATCH + off] = lut[2][pix[2] as usize];
                }
            }
        }
    }

    let hidden = pos_table.len() / (grid * grid).max(1);
    let pos_embed = interpolate_pos(pos_table, grid, hidden, rows, cols, content_h, content_w);
    Ok(PreparedPage {
        merged,
        patches,
        pos_embed,
        hidden,
    })
}

/// Separable 1D weights for PyTorch antialiased bilinear interpolation.
fn aa_bilinear(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = in_len as f64 / out_len as f64;
    let support = scale.max(1.0);
    let inv = 1.0 / support;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(in_len as isize) as usize;
        let mut ws = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0;
        for j in xmin..xmax {
            let d = ((j as f64 + 0.5) - center) * inv;
            let w = (1.0 - d.abs()).max(0.0);
            ws.push(w);
            sum += w;
        }
        let norm = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        out.push((xmin, ws.into_iter().map(|w| (w * norm) as f32).collect()));
    }
    out
}

/// Separable 1D weights for PyTorch `adaptive_avg_pool2d`.
fn adaptive_avg(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = (i * in_len) / out_len;
        let end = ((i + 1) * in_len).div_ceil(out_len);
        let n = (end - start).max(1);
        out.push((start, vec![1.0 / n as f32; n]));
    }
    out
}

/// Border-clamped bilinear `grid_sample` coordinates matching `hf_prefix_geometry.py`.
fn grid_axis(count: usize, content: usize, bins: usize) -> Vec<(usize, usize, f32, f32)> {
    let mut out = Vec::with_capacity(count);
    let cf = content as f64;
    let max_idx = (bins - 1) as f64;
    for i in 0..count {
        let start = (i * PATCH) as f64;
        let ext = (cf - start).clamp(0.0, PATCH as f64);
        let norm = (start + 0.5 * ext).min(cf) / cf;
        let ix = (norm * bins as f64 - 0.5).clamp(0.0, max_idx);
        let i0 = ix.floor() as usize;
        let i1 = (i0 + 1).min(bins - 1);
        let w1 = (ix - i0 as f64) as f32;
        out.push((i0, i1, 1.0 - w1, w1));
    }
    out
}

/// Content-normalized 2D positional embedding interpolation (`[rows*cols, hidden]`).
pub(crate) fn interpolate_pos(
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
        (adaptive_avg(grid, c_rows), adaptive_avg(grid, c_cols))
    } else {
        (aa_bilinear(grid, c_rows), aa_bilinear(grid, c_cols))
    };

    // Horizontal pass: [grid, grid, hidden] -> [grid, c_cols, hidden].
    let mut tmp = vec![0.0f32; grid * c_cols * hidden];
    for r in 0..grid {
        let src_row = &pos_table[r * grid * hidden..];
        let dst_row = &mut tmp[r * c_cols * hidden..];
        for (c, (x0, ws)) in wx.iter().enumerate() {
            let dst = &mut dst_row[c * hidden..(c + 1) * hidden];
            for (dx, &w) in ws.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let src = &src_row[(x0 + dx) * hidden..][..hidden];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += w * s;
                }
            }
        }
    }

    // Vertical pass: [grid, c_cols, hidden] -> [c_rows, c_cols, hidden].
    let mut content_pos = vec![0.0f32; c_rows * c_cols * hidden];
    let row_len = c_cols * hidden;
    for (r, (y0, ws)) in wy.iter().enumerate() {
        let dst = &mut content_pos[r * row_len..(r + 1) * row_len];
        for (dy, &w) in ws.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let src = &tmp[(y0 + dy) * row_len..][..row_len];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += w * s;
            }
        }
    }

    // Border-clamped bilinear grid_sample onto [rows, cols, hidden].
    let gy = grid_axis(rows, content_h, c_rows);
    let gx = grid_axis(cols, content_w, c_cols);
    let mut out = vec![0.0f32; rows * cols * hidden];
    let mut row_buf = vec![0.0f32; row_len];
    for (r, &(y0, y1, wy0, wy1)) in gy.iter().enumerate() {
        let r0 = &content_pos[y0 * row_len..][..row_len];
        let r1 = &content_pos[y1 * row_len..][..row_len];
        for ((d, &a), &b) in row_buf.iter_mut().zip(r0).zip(r1) {
            *d = wy0 * a + wy1 * b;
        }
        for (c, &(x0, x1, wx0, wx1)) in gx.iter().enumerate() {
            let c0 = &row_buf[x0 * hidden..][..hidden];
            let c1 = &row_buf[x1 * hidden..][..hidden];
            let dst = &mut out[(r * cols + c) * hidden..][..hidden];
            for ((d, &a), &b) in dst.iter_mut().zip(c0).zip(c1) {
                *d = wx0 * a + wx1 * b;
            }
        }
    }
    out
}

fn page_tensors(p: PreparedPage) -> Vec<tessera_engine::Tensor> {
    let total = CLS_TOKENS + p.merged * MERGE_W;
    let cls_ids: Vec<u32> = (0..CLS_TOKENS as u32).collect();
    let mut bounds = Vec::with_capacity(total * 2);
    for _ in 0..total {
        bounds.push(0);
        bounds.push(total as u32);
    }
    vec![
        tessera_engine::Tensor::f32(vec![p.merged, MERGE_W, PATCH_DIM], p.patches),
        tessera_engine::Tensor::f32(vec![p.merged, MERGE_W, p.hidden], p.pos_embed),
        tessera_engine::Tensor::u32(vec![CLS_TOKENS], cls_ids),
        tessera_engine::Tensor::u32(vec![total, 2], bounds),
    ]
}

fn encode_nemotron_parse(
    tower: &super::tower::VisionTower,
    raw_images: &[Vec<u8>],
) -> Result<super::tower::EncodedBatch, Error> {
    let table = tower
        .pos_embed
        .as_deref()
        .ok_or("missing Nemotron-Parse pos_embed table")?;
    let mut all_embeds = Vec::new();
    let mut total_tokens = 0usize;
    let mut hidden = 0usize;
    for bytes in raw_images {
        let page = prepare_bytes(bytes, tower.max_hw, table, tower.pos_grid, tower.max_merged)?;
        let page_tokens = page.merged + 1;
        let floats = tower.run_batch(Box::new(move || page_tensors(page)))?;
        hidden = floats.len() / page_tokens.max(1);
        all_embeds.extend_from_slice(&floats);
        total_tokens += page_tokens;
    }
    let raw_spans = if total_tokens > 0 {
        let n = total_tokens as u32;
        vec![(n, 0, 1, n, n)]
    } else {
        Vec::new()
    };
    Ok((all_embeds, hidden, raw_spans))
}

super::tower::codec!(super::tower::VisionCodec {
    kind: "nemotron_parse",
    model_name: "nemotron_parse",
    image_marks: Some(("<pad>", "<pad>")),
    prepend_visual: true,
    encode: encode_nemotron_parse,
});
