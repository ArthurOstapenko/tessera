//! Mistral 5 Pixtral preprocessing, 2D RoPE, and patch packing.

#[cfg(test)]
mod mistral5_test;

use tessera_codec::{
    Encoded, Error, RawSpan, RgbImage, Room, Tower, VisionCodec, load_upright, parallel_tiles,
    resize_bicubic,
};
use tessera_mem::Tensor;

const PATCH: usize = 14;
const MERGE: usize = 2;
const MERGE_AREA: usize = MERGE * MERGE;
const FACTOR: usize = PATCH * MERGE;
const PATCH_DIM: usize = 3 * PATCH * PATCH;
const HEAD_DIM: usize = 128;
const ROPE_HALF: usize = HEAD_DIM / 2;
const ROPE_QUARTER: usize = HEAD_DIM / 4;
const ROPE_THETA: f64 = 10_000.0;
const DEFAULT_MAX_IMAGE_SIZE: usize = 1540;
const DEFAULT_MAX_MERGED: usize =
    (DEFAULT_MAX_IMAGE_SIZE / FACTOR) * (DEFAULT_MAX_IMAGE_SIZE / FACTOR);
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Resized RGB image and merged patch-grid dimensions.
#[derive(Clone, Debug)]
struct Prepared {
    mh: usize,
    mw: usize,
    rgb: Vec<u8>,
}

/// Total tokens for one image span including delimiters.
fn num_image_tokens(mh: usize, mw: usize) -> usize {
    mh * (mw + 1)
}

/// Decodes an image upright, compositing any alpha channel over white.
fn decode_rgb_white(bytes: &[u8]) -> Result<RgbImage, Error> {
    let img = load_upright(bytes)?;
    let (width, height) = (img.width() as usize, img.height() as usize);
    if width == 0 || height == 0 {
        return Err("image has zero dimension".into());
    }
    let pixels = if img.color().has_alpha() {
        let rgba = img.into_rgba8().into_raw();
        let mut rgb = Vec::with_capacity(width * height * 3);
        for px in rgba.as_chunks::<4>().0 {
            let a = u32::from(px[3]);
            let inv = 255 - a;
            for &ch in &px[..3] {
                rgb.push(((u32::from(ch) * a + 255 * inv + 127) / 255) as u8);
            }
        }
        rgb
    } else {
        img.into_rgb8().into_raw()
    };
    Ok(RgbImage {
        width,
        height,
        pixels,
    })
}

/// Plans `(mh, mw)` merged token grid matching `mistral-common` `ImageEncoder`.
fn plan_grid(
    width: usize,
    height: usize,
    max_image_size: usize,
    max_merged: usize,
) -> Result<(usize, usize), Error> {
    if width == 0 || height == 0 {
        return Err("empty image".into());
    }
    let max_side = if max_image_size == 0 {
        DEFAULT_MAX_IMAGE_SIZE
    } else {
        max_image_size
    };
    let (mut w, mut h) = (width, height);
    let ratio = (h as f64 / max_side as f64).max(w as f64 / max_side as f64);
    if ratio > 1.0 {
        w = ((w as f64 / ratio).round_ties_even() as usize).max(1);
        h = ((h as f64 / ratio).round_ties_even() as usize).max(1);
    }
    let mut mw = (w - 1) / FACTOR + 1;
    let mut mh = (h - 1) / FACTOR + 1;
    if max_merged > 0 && mh * mw > max_merged {
        let scale = (max_merged as f64 / (mh * mw) as f64).sqrt();
        mh = ((mh as f64 * scale).floor() as usize).max(1);
        mw = ((mw as f64 * scale).floor() as usize).max(1);
        while mh * mw > max_merged {
            if mh >= mw && mh > 1 {
                mh -= 1;
            } else if mw > 1 {
                mw -= 1;
            } else {
                return Err(
                    format!("image {width}x{height} exceeds max_merged {max_merged}").into(),
                );
            }
        }
    }
    Ok((mh, mw))
}

fn prepare_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    max_image_size: usize,
    max_merged: usize,
) -> Result<Prepared, Error> {
    if rgb.len() != width.saturating_mul(height).saturating_mul(3) {
        return Err("RGB buffer length mismatch".into());
    }
    let (mh, mw) = plan_grid(width, height, max_image_size, max_merged)?;
    let resized = resize_bicubic(rgb, width, height, mw * FACTOR, mh * FACTOR);
    Ok(Prepared {
        mh,
        mw,
        rgb: resized,
    })
}

/// Builds per-channel CLIP normalization lookup tables for 8-bit RGB bytes.
fn clip_luts() -> [[f32; 256]; 3] {
    let mut luts = [[0.0f32; 256]; 3];
    for c in 0..3 {
        for (u, cell) in luts[c].iter_mut().enumerate() {
            *cell = (u as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }
    luts
}

/// Precomputes Pixtral 2D RoPE frequencies: `freqs_h = freqs[::2]`, `freqs_w = freqs[1::2]`.
fn rope_freqs() -> ([f64; ROPE_QUARTER], [f64; ROPE_QUARTER]) {
    let mut fh = [0.0f64; ROPE_QUARTER];
    let mut fw = [0.0f64; ROPE_QUARTER];
    for j in 0..ROPE_QUARTER {
        let kh = (4 * j) as f64 / HEAD_DIM as f64;
        let kw = (4 * j + 2) as f64 / HEAD_DIM as f64;
        fh[j] = 1.0 / ROPE_THETA.powf(kh);
        fw[j] = 1.0 / ROPE_THETA.powf(kw);
    }
    (fh, fw)
}

/// Fills merge-block-ordered patches starting at merged index `m0`.
fn patchify_merged_range(
    rgb: &[u8],
    out: &mut [f32],
    luts: &[[f32; 256]; 3],
    mw: usize,
    m0: usize,
) {
    let img_w = mw * FACTOR;
    let frame = PATCH * PATCH;
    let block_floats = MERGE_AREA * PATCH_DIM;
    for (dm, block) in out.chunks_exact_mut(block_floats).enumerate() {
        let m = m0 + dm;
        let (bh, bw) = (m / mw, m % mw);
        for dr in 0..MERGE {
            for dc in 0..MERGE {
                let sub = dr * MERGE + dc;
                let dst = &mut block[sub * PATCH_DIM..(sub + 1) * PATCH_DIM];
                let (y0, x0) = ((bh * MERGE + dr) * PATCH, (bw * MERGE + dc) * PATCH);
                for py in 0..PATCH {
                    let row = &rgb[((y0 + py) * img_w + x0) * 3..][..PATCH * 3];
                    let base = py * PATCH;
                    for (px, ch) in row.as_chunks::<3>().0.iter().enumerate() {
                        let o = base + px;
                        dst[o] = luts[0][ch[0] as usize];
                        dst[frame + o] = luts[1][ch[1] as usize];
                        dst[2 * frame + o] = luts[2][ch[2] as usize];
                    }
                }
            }
        }
    }
}

/// Packs prepared images into `[patches, rope_cos, rope_sin, bounds]` tensors.
fn pack_batch(images: &[Prepared]) -> Vec<Tensor> {
    let luts = clip_luts();
    let freqs = rope_freqs();
    let total_m: usize = images.iter().map(|im| im.mh * im.mw).sum();
    let total_p = total_m * MERGE_AREA;
    let mut patches = vec![0.0f32; total_p * PATCH_DIM];
    let mut rope_cos = Vec::with_capacity(total_p * ROPE_HALF);
    let mut rope_sin = Vec::with_capacity(total_p * ROPE_HALF);
    let mut bounds = Vec::with_capacity(total_p * 2);

    let block_floats = MERGE_AREA * PATCH_DIM;
    let mut merged_cursor = 0usize;
    for im in images {
        let blocks = im.mh * im.mw;
        let dst =
            &mut patches[merged_cursor * block_floats..(merged_cursor + blocks) * block_floats];
        parallel_tiles(dst, block_floats, 16, 64, |m0, slice| {
            patchify_merged_range(&im.rgb, slice, &luts, im.mw, m0);
        });
        let span = [
            (merged_cursor * MERGE_AREA) as u32,
            ((merged_cursor + blocks) * MERGE_AREA) as u32,
        ];
        push_image_meta(im, &freqs, span, &mut rope_cos, &mut rope_sin, &mut bounds);
        merged_cursor += blocks;
    }

    let shape = |last| vec![total_m, MERGE_AREA, last];
    vec![
        Tensor::f32(shape(PATCH_DIM), patches),
        Tensor::f32(shape(ROPE_HALF), rope_cos),
        Tensor::f32(shape(ROPE_HALF), rope_sin),
        Tensor::u32(shape(2), bounds),
    ]
}

fn push_image_meta(
    im: &Prepared,
    freqs: &([f64; ROPE_HALF / 2], [f64; ROPE_HALF / 2]),
    span: [u32; 2],
    rope_cos: &mut Vec<f32>,
    rope_sin: &mut Vec<f32>,
    bounds: &mut Vec<u32>,
) {
    let (fh, fw) = freqs;
    for bh in 0..im.mh {
        for bw in 0..im.mw {
            for dr in 0..MERGE {
                for dc in 0..MERGE {
                    let pr = (bh * MERGE + dr) as f64;
                    let pc = (bw * MERGE + dc) as f64;
                    for &f in fh {
                        let (s, c) = (pr * f).sin_cos();
                        rope_cos.push(c as f32);
                        rope_sin.push(s as f32);
                    }
                    for &f in fw {
                        let (s, c) = (pc * f).sin_cos();
                        rope_cos.push(c as f32);
                        rope_sin.push(s as f32);
                    }
                    bounds.extend_from_slice(&span);
                }
            }
        }
    }
}

fn append_embeds(
    chunk: &[Prepared],
    floats: &[f32],
    hidden: usize,
    img_break: &[f32],
    img_end: &[f32],
    all_embeds: &mut Vec<f32>,
    raw_spans: &mut Vec<RawSpan>,
) {
    let mut off = 0usize;
    for im in chunk {
        let start_tok = (all_embeds.len() / hidden.max(1)) as u32;
        let row_floats = im.mw * hidden;
        let img_floats = &floats[off..off + im.mh * row_floats];
        for (r, row) in img_floats.chunks_exact(row_floats).enumerate() {
            all_embeds.extend_from_slice(row);
            let sep = if r + 1 < im.mh { img_break } else { img_end };
            all_embeds.extend_from_slice(sep);
        }
        off += im.mh * row_floats;
        raw_spans.push((
            num_image_tokens(im.mh, im.mw) as u32,
            start_tok,
            im.mh as u32,
            im.mw as u32,
            (im.mw + 1) as u32,
        ));
    }
}

fn encode_chunks(
    tower: &dyn Tower,
    prepped: &[Prepared],
    max_merged: usize,
    delims: [&[f32]; 2],
) -> Encoded {
    let mut out = Vec::new();
    let mut spans = Vec::with_capacity(prepped.len());
    let mut hidden = 0usize;
    let mut tail = prepped;
    while !tail.is_empty() {
        let mut take = 0usize;
        let mut merged = 0usize;
        for im in tail {
            let m = im.mh * im.mw;
            if take > 0 && merged + m > max_merged {
                break;
            }
            merged += m;
            take += 1;
        }
        let (batch, rest) = tail.split_at(take);
        let owned = batch.to_vec();
        let floats = tower.run(Box::new(move || pack_batch(&owned)))?;
        let width = floats.len() / merged.max(1);
        if hidden == 0 {
            if delims[0].len() != width || delims[1].len() != width {
                return Err(format!(
                    "mistral5 delimiter lengths ({}, {}) mismatch hidden {width}",
                    delims[0].len(),
                    delims[1].len()
                )
                .into());
            }
            hidden = width;
        }
        append_embeds(
            batch, &floats, hidden, delims[0], delims[1], &mut out, &mut spans,
        );
        tail = rest;
    }
    Ok((out, hidden, spans))
}

/// The Mistral 5 Pixtral vision codec.
struct Mistral5;

impl VisionCodec for Mistral5 {
    fn kind(&self) -> &'static str {
        "mistral5"
    }

    fn model_name(&self) -> &'static str {
        "mistral5"
    }

    fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        Some(("[IMG]", "[IMG]"))
    }

    fn prepend_visual(&self) -> bool {
        false
    }

    fn encode(&self, tower: &dyn Tower, raw_images: &[Vec<u8>], room: Room) -> Encoded {
        let params = tower.params();
        let img_break = params
            .newline
            .as_deref()
            .ok_or("missing mistral5 image_break embedding")?;
        let img_end = params
            .pos_embed
            .as_deref()
            .ok_or("missing mistral5 image_end embedding")?;
        let max_side = params
            .max_hw
            .map_or(DEFAULT_MAX_IMAGE_SIZE, |[h, w]| h.max(w));
        let max_merged = if params.max_merged == 0 {
            DEFAULT_MAX_MERGED
        } else {
            params.max_merged
        };
        let prepped = room.prepare(raw_images, |bytes| {
            let im = decode_rgb_white(bytes)?;
            let p = prepare_rgb(&im.pixels, im.width, im.height, max_side, max_merged)?;
            let tokens = num_image_tokens(p.mh, p.mw);
            Ok((p, tokens))
        })?;
        encode_chunks(tower, &prepped, max_merged, [img_break, img_end])
    }
}

tessera_codec::codec!("mistral5" => Mistral5);
