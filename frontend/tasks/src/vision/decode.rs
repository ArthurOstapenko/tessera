//! Image headers and pixel decoding within explicit memory limits.

use crate::Error;
use crate::vision::RgbImage;
use image::{DynamicImage, ImageReader, Limits};
use std::io::Cursor;

/// Pixels Pillow opens before its `DecompressionBombError`.
const MAX_DECODE_PIXELS: usize = 2 * ((1 << 30) / 4 / 3);
/// Bytes per pixel of the widest layout decoded, 16-bit RGBA.
const WIDEST_PIXEL_BYTES: u64 = 8;
/// Bytes decoders may hold past the pixels: `png`'s chunk default.
const CHUNK_BYTES: u64 = 64 << 20;

/// Limits to decode `size`, or else to read the header.
fn limits(size: Option<(usize, usize)>) -> Limits {
    let mut limits = Limits::default();
    limits.max_alloc = Some(CHUNK_BYTES);
    if let Some((w, h)) = size {
        limits.max_image_width = Some(w as u32);
        limits.max_image_height = Some(h as u32);
        limits.max_alloc = Some((w * h) as u64 * WIDEST_PIXEL_BYTES + CHUNK_BYTES);
    }
    limits
}

/// A reader of `bytes` under `limits`.
fn reader(bytes: &[u8], limits: Limits) -> Result<ImageReader<Cursor<&[u8]>>, Error> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("failed to read image: {e}"))?;
    reader.limits(limits);
    Ok(reader)
}

/// Width and height from the image header, without decoding pixels.
pub(crate) fn image_size(bytes: &[u8]) -> Result<(usize, usize), Error> {
    let read = reader(bytes, limits(None))?.into_dimensions();
    let (w, h) = read.map_err(|e| format!("failed to read image: {e}"))?;
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 {
        return Err("image has zero dimension".into());
    }
    if w.saturating_mul(h) > MAX_DECODE_PIXELS {
        return Err(format!("image is {w}x{h}, above {MAX_DECODE_PIXELS} pixels").into());
    }
    Ok((w, h))
}

/// Decodes an image no larger than its header and [`MAX_DECODE_PIXELS`].
pub fn load_image(bytes: &[u8]) -> Result<DynamicImage, Error> {
    let size = image_size(bytes)?;
    let img = reader(bytes, limits(Some(size)))?.decode();
    Ok(img.map_err(|e| format!("failed to decode image: {e}"))?)
}

/// Decodes PNG, JPEG, WebP, or GIF bytes into packed RGB.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, Error> {
    let img = load_image(bytes)?.into_rgb8();
    let (width, height) = (img.width() as usize, img.height() as usize);
    Ok(RgbImage {
        width,
        height,
        pixels: img.into_raw(),
    })
}
