//! Image headers and pixel decoding within explicit memory limits.

use crate::{Error, RgbImage};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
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

/// A decoder of `bytes` under `limits`.
fn decoder(bytes: &[u8], limits: Limits) -> Result<impl ImageDecoder + '_, Error> {
    let decoder = reader(bytes, limits)?.into_decoder();
    Ok(decoder.map_err(|e| format!("failed to read image: {e}"))?)
}

/// Stored width and height, and the EXIF orientation.
fn header(bytes: &[u8]) -> Result<((usize, usize), Orientation), Error> {
    let mut decoder = decoder(bytes, limits(None))?;
    let (w, h) = decoder.dimensions();
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 {
        return Err("image has zero dimension".into());
    }
    if w.saturating_mul(h) > MAX_DECODE_PIXELS {
        return Err(format!("image is {w}x{h}, above {MAX_DECODE_PIXELS} pixels").into());
    }
    let turn = decoder.orientation();
    Ok((
        (w, h),
        turn.map_err(|e| format!("failed to read image: {e}"))?,
    ))
}

/// Upright width and height from the header, without decoding pixels.
pub fn image_size(bytes: &[u8]) -> Result<(usize, usize), Error> {
    let ((w, h), turn) = header(bytes)?;
    let sideways = matches!(
        turn,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    );
    Ok(if sideways { (h, w) } else { (w, h) })
}

/// Whether a JPEG ends: `image` paints a cut scan gray.
pub(crate) fn jpeg_ends(bytes: &[u8]) -> bool {
    let at = |i: usize| bytes.get(i).copied();
    let mut i = 2;
    while let (Some(lead), Some(marker)) = (at(i), at(i + 1)) {
        if lead != 0xFF || marker == 0xFF {
            i += 1;
            continue;
        }
        i += 2;
        match marker {
            0xD9 => return true,
            0x01 | 0xD0..=0xD7 => {}
            _ => {
                let (Some(hi), Some(lo)) = (at(i), at(i + 1)) else {
                    return false;
                };
                i += usize::from(u16::from_be_bytes([hi, lo]));
                // Scan data ends at any marker but stuffing or restarts.
                while marker == 0xDA
                    && i + 1 < bytes.len()
                    && !(bytes[i] == 0xFF && !matches!(bytes[i + 1], 0x00 | 0xD0..=0xD7))
                {
                    i += 1;
                }
            }
        }
    }
    false
}

/// Decodes an image within its header and [`MAX_DECODE_PIXELS`], upright.
pub fn load_image(bytes: &[u8]) -> Result<DynamicImage, Error> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) && !jpeg_ends(bytes) {
        return Err("failed to decode image: the JPEG is truncated".into());
    }
    let (size, turn) = header(bytes)?;
    let failed = |e: image::ImageError| format!("failed to decode image: {e}");
    let mut decoder = decoder(bytes, limits(Some(size)))?;
    // As `ImageReader::decode`: the pixels count against the limits.
    let mut left = limits(Some(size));
    left.reserve(decoder.total_bytes()).map_err(failed)?;
    decoder.set_limits(left).map_err(failed)?;
    let mut img = DynamicImage::from_decoder(decoder).map_err(failed)?;
    img.apply_orientation(turn);
    Ok(img)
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
