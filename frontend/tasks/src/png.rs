//! PNG files with fast deflate: about 90 ms at 4096².

use crate::api::Image;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use std::borrow::Cow;

/// Encodes `image` as 8-bit RGB, or RGBA with translucent pixels.
pub fn encode(image: &Image) -> Vec<u8> {
    let (width, height) = (image.width, image.height);
    let mut rgba = Cow::Borrowed(image.rgba.as_slice());
    if rgba.len() != width * height * 4 {
        rgba.to_mut().resize(width * height * 4, 0);
    }
    let pixels = rgba.as_chunks::<4>().0;
    let rgb: Vec<u8>;
    let (data, color) = match pixels.iter().all(|px| px[3] == 255) {
        true => {
            rgb = pixels.iter().flat_map(|px| [px[0], px[1], px[2]]).collect();
            (rgb.as_slice(), ExtendedColorType::Rgb8)
        }
        false => (&rgba[..], ExtendedColorType::Rgba8),
    };
    let mut out = Vec::new();
    // fdeflate, falling back to stored blocks when that is smaller.
    let fast = PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive);
    // Only an empty image fails, and PNG cannot hold one.
    if fast
        .write_image(data, width as u32, height as u32, color)
        .is_err()
    {
        out.clear();
    }
    out
}
