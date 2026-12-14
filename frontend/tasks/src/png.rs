//! PNG files with fast deflate: about 90 ms at 4096².

use crate::Error;
use crate::api::Image;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};

/// Encodes `image` as 8-bit RGB, or RGBA with translucent pixels.
pub fn encode(image: &Image) -> Result<Vec<u8>, Error> {
    let (w, h, rgba) = (image.width, image.height, &image.rgba);
    if w.checked_mul(h).and_then(|p| p.checked_mul(4)) != Some(rgba.len()) {
        let got = rgba.len();
        return Err(format!("a {w}x{h} image needs {w}x{h}x4 RGBA bytes, not {got}").into());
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
    // An empty image fails: PNG cannot hold one.
    fast.write_image(data, u32::try_from(w)?, u32::try_from(h)?, color)?;
    Ok(out)
}
