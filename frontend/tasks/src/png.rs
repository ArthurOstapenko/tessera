//! Picture files: fast-deflate PNG, JPEG and WebP.

use crate::Error;
use crate::api::{Image, Refused};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};
use std::borrow::Cow;

/// A file format. JPEG holds its quality, 1 to 100.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Format {
    #[default]
    Png,
    Jpeg(u8),
    /// Lossless: the lossy image-webp encoder can corrupt files.
    Webp,
}

impl Format {
    /// The name OpenAI gives the format.
    pub fn name(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg(_) => "jpeg",
            Format::Webp => "webp",
        }
    }
}

/// The pixels as RGB, or RGBA with translucent pixels.
fn pixels(image: &Image) -> Result<(Cow<'_, [u8]>, bool), Error> {
    let (w, h, rgba) = (image.width, image.height, &image.rgba);
    if w.checked_mul(h).and_then(|p| p.checked_mul(4)) != Some(rgba.len()) {
        let got = rgba.len();
        return Err(format!("a {w}x{h} image needs {w}x{h}x4 RGBA bytes, not {got}").into());
    }
    let pixels = rgba.as_chunks::<4>().0;
    match pixels.iter().all(|px| px[3] == 255) {
        true => {
            let mut rgb = vec![0u8; pixels.len() * 3];
            for (out, px) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
                out.copy_from_slice(&px[..3]);
            }
            Ok((Cow::Owned(rgb), false))
        }
        false => Ok((Cow::Borrowed(rgba), true)),
    }
}

/// Encodes `image` as 8-bit RGB, or RGBA with translucent pixels.
pub fn encode(image: &Image) -> Result<Vec<u8>, Error> {
    encode_tagged(image, &[])
}

/// A PNG of `image`, with iTXt chunks: key, text.
pub fn encode_tagged(image: &Image, texts: &[(&str, &str)]) -> Result<Vec<u8>, Error> {
    let (data, alpha) = pixels(image)?;
    let (w, h) = (u32::try_from(image.width)?, u32::try_from(image.height)?);
    let mut out = Vec::new();
    let mut png = ::png::Encoder::with_info(&mut out, ::png::Info::with_size(w, h))?;
    png.set_color(match alpha {
        true => ::png::ColorType::Rgba,
        false => ::png::ColorType::Rgb,
    });
    png.set_depth(::png::BitDepth::Eight);
    // fdeflate, falling back to stored blocks when that is smaller.
    png.set_compression(::png::Compression::Fast);
    png.set_filter(::png::Filter::Adaptive);
    for (key, text) in texts {
        png.add_itxt_chunk(key.to_string(), text.to_string())?;
    }
    // An empty image fails: PNG cannot hold one.
    let mut writer = png.write_header()?;
    writer.write_image_data(&data)?;
    writer.finish()?;
    Ok(out)
}

/// Encodes `image` as `format`. JPEG refuses translucent pixels.
pub fn encode_as(image: &Image, format: Format) -> Result<Vec<u8>, Error> {
    let quality = match format {
        Format::Png => return encode(image),
        Format::Jpeg(quality) => quality,
        Format::Webp => 0,
    };
    let (data, alpha) = pixels(image)?;
    let (w, h) = (u32::try_from(image.width)?, u32::try_from(image.height)?);
    let color = match alpha {
        true => ExtendedColorType::Rgba8,
        false => ExtendedColorType::Rgb8,
    };
    let mut out = Vec::new();
    match format {
        Format::Jpeg(_) if alpha => {
            let why = "a JPEG cannot hold translucent pixels: ask for png or webp";
            return Err(Refused(why.into(), "output_format").into());
        }
        Format::Jpeg(_) => {
            JpegEncoder::new_with_quality(&mut out, quality).write_image(&data, w, h, color)?
        }
        _ => WebPEncoder::new_lossless(&mut out).write_image(&data, w, h, color)?,
    }
    Ok(out)
}
