//! Clip requests and results.
use super::{Error, Image};

/// A clip request.
#[derive(Clone)]
pub struct VideoRequest {
    pub prompt: String,
    pub seed: u32,
    /// Seconds to make, else the model's own length.
    pub seconds: Option<f64>,
    /// Width and height of the picture's shape.
    pub aspect: Option<[f64; 2]>,
    /// Denoising steps, else the model's own.
    pub steps: Option<usize>,
}

/// A clip: frames at `fps`, samples at `rate`.
pub struct Video {
    pub frames: Vec<Image>,
    pub fps: u32,
    pub audio: Vec<Vec<f32>>,
    pub rate: u32,
}

/// Prompts to clips with sound. Calls can block.
pub trait GenerateVideo: Send + Sync {
    fn generate(&self, request: &VideoRequest) -> Result<Video, Error>;
}
