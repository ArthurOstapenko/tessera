//! OpenAI-compatible HTTP server for Qwen4-35B on AX8860P.

#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod chat;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod engine;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod gguf;
#[cfg(all(feature = "ax8860", target_os = "linux"))]
mod http;

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(all(feature = "ax8860", target_os = "linux"))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    http::run()
}

/// Starts the AX8860P HTTP server from CLI arguments.
#[cfg(not(all(feature = "ax8860", target_os = "linux")))]
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}
