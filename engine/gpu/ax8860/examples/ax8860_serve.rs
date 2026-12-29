//! OpenAI-compatible HTTP server binary for Qwen4-35B on AX8860P.

#[cfg(feature = "ax8860")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    tessera_ax8860::serve::run()
}

#[cfg(not(feature = "ax8860"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("rebuild on Linux with --features ax8860".into())
}
