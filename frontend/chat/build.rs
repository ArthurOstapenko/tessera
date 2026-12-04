//! Rebuilds the crate when `formats/` gains or loses a format.

fn main() {
    println!("cargo:rerun-if-changed=formats");
}
