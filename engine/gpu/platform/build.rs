//! Rebuilds the crate when `platforms/` gains or loses a table.

fn main() {
    println!("cargo:rerun-if-changed=platforms");
}
