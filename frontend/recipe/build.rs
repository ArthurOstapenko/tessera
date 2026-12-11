//! Watches the built-in recipe directory for additions and removals.

fn main() {
    println!("cargo:rerun-if-changed=../command/recipe");
}
