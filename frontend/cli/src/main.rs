//! The `tesserax` binary. The code is in `tessera-command`.

fn main() -> std::process::ExitCode {
    // SAFETY: called on the main thread before spawning workers.
    unsafe { tessera_command::configure_heap() };
    tessera_command::main()
}
