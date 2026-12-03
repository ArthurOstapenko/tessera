//! Operator scripts: call an exported function with data and arrays.

mod wasm;
#[cfg(test)]
mod wasm_test;

pub use wasm::{Guest, Host};

use serde_json::Value;
use std::path::{Path, PathBuf};

/// Why a script failed. The process goes on.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Read(PathBuf, std::io::Error),
    #[error("{0}: {1}")]
    Thrown(String, String),
    #[error("{0}: used all of its {1} fuel")]
    Fuel(String, u64),
    #[error("{0}: used more than {1} bytes")]
    Memory(String, usize),
    #[error("{0}: exports no function `{1}`")]
    Missing(String, String),
    #[error("{0}: `{1}` returned a value that is not JSON")]
    Return(String, String),
}

/// The memory and fuel limits of one call.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Bytes for the whole runtime, copied arrays included.
    pub memory: usize,
    /// Fuel per call.
    pub fuel: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            memory: 256 << 20,
            fuel: 1 << 34,
        }
    }
}

/// One named float array that a call may change.
pub type Array<'a> = (&'a str, &'a mut [f32]);

/// A loaded script. It stays on its loading thread.
pub struct Script {
    wasm: wasm::Wasm,
}

impl Script {
    /// Reads and loads the script at `path`.
    pub fn open(path: &Path, limits: Limits) -> Result<Self, Error> {
        let source = std::fs::read_to_string(path).map_err(|e| Error::Read(path.into(), e))?;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        Self::load(&name, &source, limits)
    }

    /// Loads `source` as an ES module called `name`.
    pub fn load(name: &str, source: &str, limits: Limits) -> Result<Self, Error> {
        Self::in_guest(Guest::shared()?, name, source, limits)
    }

    /// Loads `source` into `guest`.
    pub fn in_guest(
        guest: &Guest,
        name: &str,
        source: &str,
        limits: Limits,
    ) -> Result<Self, Error> {
        Self::with_host(guest, name, source, limits, None)
    }

    /// Loads `source` into `guest`, with `host(name, args)` calling `host`.
    pub fn with_host(
        guest: &Guest,
        name: &str,
        source: &str,
        limits: Limits,
        host: Option<Host>,
    ) -> Result<Self, Error> {
        let wasm = wasm::Wasm::load(guest, name, source, limits, host)?;
        Ok(Self { wasm })
    }

    /// Loads the module into a new runtime.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.wasm.reset()
    }

    /// Whether the script exports `function`.
    pub fn has(&mut self, function: &str) -> bool {
        self.wasm.has(function)
    }

    /// Calls `function`. Edits to the arrays come back.
    pub fn call(
        &mut self,
        function: &str,
        context: &Value,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        self.wasm.call(function, &context.to_string(), arrays)
    }
}
