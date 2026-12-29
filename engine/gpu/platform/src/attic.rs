//! Where display-carveout memory can be borrowed.

use std::path::PathBuf;

/// Key source for a display-carveout lender.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtticKey {
    /// Key read from a file.
    File(PathBuf),
    /// Fixed key sent on the wire.
    Inline(String),
}

/// One display-carveout lender endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtticLender {
    pub socket: PathBuf,
    pub key: AtticKey,
}

/// Display-carveout lender settings, tried in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attic {
    pub lenders: Vec<AtticLender>,
}

impl Attic {
    pub const DEFAULT_SOCKET: &str = "/run/spark-attic/attic.sock";
    pub const DEFAULT_KEY_FILE: &str = "/etc/spark-attic/key";
    pub const DISPRAM_SOCKET: &str = "/run/dispram/dispram.sock";
    pub const DISPRAM_KEY: &str = "kindlingai_1";
    pub const KINDLING_MOUNT: &str = "/run/sparkos/host";

    /// Single `spark-attic` endpoint.
    pub fn spark_attic(socket: PathBuf, key_file: PathBuf) -> Self {
        Self {
            lenders: vec![AtticLender {
                socket,
                key: AtticKey::File(key_file),
            }],
        }
    }

    /// Single `dispramd` endpoint.
    pub fn dispram(socket: PathBuf) -> Self {
        Self {
            lenders: vec![AtticLender {
                socket,
                key: AtticKey::Inline(Self::DISPRAM_KEY.to_string()),
            }],
        }
    }

    /// Appends fallback lenders from `next`.
    pub fn then(mut self, mut next: Self) -> Self {
        self.lenders.append(&mut next.lenders);
        self
    }
}

impl Default for Attic {
    fn default() -> Self {
        Self {
            lenders: vec![
                AtticLender {
                    socket: PathBuf::from(Self::DEFAULT_SOCKET),
                    key: AtticKey::File(PathBuf::from(Self::DEFAULT_KEY_FILE)),
                },
                AtticLender {
                    socket: PathBuf::from(Self::DISPRAM_SOCKET),
                    key: AtticKey::Inline(Self::DISPRAM_KEY.to_string()),
                },
            ],
        }
    }
}
