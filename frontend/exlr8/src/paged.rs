//! Routed expert codes left in their files.

use crate::experts::{self, Proj, Sizes};
use crate::format::coded;
use crate::overlay::View;
use crate::release::Release;
use std::io;
use std::sync::Arc;
use tessera_checkpoint::{Error, File, Offer};
use tessera_engine::trellis::{self, HEAD};
use tessera_engine::{Filed, Reads};

/// Routed codes in their file, behind a packed header.
struct Codes {
    head: Vec<u8>,
    body: Arc<dyn Filed>,
    /// Bytes for one expert.
    each: usize,
}

impl Codes {
    fn check(&self, body: &[u8]) -> io::Result<()> {
        if body.chunks_exact(self.each).any(|c| c[..16] == [0; 16]) {
            return Err(io::Error::other("zero-filled expert slice"));
        }
        Ok(())
    }
}

impl Filed for Codes {
    fn bytes(&self) -> usize {
        HEAD + self.body.bytes()
    }

    fn read(&self, into: &mut [u8], reads: Reads) -> io::Result<()> {
        let (head, body) = into.split_at_mut(HEAD);
        head.copy_from_slice(&self.head);
        self.body.read(body, reads)?;
        self.check(body)
    }

    /// Reads the header, or whole experts.
    fn read_at(&self, at: usize, into: &mut [u8], reads: Reads) -> io::Result<()> {
        if at == 0 && into.len() == HEAD {
            into.copy_from_slice(&self.head);
            return Ok(());
        }
        self.body.read_at(at - HEAD, into, reads)?;
        self.check(into)
    }
}

fn codes(file: &File, proj: Proj, s: Sizes, k4: u32) -> Option<Arc<dyn Filed>> {
    let name = coded(View::plain(file), &format!("trellis.{}", proj.name()))
        .ok()?
        .0;
    let body = file.filed(&name)?;
    let each = s.hidden * s.ffn * k4 as usize / 32;
    if each < 16 || body.bytes() != each * s.experts {
        return None;
    }
    let head = match proj {
        Proj::Down => trellis::alloc_packed(s.ffn, s.hidden, trellis::INPUT_SIDE, 0),
        _ => trellis::alloc_packed(s.hidden, s.ffn, 1, 0),
    };
    Some(Arc::new(Codes { head, body, each }))
}

impl Release {
    /// Routed codes of `name` in their file, at one width.
    pub(crate) fn expert_file(&self, name: &str) -> Option<Arc<dyn Filed>> {
        if !tessera_frontend_settings::pages_experts() {
            return None;
        }
        let (layer, local) = self.expert(name)?;
        let (shared, proj) = experts::target(local)?;
        let mixed = self.expert_mix(layer, proj).is_some();
        if shared || mixed || crate::pack::is_routed_scale(local) {
            return None;
        }
        let width = self.expert_width(layer, shared, proj);
        self.check_expert(layer, shared, proj, width, None).ok()?;
        let (probe_k, shared_k) = self.probe_widths(layer);
        let missing = || Error::Missing(local.into());
        let sizes = self.with(&experts::index_file(layer), |f| {
            experts::sizes(f, probe_k, shared_k).ok_or_else(missing)
        });
        let sizes = sizes.ok()?;
        let file = experts::codes_file(layer, width);
        self.with(&file, |f| Ok(codes(f, proj, sizes, width)))
            .ok()?
    }
}
