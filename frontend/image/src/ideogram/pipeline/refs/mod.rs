//! Per-model cache of packed image latents.

use super::*;
use std::collections::VecDeque;
use tessera_checkpoint::hessian::sha256_hex;

#[cfg(test)]
mod cache_test;

type Encoded = (Vec<f32>, usize, usize);

#[derive(PartialEq)]
struct ImageKey(usize, usize, String);

#[derive(Default)]
pub(super) struct RefCache {
    entries: VecDeque<(ImageKey, Encoded)>,
    bytes: usize,
}

impl RefCache {
    fn get(&mut self, key: &ImageKey) -> Option<&Encoded> {
        let i = self.entries.iter().position(|(k, _)| k == key)?;
        let hit = self.entries.remove(i)?;
        self.entries.push_back(hit);
        Some(&self.entries.back()?.1)
    }

    fn keep(&mut self, key: ImageKey, encoded: &Encoded, limit: usize) {
        let bytes = size_of_val(encoded.0.as_slice());
        let target = if bytes <= limit { limit - bytes } else { limit };
        while self.bytes > target {
            let (_, old) = self.entries.pop_front().expect("nonempty latent cache");
            self.bytes -= size_of_val(old.0.as_slice());
        }
        let mut copy = Vec::new();
        if bytes <= limit && copy.try_reserve_exact(encoded.0.len()).is_ok() {
            copy.extend_from_slice(&encoded.0);
            self.entries.push_back((key, (copy, encoded.1, encoded.2)));
            self.bytes += bytes;
        }
    }
}

impl Ideogram46 {
    pub(super) fn encode_references(
        &mut self,
        refs: &[Arc<RgbImage>],
    ) -> Result<RefEncoded, Error> {
        let mut all = Vec::new();
        let mut grids = Vec::with_capacity(refs.len());
        let limit = self.opts.ref_cache_bytes;
        for im in refs {
            self.wanted()?;
            let key = (limit > 0).then(|| ImageKey(im.width, im.height, sha256_hex(&[&im.pixels])));
            if let Some(hit) = key.as_ref().and_then(|k| self.encoded_refs.get(k)) {
                all.extend_from_slice(&hit.0);
                grids.push((hit.1, hit.2));
                continue;
            }
            let encoded = self.encode_reference(im)?;
            if let Some(key) = key {
                let room = (self.encoded_refs.bytes as u64 + sizer::host_headroom())
                    .saturating_sub(self.vae_reserve);
                self.encoded_refs
                    .keep(key, &encoded, limit.min(room as usize));
            }
            let (packed, gh, gw) = encoded;
            if all.is_empty() {
                all = packed;
            } else {
                all.extend(packed);
            }
            grids.push((gh, gw));
        }
        if self.offload {
            self.vae.clear_half(Half::Encoder);
        }
        Ok((all, grids))
    }

    fn encode_reference(&mut self, snapped: &RgbImage) -> Result<Encoded, Error> {
        let lat_h = snapped.height / AE_SCALE_FACTOR;
        let lat_w = snapped.width / AE_SCALE_FACTOR;
        let (dir, settings, overrides) = (&self.dir, &self.settings, &self.overrides);
        let shape = &self.opts.shape;
        let open =
            || VaeEncoder::open(dir, [lat_h, lat_w], settings, overrides, shape).map(Vae::Encoder);
        let key = (Half::Encoder, lat_h, lat_w);
        let budget = self.vae_budget();
        let Vae::Encoder(enc) = self.vae.get(key, budget, open)? else {
            return Err("VAE cache holds a decoder under an encoder key".into());
        };
        let encoded = enc.encode(snapped);
        if encoded.is_err() {
            self.vae.remove(key);
        }
        encoded
    }
}
