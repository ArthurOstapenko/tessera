//! Draws and verify redraws from device logits.

use super::Runner;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_gpukit::sample::DeviceSampler;
use tessera_graph::DType;
use tessera_lower::Slot;
use tessera_run::run::Run;
use tessera_run::{Drawn, Error, SampleRow, VerifyRow};

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// The device address of `slot`, if `len` F32 floats fit.
    fn sample_ptr(&self, slot: Slot, len: usize) -> Result<Option<u64>, Error> {
        self.check_ready()?;
        if len > slot.len {
            let short = tessera_gpukit::Error::Gpu("the logits slot is shorter than its rows");
            return Err(short.into());
        }
        let plain = slot.form.dtype() == DType::F32 && !slot.form.narrow();
        if !self.can_sample_rows() || !plain {
            return Ok(None);
        }
        Ok(Some(self.buffer(slot).device_ptr() + slot.at(0) as u64))
    }

    /// One draw per row, or `None` for the host.
    pub(super) fn draw_rows(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Option<Vec<u32>>, Error> {
        let Some(ptr) = self.sample_ptr(slot, rows.len() * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::draw_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
        )?)
    }

    /// Each verify row's redraw, or `None` for the host.
    pub(super) fn verify_draws(
        &mut self,
        slot: Slot,
        vocab: usize,
        rows: &[VerifyRow],
    ) -> Result<Option<Vec<Drawn>>, Error> {
        let end = rows.iter().map(|r| r.row as usize + 1).max().unwrap_or(0);
        let Some(ptr) = self.sample_ptr(slot, end * vocab)? else {
            return Ok(None);
        };
        Ok(DeviceSampler::verify_in(
            &mut self.sampler,
            self.ctx,
            ptr,
            vocab,
            rows,
        )?)
    }
}
