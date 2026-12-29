//! Device memory as plan storage.

use std::any::Any;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_mem::{Backing, Buffer};

/// A device buffer behind a plan zone.
pub struct Zoned<D: Device>(pub DeviceBuffer<D>);

fn mem_error(e: tessera_gpukit::Error) -> tessera_mem::Error {
    tessera_mem::Error::Device(e.to_string())
}

impl<D: Device> Backing for Zoned<D> {
    fn bytes(&self) -> usize {
        self.0.size()
    }

    fn mapped(&self) -> Option<&[u8]> {
        self.0.mapped()
    }

    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.0.mapped_mut()
    }

    fn queue_safe(&self) -> bool {
        self.0.queue_safe()
    }

    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), tessera_mem::Error> {
        self.0.upload(at, bytes).map_err(mem_error)
    }

    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), tessera_mem::Error> {
        self.0.download(at, out).map_err(mem_error)
    }

    fn copy_from(
        &mut self,
        dst_at: usize,
        src: &dyn Backing,
        src_at: usize,
        len: usize,
    ) -> Option<Result<(), tessera_mem::Error>> {
        let src = src.as_any().downcast_ref::<Self>()?;
        Some(
            self.0
                .copy_from(dst_at, &src.0, src_at, len)
                .map_err(mem_error),
        )
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The device buffer behind `buf`.
pub fn device_buf<D: Device>(buf: &Buffer) -> &DeviceBuffer<D> {
    let zoned = buf.backing().as_any().downcast_ref::<Zoned<D>>();
    &zoned.expect("this runner allocates device buffers").0
}
