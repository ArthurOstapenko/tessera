//! Peer memory setup and rank agreement.

use super::fused::Peers;
#[cfg(target_os = "linux")]
use super::shm;
use super::{
    BASE, CommError, Device, DeviceBuffer, Error, Gpu, MAX_RANKS, P2pKnobs, Transport, ack_offset,
    area_bytes, bytes_of, resident_payload, resident_ranges,
};
use tessera_gpukit::device::IpcHandle;

pub(super) fn agree<T>(
    boot: &mut dyn Transport,
    local: Result<T, Error>,
    failure: &str,
) -> Result<T, Error> {
    let verdicts = boot.exchange(&[u8::from(local.is_ok())])?;
    let value = local?;
    if verdicts.len() != boot.ranks() as usize || verdicts.iter().any(|v| v.as_slice() != [1]) {
        return Err(CommError::Fit(failure.into()).into());
    }
    Ok(value)
}

pub(super) enum Area<D: Device> {
    Ipc {
        _peers: Peers<D>,
        buffer: DeviceBuffer<D>,
    },
    #[cfg(target_os = "linux")]
    Shm(shm::ShmArea<D>),
}

impl<D: Device> Area<D> {
    pub(super) fn open(
        ctx: &D,
        boot: &mut dyn Transport,
        resolved: &P2pKnobs,
        table: &mut [u64; MAX_RANKS],
    ) -> Result<Self, Error> {
        let (rank, ranks) = (boot.rank(), boot.ranks());
        let resident = resolved.resident && D::BACKEND == Gpu::Intel;
        let page = ctx.resident_page(area_bytes(ranks));
        let payload = resident_payload(resolved.one_shot_max);
        // Page padding keeps every residency range aligned in bounds.
        let area = DeviceBuffer::alloc(ctx, area_bytes(ranks).next_multiple_of(page))?;
        area.zero()?;
        let ack_stride = if D::BACKEND == Gpu::Intel { 8 } else { 1 };
        let acks = vec![BASE - 1; ranks as usize * ack_stride];
        ctx.upload(
            area.device_ptr() + ack_offset(ranks) as u64,
            bytes_of(&acks),
        )?;
        ctx.finish()?;

        let exported = ctx.ipc_export(area.device_ptr());
        let mine: &[u8] = match &exported {
            Ok(h) => &h.0,
            Err(_) => &[],
        };
        let raw_handles = boot.exchange(mine)?;
        exported?;
        if raw_handles.len() != ranks as usize {
            return Err(Error::Comm(CommError::Fit("handle count mismatch".into())));
        }
        if let Some(p) = raw_handles.iter().position(|raw| raw.len() != 64) {
            return Err(Error::Comm(CommError::Fit(format!("rank {p} handle size"))));
        }
        table[rank as usize] = area.device_ptr();
        let mut peers = Peers {
            ctx: ctx.clone(),
            opened: Vec::with_capacity(ranks as usize - 1),
            resident: Vec::new(),
        };
        let mut open_err: Option<Error> = None;
        let mut residency_err: Option<Error> = None;
        for (p, raw) in raw_handles.iter().enumerate() {
            if p == rank as usize {
                continue;
            }
            let bytes: [u8; 64] = raw.as_slice().try_into().expect("64-byte handle");
            match ctx.ipc_open(IpcHandle(bytes)) {
                Ok(ptr) => {
                    peers.opened.push(ptr);
                    table[p] = ptr;
                    // Best effort: residency must never fail the transport.
                    if resident && residency_err.is_none() {
                        for (off, len) in resident_ranges(ranks, payload, page) {
                            match ctx.make_resident(ptr + off as u64, len) {
                                Ok(()) => peers.resident.push((ptr + off as u64, len)),
                                Err(e) => {
                                    residency_err = Some(Error::Gpu(e));
                                    break;
                                }
                            }
                        }
                    }
                }
                Err(e) => {
                    open_err = Some(e.into());
                    break;
                }
            }
        }
        // Every rank reports open status so auto fallback stays synced.
        let verdicts = boot.exchange(&[u8::from(open_err.is_none())])?;
        if open_err.is_some()
            || verdicts.len() != ranks as usize
            || verdicts.iter().any(|v| v.as_slice() != [1])
        {
            let err =
                open_err.unwrap_or_else(|| CommError::Fit("peer IPC open failed".into()).into());
            #[cfg(target_os = "linux")]
            if D::BACKEND == Gpu::Cuda {
                drop(peers);
                // Close every import before freeing exported memory.
                boot.exchange(&[])?;
                drop(area);
                return shm::register(ctx, boot, table, err).map(Self::Shm);
            }
            return Err(err);
        }
        if let Some(e) = residency_err {
            eprintln!("rank {rank}: peer residency unavailable, first-touch faults stay: {e}");
        }
        Ok(Self::Ipc {
            _peers: peers,
            buffer: area,
        })
    }
}
