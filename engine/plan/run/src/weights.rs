//! Helpers for validating and uploading packed or split weights.

use crate::Error;
use crate::run::Run;
use std::borrow::Cow;
use tessera_lower::form::Load;
use tessera_lower::{Loaded, Share, Slot};

/// Whether `bytes` match `slot`'s form and packed shape.
pub(crate) fn fits_slot(form: &dyn Load, slot: Slot, bytes: &[u8]) -> bool {
    let (axes, dims) = slot.axes();
    form.fits_shape(&axes[..dims], bytes)
}

/// Whether `bytes` match the whole unsliced weight for `slot`.
pub(crate) fn fits_whole(form: &dyn Load, slot: Slot, share: Share, bytes: &[u8]) -> bool {
    share
        .whole_axes(slot)
        .is_some_and(|(axes, dims)| form.fits_shape(&axes[..dims], bytes))
}

/// Uploads whole bytes into staged alternate-plan slots for `weight`.
pub(crate) fn load_extra_packed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
) -> Result<(), Error> {
    let extra: Vec<Loaded> = (r.base().extra_weights.iter())
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    if extra.is_empty() {
        return Ok(());
    }
    if extra.iter().any(|l| l.part.is_some()) {
        let what = |why: &'static str| Error::WeightParts {
            weight,
            form: form.name(),
            why,
        };
        let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
        for l in extra {
            let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
            let into = l.slot.form;
            let data = &split[at];
            if into.bytes(l.slot.len) != data.len() {
                let form = into.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.held_mut().upload_held(weight, l.part, l.bytes(), data)?;
        }
        return Ok(());
    }
    for l in extra {
        let slot = l.slot;
        let same = slot.form.name() == form.name();
        if !same && !slot.form.packs() {
            let (form, into) = (form.name(), slot.form.name());
            return Err(Error::WeightInto { weight, form, into });
        }
        if same {
            if !fits_slot(form, slot, bytes) || bytes.len() > l.bytes() {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.held_mut().upload_held(weight, None, l.bytes(), bytes)?;
            continue;
        }
        let floats = form.unpack_all(bytes);
        if floats.len() != slot.len {
            let form = form.name();
            return Err(Error::WeightSize { weight, form });
        }
        let (axes, dims) = slot.axes();
        let packed = slot.form.pack_shape(&axes[..dims], &floats);
        if packed.len() > l.bytes() {
            let form = slot.form.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.held_mut().upload_held(weight, None, l.bytes(), &packed)?;
    }
    Ok(())
}

/// A file stored whole, split into its parts' slots.
pub(crate) fn parts<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
    loaded: &[Loaded],
) -> Result<(), Error> {
    let what = |why: &'static str| Error::WeightParts {
        weight,
        form: form.name(),
        why,
    };
    let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
    for l in loaded {
        let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
        let into = l.slot.form;
        let data = match l.share {
            Some(share) => Cow::Owned(
                share
                    .slice(into, &split[at], l.slot.len)
                    .ok_or_else(|| what("an uneven cut"))?,
            ),
            None => Cow::Borrowed(&*split[at]),
        };
        if !fits_slot(into, l.slot, &data) {
            let form = into.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.held_mut().upload(l.slot, &data)?;
    }
    Ok(())
}
