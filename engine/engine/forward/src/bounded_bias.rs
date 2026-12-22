//! Packed F32 `Role::SlotBias` storage and dirty-epoch upload tracking.

use crate::bounded_compact::BoundedState;
use tessera_lower::Slot;

/// Last uploaded `Role::SlotBias` target and epoch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiasUpload {
    pub plan_id: u64,
    pub held_gen: u64,
    pub slots: Vec<(usize, Slot)>,
    pub epoch: u64,
}

/// Packed native-endian F32 slot bias buffer with per-slot dirty tracking.
pub(crate) struct SlotBiasStore {
    bytes: Vec<u8>,
    stride_elems: usize,
    epoch: u64,
    dirty: Vec<bool>,
    upload: Option<BiasUpload>,
}

impl SlotBiasStore {
    pub(crate) fn new(uses_slot_bias: bool, num_slots: usize, c_max: usize, heads: usize) -> Self {
        let stride_elems = c_max * heads;
        let len_elems = if uses_slot_bias {
            num_slots * stride_elems
        } else {
            0
        };
        if len_elems > 0 {
            Self {
                bytes: vec![0u8; len_elems * 4],
                stride_elems,
                epoch: 1,
                dirty: vec![true; num_slots],
                upload: None,
            }
        } else {
            Self {
                bytes: Vec::new(),
                stride_elems,
                epoch: 0,
                dirty: Vec::new(),
                upload: None,
            }
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    pub(crate) fn len_elems(&self) -> usize {
        self.bytes.len() / 4
    }

    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub(crate) fn stride_bytes(&self) -> usize {
        self.stride_elems * 4
    }

    /// Zeros `slot`'s bias bytes, bumping epoch only if changed.
    pub(crate) fn zero_slot(&mut self, slot: usize) {
        if self.bytes.is_empty() || self.stride_elems == 0 || slot >= self.dirty.len() {
            return;
        }
        let stride = self.stride_bytes();
        let slice = &mut self.bytes[slot * stride..(slot + 1) * stride];
        if slice.iter().any(|&b| b != 0) {
            slice.fill(0);
            self.dirty[slot] = true;
            self.epoch += 1;
        }
    }

    /// Writes `bias` at element `idx`, returning whether bytes changed.
    #[inline]
    pub(crate) fn write_elem(&mut self, idx: usize, bias: f32) -> bool {
        let raw = bias.to_ne_bytes();
        let dst = &mut self.bytes[idx * 4..(idx + 1) * 4];
        if dst != raw {
            dst.copy_from_slice(&raw);
            true
        } else {
            false
        }
    }

    /// Marks `slot` dirty and advances `epoch`.
    #[inline]
    pub(crate) fn mark_dirty(&mut self, slot: usize) {
        self.dirty[slot] = true;
        self.epoch += 1;
    }
}

impl BoundedState {
    /// Whether packed `Role::SlotBias` matches `num_slots`.
    pub fn has_slot_bias(&self, num_slots: usize) -> bool {
        let want = num_slots
            .checked_mul(self.plan.config.c_max())
            .and_then(|n| n.checked_mul(self.plan.total_bias_heads));
        want.is_some_and(|w| w > 0 && self.bias.len_elems() == w)
    }

    /// Total F32 elements in packed `Role::SlotBias`.
    pub fn slot_bias_len(&self) -> usize {
        self.bias.len_elems()
    }

    /// Raw packed native-endian F32 bytes for `Role::SlotBias`.
    pub fn slot_bias_bytes(&self) -> &[u8] {
        self.bias.as_bytes()
    }

    /// Packed byte stride for one sequence slot's biases.
    pub fn slot_bias_stride_bytes(&self) -> usize {
        self.bias.stride_bytes()
    }

    /// Monotonic mutation epoch for `Role::SlotBias`.
    pub fn bias_epoch(&self) -> u64 {
        self.bias.epoch
    }

    /// Per-slot dirty flags since the last completed upload.
    pub fn dirty_bias(&self) -> &[bool] {
        &self.bias.dirty
    }

    /// Clears all per-slot dirty flags after a completed upload.
    pub fn clear_dirty_bias(&mut self) {
        self.bias.dirty.fill(false);
    }

    /// Last verified device upload target and epoch.
    pub fn bias_upload(&self) -> Option<&BiasUpload> {
        self.bias.upload.as_ref()
    }

    /// Records the last verified device upload target and epoch.
    pub fn set_bias_upload(&mut self, upload: Option<BiasUpload>) {
        self.bias.upload = upload;
    }

    /// Invalidates cached device upload state for `Role::SlotBias`.
    pub fn invalidate_bias_upload(&mut self) {
        self.bias.upload = None;
    }
}
