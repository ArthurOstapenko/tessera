//! Pluggable wire codecs shared across collective transports.

use tessera_mem::DType;

/// Elements per planar INT8 group (32 lanes x 4).
pub(crate) const I8_GROUP: usize = 128;

/// Elements per FP8 E4M3 quantization group.
pub(crate) const FP8_GROUP: usize = 16;

/// Elements per FP4 E2M1 quantization group.
pub(crate) const FP4_GROUP: usize = 16;

/// Wire encoding carried between ranks in a collective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireCodec {
    F32,
    Bf16,
    F16,
    Fp8,
    I8,
    Fp4,
    Rfp4,
    Lm4,
}

impl WireCodec {
    /// All supported wire codecs for tests.
    #[cfg(test)]
    pub const ALL: [Self; 8] = [
        Self::F32,
        Self::Bf16,
        Self::F16,
        Self::Fp8,
        Self::I8,
        Self::Fp4,
        Self::Rfp4,
        Self::Lm4,
    ];

    /// Five codecs compiled into one `P2pCe` instance.
    pub const fn compiled(wire_fp4: u8) -> [Self; 5] {
        let low = match wire_fp4 {
            3 => Self::Lm4,
            2 => Self::Rfp4,
            1 => Self::Fp4,
            _ => Self::Fp8,
        };
        [Self::F32, Self::Bf16, Self::F16, low, Self::I8]
    }

    /// Maps `wire` to a codec, honoring FP4 and INT8 modes.
    pub const fn from_dtype(wire: DType, prefer_i8: bool, wire_fp4: u8) -> Option<Self> {
        match wire {
            DType::F32 => Some(Self::F32),
            DType::Bf16 => Some(Self::Bf16),
            DType::F16 => Some(Self::F16),
            DType::Fp8 => Some(match wire_fp4 {
                3 => Self::Lm4,
                2 => Self::Rfp4,
                1 => Self::Fp4,
                _ if prefer_i8 => Self::I8,
                _ => Self::Fp8,
            }),
            _ => None,
        }
    }

    /// Index of this codec in `[Kernel; 5]`.
    pub const fn slot(self) -> usize {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
            Self::F16 => 2,
            Self::Fp8 | Self::Fp4 | Self::Rfp4 | Self::Lm4 => 3,
            Self::I8 => 4,
        }
    }

    /// Kernel symbol suffix for this codec.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::I8 => "i8",
            Self::Fp4 => "fp4",
            Self::Rfp4 => "rfp4",
            Self::Lm4 => "lm4",
        }
    }

    /// Required element alignment per slice for planar ring encoding.
    pub const fn align(self) -> usize {
        match self {
            Self::F32 | Self::Bf16 | Self::F16 => 4,
            Self::Fp8 => FP8_GROUP,
            Self::I8 => I8_GROUP,
            Self::Fp4 | Self::Rfp4 | Self::Lm4 => FP4_GROUP * 2,
        }
    }

    /// Wire bytes for `elems` elements in planar layout.
    pub const fn ring_bytes(self, elems: usize) -> usize {
        match self {
            Self::F32 => elems * 4,
            Self::Bf16 | Self::F16 => elems * 2,
            Self::Fp8 => elems + ((elems / FP8_GROUP) * 2).next_multiple_of(16),
            Self::I8 => elems + ((elems / I8_GROUP) * 2).next_multiple_of(16),
            Self::Fp4 | Self::Rfp4 | Self::Lm4 => {
                (elems / 2) + ((elems / FP4_GROUP) * 2).next_multiple_of(16)
            }
        }
    }

    /// Maximum aligned elements fitting within `max_bytes` of buffer.
    pub const fn max_ring_elems(self, max_bytes: usize) -> usize {
        let a = self.align();
        let raw = match self {
            Self::F32 => max_bytes / 4,
            Self::Bf16 | Self::F16 => max_bytes / 2,
            Self::Fp8 => (max_bytes / (FP8_GROUP + 2)) * FP8_GROUP,
            Self::I8 => (max_bytes / (I8_GROUP + 2)) * I8_GROUP,
            Self::Fp4 | Self::Rfp4 | Self::Lm4 => (max_bytes / (FP4_GROUP / 2 + 2)) * FP4_GROUP,
        };
        let mut elems = (raw / a) * a;
        while elems > 0 && self.ring_bytes(elems) > max_bytes {
            elems -= a;
        }
        elems
    }
}
