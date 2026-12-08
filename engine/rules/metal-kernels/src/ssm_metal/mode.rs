//! Kernel mode selection for Metal Mamba-2 selective state-space steps.

use tessera_lower::sites;

pub(super) const DEC_MAX_ROWS: usize = 16;
const SSM128_TG_BYTES: usize = 8_352;
const SSM64_TG_BYTES: usize = 4_256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    One128(u8),
    Dec128,
    Scan128,
    Scan64,
}

impl Mode {
    pub(super) fn entry(self) -> &'static str {
        match self {
            Self::One128(1) => "msm_one128_s1",
            Self::One128(2) => "msm_one128_s2",
            Self::One128(_) => "msm_one128_s3",
            Self::Dec128 => "msm_dec128",
            Self::Scan128 => "msm_scan128",
            Self::Scan64 => "msm_scan64",
        }
    }

    pub(super) fn threads(self) -> usize {
        match self {
            Self::One128(_) => 32,
            Self::Dec128 | Self::Scan128 | Self::Scan64 => 128,
        }
    }

    pub(super) fn tile_cols(self) -> usize {
        match self {
            Self::One128(sh) => (32 >> sh) * 4,
            Self::Dec128 => 64,
            Self::Scan128 | Self::Scan64 => 32,
        }
    }

    pub(super) fn tg_bytes(self) -> usize {
        match self {
            Self::One128(_) => 0,
            Self::Dec128 | Self::Scan128 => SSM128_TG_BYTES,
            Self::Scan64 => SSM64_TG_BYTES,
        }
    }

    pub(super) fn tag(self) -> u8 {
        match self {
            Self::One128(sh) => sh,
            Self::Dec128 => 8,
            Self::Scan128 => 9,
            Self::Scan64 => 10,
        }
    }
}

pub(super) fn pick_mode(
    s: &sites::Ssm,
    dec_max: usize,
    one_row: usize,
    one_shift: usize,
) -> Option<Mode> {
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    let one = one_row == 1 && s.rows.most() == 1 && dec_max >= 1;
    match s.state_dim {
        128 if one && s.head_dim.is_multiple_of(16) => Some(Mode::One128(one_shift as u8)),
        128 if s.rows.most() <= dec_max && s.head_dim.is_multiple_of(16) => Some(Mode::Dec128),
        128 => Some(Mode::Scan128),
        64 => Some(Mode::Scan64),
        _ => None,
    }
}
