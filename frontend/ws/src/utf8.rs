//! Fail-fast streaming UTF-8 validator for RFC 6455 text frames.

#[derive(Clone, Copy, Default, Debug)]
enum Utf8State {
    #[default]
    Accept,
    Reject,
    Incomplete(u8, u8, u32),
}

/// Validates UTF-8 incrementally across fragmented WebSocket frames.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Utf8Validator {
    state: Utf8State,
}

impl Utf8Validator {
    pub(crate) fn new() -> Self {
        Self {
            state: Utf8State::Accept,
        }
    }

    /// Validates `chunk`, rejecting incomplete trailing sequences when `final_chunk`.
    pub(crate) fn accept(&mut self, final_chunk: bool, chunk: &[u8]) -> Result<(), ()> {
        for &byte in chunk {
            self.state = step(self.state, byte);
            if matches!(self.state, Utf8State::Reject) {
                return Err(());
            }
        }
        if final_chunk && matches!(self.state, Utf8State::Incomplete(..)) {
            return Err(());
        }
        Ok(())
    }
}

fn step(state: Utf8State, byte: u8) -> Utf8State {
    match state {
        Utf8State::Accept => match byte {
            0x00..=0x7F => Utf8State::Accept,
            0xC2..=0xDF => Utf8State::Incomplete(2, 1, u32::from(byte & 0x1F) << 6),
            0xE0..=0xEF => Utf8State::Incomplete(3, 2, u32::from(byte & 0x0F) << 12),
            0xF0..=0xF4 => Utf8State::Incomplete(4, 3, u32::from(byte & 0x07) << 18),
            _ => Utf8State::Reject,
        },
        Utf8State::Incomplete(size, rem, acc) => {
            if !(0x80..=0xBF).contains(&byte) {
                return Utf8State::Reject;
            }
            let cp = acc | (u32::from(byte & 0x3F) << (6 * (rem - 1)));
            if rem == 1 {
                if is_bad_final(size, cp) {
                    Utf8State::Reject
                } else {
                    Utf8State::Accept
                }
            } else if is_bad_prefix(size, rem, cp) {
                Utf8State::Reject
            } else {
                Utf8State::Incomplete(size, rem - 1, cp)
            }
        }
        Utf8State::Reject => Utf8State::Reject,
    }
}

fn is_bad_final(size: u8, cp: u32) -> bool {
    (0xD800..=0xDFFF).contains(&cp)
        || cp > 0x10_FFFF
        || (size == 2 && cp < 0x80)
        || (size == 3 && cp < 0x800)
        || (size == 4 && cp < 0x1_0000)
}

fn is_bad_prefix(size: u8, rem: u8, cp: u32) -> bool {
    let overlong =
        (size == 3 && cp < 0x800) || (size == 4 && !(0x1_0000..=0x10_FFFF).contains(&cp));
    let surrogate = size == 3 && rem == 2 && (0xD800..=0xDFFF).contains(&cp);
    overlong || surrogate
}
