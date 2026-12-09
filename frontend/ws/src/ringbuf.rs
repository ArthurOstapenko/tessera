//! Power-of-two ring buffer for WebSocket frame reads.

use std::io::{self, ErrorKind, Read};
use std::ops::Index;

/// Fixed-capacity ring buffer with optional HTTP carryover spill.
pub(crate) struct RingBuf<const SIZE: usize> {
    buf: [u8; SIZE],
    head: usize,
    tail: usize,
    spill: Vec<u8>,
    spill_pos: usize,
}

impl<const SIZE: usize> RingBuf<SIZE> {
    pub(crate) fn new(initial: Vec<u8>) -> Self {
        assert!(SIZE.is_power_of_two());
        let mut rb = Self {
            buf: [0; SIZE],
            head: 0,
            tail: 0,
            spill: Vec::new(),
            spill_pos: 0,
        };
        if initial.len() <= SIZE {
            rb.buf[..initial.len()].copy_from_slice(&initial);
            rb.tail = initial.len();
        } else {
            rb.buf.copy_from_slice(&initial[..SIZE]);
            rb.tail = SIZE;
            rb.spill = initial[SIZE..].to_vec();
        }
        rb
    }

    pub(crate) fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn refill_from_spill(&mut self) -> usize {
        let avail = self.spill.len() - self.spill_pos;
        let space = SIZE - self.len();
        let take = avail.min(space);
        if take == 0 {
            return 0;
        }
        let mask = SIZE - 1;
        let tail = self.tail & mask;
        let first = (SIZE - tail).min(take);
        self.buf[tail..tail + first]
            .copy_from_slice(&self.spill[self.spill_pos..self.spill_pos + first]);
        if take > first {
            let rest = take - first;
            self.buf[..rest]
                .copy_from_slice(&self.spill[self.spill_pos + first..self.spill_pos + take]);
        }
        self.tail = self.tail.wrapping_add(take);
        self.spill_pos += take;
        if self.spill_pos == self.spill.len() {
            self.spill.clear();
            self.spill_pos = 0;
        }
        take
    }

    /// Reads more bytes from carryover spill or `reader`.
    pub(crate) fn fill(&mut self, reader: &mut impl Read) -> io::Result<usize> {
        let moved = self.refill_from_spill();
        if moved > 0 {
            return Ok(moved);
        }
        if self.len() == SIZE {
            return Err(io::Error::other("ring buffer full"));
        }
        let mask = SIZE - 1;
        let head = self.head & mask;
        let tail = self.tail & mask;
        let slice = if tail >= head {
            &mut self.buf[tail..]
        } else {
            &mut self.buf[tail..head]
        };
        loop {
            match reader.read(slice) {
                Ok(n) => {
                    self.tail = self.tail.wrapping_add(n);
                    return Ok(n);
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// Copies up to `dst.len()` buffered bytes into `dst`.
    pub(crate) fn take(&mut self, dst: &mut [u8]) -> usize {
        let n = self.len().min(dst.len());
        if n == 0 {
            return 0;
        }
        let mask = SIZE - 1;
        let head = self.head & mask;
        if head + n <= SIZE {
            dst[..n].copy_from_slice(&self.buf[head..head + n]);
        } else {
            let first = SIZE - head;
            dst[..first].copy_from_slice(&self.buf[head..]);
            dst[first..n].copy_from_slice(&self.buf[..n - first]);
        }
        if self.len() == n {
            self.head = 0;
            self.tail = 0;
        } else {
            self.head = self.head.wrapping_add(n);
        }
        let _ = self.refill_from_spill();
        n
    }
}

impl<const SIZE: usize> Index<usize> for RingBuf<SIZE> {
    type Output = u8;

    fn index(&self, index: usize) -> &Self::Output {
        debug_assert!(index < self.len());
        let slot = (self.head.wrapping_add(index)) & (SIZE - 1);
        &self.buf[slot]
    }
}
