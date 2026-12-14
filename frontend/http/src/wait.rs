//! Socket reads within pause and rate limits.

use crate::{Fail, Limits};
use std::io::{self, ErrorKind, Read};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Reads stop on a `gap` pause, or past earned time.
pub(crate) struct Wait {
    start: Instant,
    gap: Duration,
    /// Earned time: `grace`, plus 1 s per `rate` bytes read.
    grace: Duration,
    rate: f64,
    got: usize,
}

impl Wait {
    /// A head: done by `end`, at any rate.
    pub(crate) fn until(end: Instant) -> Self {
        let start = Instant::now();
        Wait {
            start,
            gap: Duration::MAX,
            grace: end.saturating_duration_since(start),
            rate: f64::INFINITY,
            got: 0,
        }
    }

    /// A body, timed by `limits`.
    pub(crate) fn body(limits: &Limits) -> Self {
        Wait {
            start: Instant::now(),
            gap: limits.body_timeout,
            grace: limits.body_grace,
            rate: limits.body_rate as f64,
            got: 0,
        }
    }

    /// Reads within the time left. `Ok(0)`: the peer closed.
    fn read(&mut self, stream: &mut TcpStream, dst: &mut [u8]) -> io::Result<usize> {
        // Rate 0, or past the `Duration` range: no limit.
        let earned = Duration::try_from_secs_f64(self.got as f64 / self.rate);
        let allowed = self.grace.saturating_add(earned.unwrap_or(Duration::MAX));
        let left = allowed.saturating_sub(self.start.elapsed());
        if left.is_zero() {
            return Err(ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(left.min(self.gap)))?;
        let n = stream.read(dst)?;
        self.got += n;
        Ok(n)
    }
}

/// Reads `dst` completely from `stream` within `wait`.
pub(crate) fn read_into(
    stream: &mut TcpStream,
    mut dst: &mut [u8],
    wait: &mut Wait,
) -> Result<(), Fail> {
    while !dst.is_empty() {
        let n = wait.read(stream, dst)?;
        if n == 0 {
            return Err(Fail::Gone);
        }
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Reads within `wait`. `Ok(0)`: the peer closed.
pub(crate) fn fill(
    stream: &mut TcpStream,
    buffer: &mut Vec<u8>,
    wait: &mut Wait,
) -> io::Result<usize> {
    let mut chunk = [0u8; 8192];
    let n = wait.read(stream, &mut chunk)?;
    buffer.extend_from_slice(&chunk[..n]);
    Ok(n)
}

/// Reads and drops `left` bytes, until EOF or `wait` ends.
pub(crate) fn discard(stream: &mut TcpStream, left: usize, wait: &mut Wait) {
    let mut sink = Vec::new();
    while wait.got < left && fill(stream, &mut sink, wait).is_ok_and(|n| n > 0) {
        sink.clear();
    }
}
