//! Transports for rank tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use tessera_engine_comm::{Error as CommError, Transport};

/// Rank 0 of one rank per packet. Peers send `packets`.
pub struct Scripted {
    pub packets: Vec<Vec<u8>>,
}

impl Scripted {
    /// `ranks` ranks whose peers send nothing.
    pub fn quiet(ranks: usize) -> Self {
        let packets = vec![Vec::new(); ranks];
        Self { packets }
    }
}

impl Transport for Scripted {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        self.packets.len() as u32
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let mut out = self.packets.clone();
        out[0] = part.to_vec();
        Ok(out)
    }
}

/// One end of a two-rank link in one process.
pub struct Pair {
    rank: u32,
    send: Sender<Vec<u8>>,
    recv: Receiver<Vec<u8>>,
    calls: Arc<AtomicUsize>,
}

impl Transport for Pair {
    fn rank(&self) -> u32 {
        self.rank
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let err = || CommError::Link("closed".into());
        self.send.send(part.to_vec()).map_err(|_| err())?;
        let peer = self.recv.recv().map_err(|_| err())?;
        let (a, b) = (part.to_vec(), peer);
        Ok(if self.rank == 0 {
            vec![a, b]
        } else {
            vec![b, a]
        })
    }
}

/// Both ends of a link and their exchange count.
pub fn pair() -> (Pair, Pair, Arc<AtomicUsize>) {
    let ((send0, recv1), (send1, recv0)) = (channel(), channel());
    let calls = Arc::new(AtomicUsize::new(0));
    let end = |rank, send, recv| Pair {
        rank,
        send,
        recv,
        calls: calls.clone(),
    };
    (end(0, send0, recv0), end(1, send1, recv1), calls)
}
