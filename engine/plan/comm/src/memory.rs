//! Ranks in one process over shared buffers, for tests.

use crate::Error;
use crate::link::{Link, Put, Span, fits};
use std::sync::{Arc, Mutex, MutexGuard};

type Regions = Vec<Vec<Mutex<Vec<u8>>>>;

/// Deferred writes that land at a rank, then their tag.
enum Landing {
    Put {
        to: u32,
        into: Span,
        bytes: Vec<u8>,
        flag: Span,
        words: [u64; 2],
        tag: u64,
    },
    Word {
        to: u32,
        at: Span,
        value: u64,
        tag: u64,
    },
}

fn flag_bytes(words: [u64; 2]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&words[0].to_le_bytes());
    out[8..].copy_from_slice(&words[1].to_le_bytes());
    out
}

fn region_lock(all: &Regions, rank: u32, region: usize) -> MutexGuard<'_, Vec<u8>> {
    let lock = all[rank as usize][region].lock();
    lock.unwrap_or_else(|e| e.into_inner())
}

fn land_one(all: &Regions, done: &mut Vec<u64>, landing: Landing) {
    match landing {
        Landing::Put {
            to,
            into,
            bytes,
            flag,
            words,
            tag,
        } => {
            let flag_raw = flag_bytes(words);
            if into.region == flag.region {
                let mut reg = region_lock(all, to, into.region);
                reg[into.at..into.at + bytes.len()].copy_from_slice(&bytes);
                reg[flag.at..flag.at + 16].copy_from_slice(&flag_raw);
            } else {
                region_lock(all, to, into.region)[into.at..into.at + bytes.len()]
                    .copy_from_slice(&bytes);
                region_lock(all, to, flag.region)[flag.at..flag.at + 16].copy_from_slice(&flag_raw);
            }
            done.push(tag);
        }
        Landing::Word { to, at, value, tag } => {
            region_lock(all, to, at.region)[at.at..at.at + 8].copy_from_slice(&value.to_le_bytes());
            done.push(tag);
        }
    }
}

/// One rank's view of buffers every rank shares.
pub struct Memory {
    rank: u32,
    all: Arc<Regions>,
    sizes: Vec<usize>,
    /// Writes land when this rank next polls, not at once.
    deferred: bool,
    queue: Vec<Landing>,
    done: Vec<u64>,
}

impl Memory {
    /// `ranks` links, each rank holding `regions` of these sizes.
    pub fn ranks(ranks: u32, regions: &[usize]) -> Vec<Memory> {
        Self::make(ranks, regions, false)
    }

    /// The same, but puts land when their sender polls.
    pub fn deferred(ranks: u32, regions: &[usize]) -> Vec<Memory> {
        Self::make(ranks, regions, true)
    }

    fn make(ranks: u32, regions: &[usize], deferred: bool) -> Vec<Memory> {
        let rank = |_| regions.iter().map(|&n| Mutex::new(vec![0u8; n])).collect();
        let all = Arc::new((0..ranks).map(rank).collect::<Regions>());
        let link = |rank| Memory {
            rank,
            all: Arc::clone(&all),
            sizes: regions.to_vec(),
            deferred,
            queue: Vec::new(),
            done: Vec::new(),
        };
        (0..ranks).map(link).collect()
    }

    fn region(&self, rank: u32, region: usize) -> MutexGuard<'_, Vec<u8>> {
        region_lock(&self.all, rank, region)
    }

    fn check(&self, rank: u32, at: Span, align: usize) -> Result<(), Error> {
        if rank as usize >= self.all.len() {
            return Err(Error::Fit(format!("no rank {rank}")));
        }
        fits(&self.sizes, at, align)
    }

    /// Copies a non-deferred put directly without intermediate buffers.
    fn put_direct(&mut self, put: Put) {
        let flag = flag_bytes(put.words);
        let src_key = (self.rank, put.from.region);
        let dst_key = (put.to, put.into.region);
        let same_flag = put.flag.region == put.into.region;
        if src_key == dst_key {
            let mut reg = self.region(src_key.0, src_key.1);
            reg.copy_within(put.from.at..put.from.at + put.from.len, put.into.at);
            if same_flag {
                reg[put.flag.at..put.flag.at + 16].copy_from_slice(&flag);
            }
        } else {
            // Lock in canonical (rank, region) order to avoid deadlocks.
            let (src, mut dst) = if src_key < dst_key {
                let s = self.region(src_key.0, src_key.1);
                let d = self.region(dst_key.0, dst_key.1);
                (s, d)
            } else {
                let d = self.region(dst_key.0, dst_key.1);
                let s = self.region(src_key.0, src_key.1);
                (s, d)
            };
            dst[put.into.at..put.into.at + put.into.len]
                .copy_from_slice(&src[put.from.at..put.from.at + put.from.len]);
            if same_flag {
                dst[put.flag.at..put.flag.at + 16].copy_from_slice(&flag);
            }
        }
        if !same_flag {
            self.region(put.to, put.flag.region)[put.flag.at..put.flag.at + 16]
                .copy_from_slice(&flag);
        }
        self.done.push(put.tag);
    }
}

impl Link for Memory {
    fn rank(&self) -> u32 {
        self.rank
    }

    fn ranks(&self) -> u32 {
        self.all.len() as u32
    }

    fn put(&mut self, put: Put) -> Result<(), Error> {
        if put.from.len != put.into.len || put.flag.len != 16 {
            return Err(Error::Fit(format!("{put:?} has spans that differ")));
        }
        self.check(put.to, put.into, 1)?;
        self.check(put.to, put.flag, 8)?;
        if !self.deferred {
            self.check(self.rank, put.from, 1)?;
            self.put_direct(put);
            return Ok(());
        }
        let bytes = self.read(put.from)?;
        self.queue.push(Landing::Put {
            to: put.to,
            into: put.into,
            bytes,
            flag: put.flag,
            words: put.words,
            tag: put.tag,
        });
        Ok(())
    }

    fn word(&mut self, to: u32, at: Span, value: u64, tag: u64) -> Result<(), Error> {
        let at = Span::new(at.region, at.at, 8);
        self.check(to, at, 8)?;
        if !self.deferred {
            self.region(to, at.region)[at.at..at.at + 8].copy_from_slice(&value.to_le_bytes());
            self.done.push(tag);
            return Ok(());
        }
        self.queue.push(Landing::Word { to, at, value, tag });
        Ok(())
    }

    fn poll(&mut self, done: &mut Vec<u64>) -> Result<(), Error> {
        for landing in self.queue.drain(..) {
            land_one(&self.all, &mut self.done, landing);
        }
        done.append(&mut self.done);
        Ok(())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.queue.clear();
        self.done.clear();
        Ok(())
    }

    fn load(&self, at: Span) -> Result<u64, Error> {
        let at = Span::new(at.region, at.at, 8);
        self.check(self.rank, at, 8)?;
        let region = self.region(self.rank, at.region);
        Ok(u64::from_le_bytes(
            region[at.at..at.at + 8].try_into().expect("8 bytes"),
        ))
    }

    fn read(&self, at: Span) -> Result<Vec<u8>, Error> {
        self.check(self.rank, at, 1)?;
        Ok(self.region(self.rank, at.region)[at.at..at.at + at.len].to_vec())
    }

    fn write(&mut self, at: Span, bytes: &[u8]) -> Result<(), Error> {
        let at = Span::new(at.region, at.at, bytes.len());
        self.check(self.rank, at, 1)?;
        self.region(self.rank, at.region)[at.at..at.at + at.len].copy_from_slice(bytes);
        Ok(())
    }
}
