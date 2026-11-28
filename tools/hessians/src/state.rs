//! Resume state, BF16 hidden-state I/O, and background writer.

use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use tessera_graph::Bf16;

/// The inputs a run's files depend on, checked on `--resume`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stamp {
    pub weights_id: String,
    pub hessian_id: String,
    /// SHA-256 of the tokens file.
    pub tokens: String,
    pub rows: usize,
    pub seq_len: usize,
    pub heldout: usize,
    pub batch: usize,
}

/// Progress file (`calib-state.json`) for `--resume`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CalibState {
    pub done: Vec<usize>,
    pub stamp: Stamp,
}

impl CalibState {
    /// Loads earlier progress for `stamp`, refusing to mix two runs.
    pub fn load(path: &Path, resume: bool, stamp: Stamp) -> Result<Self, String> {
        let fresh = Self {
            done: Vec::new(),
            stamp,
        };
        if !path.exists() {
            return Ok(fresh);
        }
        let fail = |e: String| format!("{}: {e}", path.display());
        let text = fs::read_to_string(path).map_err(|e| fail(e.to_string()))?;
        let prev: Self = serde_json::from_str(&text).map_err(|e| fail(e.to_string()))?;
        if prev.done.is_empty() {
            return Ok(fresh);
        }
        if !resume {
            return Err(fail(
                "has finished layers: pass --resume or remove it".into(),
            ));
        }
        if prev.stamp != fresh.stamp {
            let (was, now) = (prev.stamp, fresh.stamp);
            return Err(fail(format!("run differs: {was:?} against {now:?}")));
        }
        Ok(prev)
    }

    /// Atomically persists `calib-state.json`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&tmp, text).map_err(|e| e.to_string())?;
        fs::rename(&tmp, path).map_err(|e| e.to_string())
    }
}

/// Encodes `vals` as little-endian BF16 bytes into `dst`.
pub(crate) fn write_bf16_bytes(vals: &[f32], dst: &mut [u8]) {
    assert_eq!(dst.len(), vals.len() * 2);
    let (v_chunks, v_tail) = vals.as_chunks::<8>();
    let (d_chunks, d_tail) = dst.as_chunks_mut::<16>();
    for (src, out) in v_chunks.iter().zip(d_chunks) {
        if src.iter().any(|v| v.is_nan()) {
            for (i, &v) in src.iter().enumerate() {
                let [lo, hi] = Bf16::from(v).0.to_le_bytes();
                out[2 * i] = lo;
                out[2 * i + 1] = hi;
            }
            continue;
        }
        for (i, &v) in src.iter().enumerate() {
            let b = v.to_bits();
            let h = (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16;
            let [lo, hi] = h.to_le_bytes();
            out[2 * i] = lo;
            out[2 * i + 1] = hi;
        }
    }
    for (&v, out) in v_tail.iter().zip(d_tail.as_chunks_mut::<2>().0) {
        *out = Bf16::from(v).0.to_le_bytes();
    }
}

/// Decodes little-endian BF16 `raw` bytes into `f32`.
fn decode_bf16_bytes(raw: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0f32; raw.len() / 2];
    let (r_chunks, r_tail) = raw.as_chunks::<16>();
    let (o_chunks, o_tail) = out.as_chunks_mut::<8>();
    for (src, dst) in r_chunks.iter().zip(o_chunks) {
        let pairs = src.as_chunks::<2>().0;
        if pairs
            .iter()
            .any(|&c| (u16::from_le_bytes(c) & 0x7fff) > 0x7f80)
        {
            for (d, &c) in dst.iter_mut().zip(pairs) {
                *d = f32::from(Bf16(u16::from_le_bytes(c)));
            }
            continue;
        }
        for (d, &c) in dst.iter_mut().zip(pairs) {
            *d = f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16);
        }
    }
    for (d, &c) in o_tail.iter_mut().zip(r_tail.as_chunks::<2>().0) {
        *d = f32::from(Bf16(u16::from_le_bytes(c)));
    }
    out
}

/// `vals` rounded to BF16, as little-endian bytes.
pub(crate) fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut raw = vec![0u8; vals.len() * 2];
    write_bf16_bytes(vals, &mut raw);
    raw
}

/// Path of layer `layer`'s BF16 hidden-state binary file.
pub(crate) fn hidden_path(work: &Path, layer: usize) -> PathBuf {
    work.join(format!("h-{layer:03}.bin"))
}

/// Chunked BF16 hidden-state file (`[N, S, H]` packed as `u16`).
pub(crate) struct HiddenFile {
    file: File,
    row_elems: usize,
}

impl HiddenFile {
    /// Creates and sizes a hidden-state file for `rows` sequences.
    pub fn create(path: &Path, rows: usize, seq_len: usize, hidden: usize) -> Result<Self, String> {
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let row_elems = seq_len * hidden;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        file.set_len((rows * row_elems * 2) as u64)
            .map_err(|e| e.to_string())?;
        Ok(Self { file, row_elems })
    }

    /// Opens an existing hidden-state file for reading.
    pub fn open(path: &Path, seq_len: usize, hidden: usize) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            file,
            row_elems: seq_len * hidden,
        })
    }

    /// Reads rows `[start..start+count)` widened from BF16 to `f32`.
    pub fn read_rows(&mut self, start: usize, count: usize) -> Result<Vec<f32>, String> {
        let elems = count * self.row_elems;
        let mut raw = vec![0u8; elems * 2];
        self.file
            .seek(SeekFrom::Start((start * self.row_elems * 2) as u64))
            .map_err(|e| e.to_string())?;
        self.file.read_exact(&mut raw).map_err(|e| e.to_string())?;
        Ok(decode_bf16_bytes(&raw))
    }

    /// Writes already-packed BF16 bytes for `[start..start+count)`.
    pub fn write_raw(&mut self, start: usize, count: usize, raw: &[u8]) -> Result<(), String> {
        assert_eq!(raw.len(), count * self.row_elems * 2);
        self.file
            .seek(SeekFrom::Start((start * self.row_elems * 2) as u64))
            .map_err(|e| e.to_string())?;
        self.file.write_all(raw).map_err(|e| e.to_string())
    }
}

/// Double-buffered background reader overlapping hidden-state disk reads.
pub(crate) struct HiddenReader {
    rx: Receiver<Result<Vec<f32>, String>>,
    handle: Option<JoinHandle<()>>,
}

impl HiddenReader {
    /// Starts prefetching `batches` from `path` with depth-2 buffering.
    pub fn spawn(
        path: PathBuf,
        seq_len: usize,
        hidden: usize,
        batches: Vec<(usize, usize)>,
    ) -> Self {
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<f32>, String>>(2);
        let handle = thread::spawn(move || {
            let mut file = match HiddenFile::open(&path, seq_len, hidden) {
                Ok(f) => f,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            for (s0, s1) in batches {
                let res = file.read_rows(s0, s1 - s0);
                if tx.send(res).is_err() {
                    return;
                }
            }
        });
        Self {
            rx,
            handle: Some(handle),
        }
    }

    pub fn next_batch(&self) -> Result<Vec<f32>, String> {
        self.rx
            .recv()
            .map_err(|_| "prefetch reader exited early".to_string())?
    }

    pub fn finish(mut self) {
        drop(self.rx);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn join_worker<T>(
    tx: &mut Option<SyncSender<T>>,
    handle: &mut Option<JoinHandle<Result<(), String>>>,
    label: &str,
) -> Result<(), String> {
    tx.take();
    if let Some(h) = handle.take() {
        h.join().map_err(|_| format!("{label} panicked"))??;
    }
    Ok(())
}

/// Double-buffered background writer for BF16 hidden-state rows.
pub(crate) struct HiddenWriter {
    tx: Option<SyncSender<(usize, usize, Vec<u8>)>>,
    handle: Option<JoinHandle<Result<(), String>>>,
}

impl HiddenWriter {
    /// Creates `path` and spawns a depth-2 writer thread.
    pub fn spawn(
        path: PathBuf,
        rows: usize,
        seq_len: usize,
        hidden: usize,
    ) -> Result<Self, String> {
        let mut file = HiddenFile::create(&path, rows, seq_len, hidden)?;
        let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<u8>)>(2);
        let handle = thread::spawn(move || {
            for (start, count, raw) in rx {
                file.write_raw(start, count, &raw)?;
            }
            Ok(())
        });
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
        })
    }

    pub fn send_raw(&self, start: usize, count: usize, raw: Vec<u8>) -> Result<(), String> {
        self.tx
            .as_ref()
            .ok_or("hidden writer closed")?
            .send((start, count, raw))
            .map_err(|_| "hidden writer exited".to_string())
    }

    pub fn finish(mut self) -> Result<(), String> {
        join_worker(&mut self.tx, &mut self.handle, "hidden writer")
    }
}

type WriteTask = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// Worker pool overlapping file packing and writes with compute.
pub(crate) struct AsyncWriter {
    tx: Option<SyncSender<WriteTask>>,
    handles: Vec<JoinHandle<Result<(), String>>>,
}

impl AsyncWriter {
    /// Starts two workers behind a queue of `depth` jobs.
    pub fn new(depth: usize) -> Self {
        let (tx, rx) = mpsc::sync_channel::<WriteTask>(depth.max(1));
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let mut handles = Vec::with_capacity(2);
        for _ in 0..2 {
            let rx = std::sync::Arc::clone(&rx);
            handles.push(thread::spawn(move || {
                loop {
                    let job = {
                        let guard = rx.lock().map_err(|_| "writer lock poisoned".to_string())?;
                        guard.recv()
                    };
                    match job {
                        Ok(task) => task()?,
                        Err(_) => return Ok(()),
                    }
                }
            }));
        }
        Self {
            tx: Some(tx),
            handles,
        }
    }

    pub fn submit(
        &self,
        job: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) -> Result<(), String> {
        self.tx
            .as_ref()
            .ok_or("writer closed")?
            .send(Box::new(job))
            .map_err(|_| "writer thread exited".to_string())
    }

    /// Waits for every job and returns the first error.
    pub fn finish(mut self) -> Result<(), String> {
        self.tx.take();
        let mut first_err = None;
        for handle in self.handles.drain(..) {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some("writer thread panicked".into());
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}
