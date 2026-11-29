//! One safetensors file: a JSON header, then tensor bytes.

use crate::disk::{Disk, Span};
use crate::offer::{Offer, Slice, Stored};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;
use tessera_engine::{F16, Filed, Reads};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("checkpoint: {0}")]
    Io(#[from] io::Error),
    /// A failed range request.
    #[error("checkpoint over http: {0}")]
    Net(String),
    /// The file breaks the format's rules.
    #[error("checkpoint format: {0}")]
    Format(String),
    #[error("no tensor named {0}")]
    Missing(String),
    /// An element type this reader cannot widen to f32.
    #[error("unsupported element type: {0}")]
    DType(String),
}

fn format(e: impl fmt::Display) -> Error {
    Error::Format(e.to_string())
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    /// Byte range, counted from the end of the header.
    data_offsets: [u64; 2],
}

/// Where the bytes live.
enum Backing {
    Disk(Arc<Disk>),
    /// Read by range requests.
    Web(String),
}

/// The header pad in exlr8 files: one request reads it.
const HEADER_PAD: u64 = 65_536;

pub struct File {
    backing: Backing,
    /// Where tensor bytes start.
    data: u64,
    entries: BTreeMap<String, Entry>,
    /// The header's `__metadata__` strings.
    meta: BTreeMap<String, String>,
}

/// How a safetensors dtype name lies in the file.
fn stored(dtype: &str) -> Stored {
    match dtype {
        "F32" => Stored::F32,
        "BF16" => Stored::BF16,
        "F16" => Stored::F16,
        _ => Stored::Other,
    }
}

/// Minimum element count before parallel widening across threads.
const PARALLEL_ELEMS: usize = 65_536;

/// Widens two-byte little-endian floats to f32 in parallel.
fn widen_halves(bytes: &[u8], convert: impl Fn([u8; 2]) -> f32 + Copy + Send + Sync) -> Vec<f32> {
    let src = bytes.as_chunks::<2>().0;
    let count = src.len();
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(count / PARALLEL_ELEMS);
    if threads <= 1 {
        return src.iter().map(|b| convert(*b)).collect();
    }
    let mut out = vec![0.0f32; count];
    let per = count.div_ceil(threads);
    std::thread::scope(|scope| {
        for (dst, part) in out.chunks_mut(per).zip(src.chunks(per)) {
            scope.spawn(move || {
                for (o, b) in dst.iter_mut().zip(part) {
                    *o = convert(*b);
                }
            });
        }
    });
    out
}

/// Whether a safetensors dtype is a two-byte float.
fn half(dtype: &str) -> bool {
    matches!(dtype, "BF16" | "F16")
}

/// Bytes `start..start + len` of `url`.
fn fetch(url: &str, start: u64, len: u64, exact: bool) -> Result<Vec<u8>, Error> {
    let range = format!("bytes={start}-{}", start + len - 1);
    let net = |e: &dyn fmt::Display| Error::Net(format!("{url}: {e}"));
    let resp = ureq::get(url)
        .set("Range", &range)
        .call()
        .map_err(|e| net(&e))?;
    if resp.status() != 206 {
        return Err(net(&format_args!("status {} for {range}", resp.status())));
    }
    let mut bytes = Vec::with_capacity(len as usize);
    resp.into_reader().take(len).read_to_end(&mut bytes)?;
    if exact && bytes.len() as u64 != len {
        return Err(net(&format_args!("{} of {len} bytes", bytes.len())));
    }
    Ok(bytes)
}

impl File {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let mut file = fs::File::open(path)?;
        let size = file.metadata()?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len)?;
        let len = u64::from_le_bytes(len);
        if len > size.saturating_sub(8) {
            return Err(format(format_args!("a {len}-byte header in {size} bytes")));
        }
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header)?;
        let disk = Disk::new(path, file);
        Self::parse(Backing::Disk(Arc::new(disk)), &header, size)
    }

    /// A file served over http, one tensor per request.
    pub fn remote(url: &str) -> Result<Self, Error> {
        let first = fetch(url, 0, HEADER_PAD, false)?;
        if first.len() < 8 {
            return Err(format(format_args!("a {}-byte remote header", first.len())));
        }
        let len = u64::from_le_bytes(first[..8].try_into().expect("8 bytes"));
        if len + 8 > first.len() as u64 {
            return Err(format(format_args!("a {len}-byte header past the pad")));
        }
        let header = &first[8..8 + len as usize];
        Self::parse(Backing::Web(url.into()), header, u64::MAX)
    }

    fn parse(backing: Backing, header: &[u8], size: u64) -> Result<Self, Error> {
        let len = header.len() as u64;
        let mut all: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(header).map_err(format)?;
        let meta = match all.remove("__metadata__") {
            Some(m) => serde_json::from_value(m).map_err(format)?,
            None => BTreeMap::new(),
        };
        let data = 8 + len;
        let mut entries = BTreeMap::new();
        for (name, value) in all {
            let e: Entry = serde_json::from_value(value).map_err(format)?;
            let [start, end] = e.data_offsets;
            if start > end || end > size - data {
                return Err(format(format_args!("{name} lies outside the file")));
            }
            entries.insert(name, e);
        }
        Ok(Self {
            backing,
            data,
            entries,
            meta,
        })
    }

    /// Bytes `start..end` of the tensor area.
    fn read(&self, start: u64, end: u64) -> Result<Vec<u8>, Error> {
        match &self.backing {
            Backing::Disk(disk) => {
                let mut bytes = vec![0u8; (end - start) as usize];
                disk.read(self.data + start, &mut bytes, Reads::Cached)?;
                Ok(bytes)
            }
            Backing::Web(url) => fetch(url, self.data + start, end - start, true),
        }
    }

    /// A `__metadata__` value.
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.meta.get(key).map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub(crate) fn dtype(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(|e| e.dtype.as_str())
    }

    /// Disk path, file byte offset and byte length of `name`.
    pub(crate) fn location(&self, name: &str) -> Option<(&Path, u64, u64)> {
        let e = self.entries.get(name)?;
        let Backing::Disk(disk) = &self.backing else {
            return None;
        };
        let [start, end] = e.data_offsets;
        Some((disk.path(), self.data + start, end - start))
    }

    /// Whether `name` holds two-byte floats, read as their form.
    pub fn is_half(&self, name: &str) -> bool {
        self.entries.get(name).is_some_and(|e| half(&e.dtype))
    }

    /// An `I64` or `I32` tensor's values, in little-endian order.
    pub fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))?;
        let bytes = self.bytes(name)?;
        match e.dtype.as_str() {
            "I64" => Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect()),
            "I32" => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i64::from(i32::from_le_bytes(*b)))
                .collect()),
            other => Err(Error::DType(format!("{name} is {other}, not I64/I32"))),
        }
    }

    /// A tensor's bytes as stored.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, Error> {
        self.bytes_at(name, 0, None)
    }

    /// Byte length of tensor `name`.
    pub fn byte_len(&self, name: &str) -> Result<u64, Error> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))?;
        Ok(e.data_offsets[1] - e.data_offsets[0])
    }

    /// Reads `dst.len()` bytes of `name` from `from` into `dst`.
    pub fn read_into(&self, name: &str, from: u64, dst: &mut [u8]) -> Result<(), Error> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))?;
        let [start, end] = e.data_offsets;
        let at = start + from;
        let to = at + dst.len() as u64;
        if to > end {
            return Err(format(format_args!("{name}: bytes {from}.. past its end")));
        }
        match &self.backing {
            Backing::Disk(disk) => disk.read(self.data + at, dst, Reads::Cached)?,
            Backing::Web(url) => {
                let bytes = fetch(url, self.data + at, dst.len() as u64, true)?;
                dst.copy_from_slice(&bytes);
            }
        }
        Ok(())
    }

    /// `len` bytes of a tensor from `from`, or the rest.
    pub fn bytes_at(&self, name: &str, from: u64, len: Option<u64>) -> Result<Vec<u8>, Error> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))?;
        let [start, end] = e.data_offsets;
        let at = start + from;
        let to = len.map_or(end, |n| at + n);
        if to > end {
            return Err(format(format_args!("{name}: bytes {from}.. past its end")));
        }
        self.read(at, to)
    }

    /// A tensor's values, widened to f32.
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let missing = || Error::Missing(name.into());
        let e = self.entries.get(name).ok_or_else(missing)?;
        let unknown = || Error::DType(format!("{name} is {}", e.dtype));
        let kind = stored(&e.dtype);
        let width = match kind {
            k if k == Stored::F32 => 4,
            k if k == Stored::BF16 || k == Stored::F16 => 2,
            _ => return Err(unknown()),
        };
        let [start, end] = e.data_offsets;
        let count = e.shape.iter().product::<usize>();
        if end - start != count as u64 * width {
            return Err(format(format_args!("{name} has the wrong byte count")));
        }
        #[cfg(target_endian = "little")]
        if kind == Stored::F32
            && let Backing::Disk(disk) = &self.backing
        {
            let mut out = vec![0.0f32; count];
            // SAFETY: every 4-byte pattern is a valid f32.
            let raw =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 4) };
            disk.read(self.data + start, raw, Reads::Cached)?;
            return Ok(out);
        }
        let bytes = self.read(start, end)?;
        Ok(match kind {
            k if k == Stored::F32 => (bytes.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            k if k == Stored::BF16 => widen_halves(&bytes, |b| {
                f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)
            }),
            _ => widen_halves(&bytes, |b| f32::from(F16(u16::from_le_bytes(b)))),
        })
    }
}

impl Offer for File {
    fn slices(&self) -> Vec<Slice> {
        (self.entries.iter())
            .map(|(name, e)| Slice {
                name: name.clone(),
                shape: e.shape.clone(),
                stored: stored(&e.dtype),
            })
            .collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        File::floats(self, name)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        match self.entries.get(name) {
            Some(e) if half(&e.dtype) => self.bytes(name),
            Some(_) => Err(Error::DType(format!("{name} holds floats, not a form"))),
            None => Err(Error::Missing(name.into())),
        }
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, Error> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::Missing(name.into()))?;
        if !half(&e.dtype) {
            return Err(Error::DType(format!("{name} cannot be read in rows")));
        }
        let rows = *e.shape.first().unwrap_or(&0);
        if rows == 0 {
            return Ok(Vec::new());
        }
        let elems: usize = e.shape.iter().product();
        let stride = (2 * elems / rows) as u64;
        self.bytes_at(name, first as u64 * stride, Some(count as u64 * stride))
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        File::i64s(self, name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        let e = self.entries.get(name)?;
        let Backing::Disk(disk) = &self.backing else {
            return None;
        };
        let [start, end] = e.data_offsets;
        Some(Arc::new(Span {
            disk: disk.clone(),
            at: self.data + start,
            bytes: (end - start) as usize,
        }))
    }

    fn origin(&self) -> Option<String> {
        Some(match &self.backing {
            Backing::Disk(disk) => disk.path().display().to_string(),
            Backing::Web(url) => url.clone(),
        })
    }
}

/// One safetensors file, or a split one's shards.
pub struct Shards(Vec<File>);

impl Shards {
    /// Every `.safetensors` file in `dir`, in name order.
    pub fn open(dir: &Path) -> Result<Self, Error> {
        let mut paths: Vec<_> = (std::fs::read_dir(dir)?.flatten())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Missing(format!("{}/*.safetensors", dir.display())));
        }
        Ok(Self(
            paths
                .iter()
                .map(|p| File::open(p))
                .collect::<Result<_, _>>()?,
        ))
    }

    /// The file holding `name`.
    fn holding(&self, name: &str) -> Result<&File, Error> {
        let found = self.0.iter().find(|f| f.shape(name).is_some());
        found.ok_or_else(|| Error::Missing(name.into()))
    }

    pub(crate) fn from_files(files: Vec<File>) -> Self {
        Self(files)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.holding(name).ok()?.shape(name)
    }

    pub fn dtype(&self, name: &str) -> Option<&str> {
        self.holding(name).ok()?.dtype(name)
    }

    /// Disk path, file byte offset and byte length of `name`.
    pub fn location(&self, name: &str) -> Option<(&Path, u64, u64)> {
        self.holding(name).ok()?.location(name)
    }

    pub(crate) fn bytes_at(
        &self,
        name: &str,
        from: u64,
        len: Option<u64>,
    ) -> Result<Vec<u8>, Error> {
        self.holding(name)?.bytes_at(name, from, len)
    }
}

impl Offer for Shards {
    fn slices(&self) -> Vec<Slice> {
        self.0.iter().flat_map(Offer::slices).collect()
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        self.holding(name)?.floats(name)
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Offer::packed(self.holding(name)?, name)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Result<Vec<u8>, Error> {
        Offer::packed_rows(self.holding(name)?, name, rows)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, Error> {
        self.holding(name)?.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.holding(name).ok()?.filed(name)
    }

    fn origin(&self) -> Option<String> {
        let first = self.0.first()?;
        if self.0.len() == 1 {
            return first.origin();
        }
        match &first.backing {
            Backing::Disk(disk) => {
                let dir = disk.path().parent().unwrap_or(disk.path());
                Some(format!("{} ({} shards)", dir.display(), self.0.len()))
            }
            Backing::Web(url) => Some(url.clone()),
        }
    }
}
