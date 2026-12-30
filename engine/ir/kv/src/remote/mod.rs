//! Remote KV store client for the `kvman-remote` wire protocol.

pub mod verbs;

use crate::spec::GroupSpec;
use crate::store::{LruClock, PageKey, StoreStats};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tessera_ibv::{self as ibv, SendWr, Sge, Wc};
use verbs::{Cq, Device, Mr, Pd, Qp, QpEnd};

const MAGIC_VER: u32 = 0x5653_3647 ^ 1;
const OP_OK: u32 = 0;
const OP_OPEN: u32 = 1;
const OP_RDMA: u32 = 3;
const OP_READ: u32 = 4;
const OP_WRITE: u32 = 5;
const OP_GATHER: u32 = 6;
const OP_STATS: u32 = 7;
const OP_GOPEN: u32 = 8;
const OP_SEGS: u32 = 12;
const MAX_RANGES: usize = 1 << 16;
const MAX_ERR_MSG: usize = 4096;
const QP_DEPTH: u32 = 256;
const QP_TIMEOUT: u8 = 14;
const SIGNAL_STRIDE: usize = 32;
const MIN_STAGE_BYTES: usize = 4 << 20;

static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Active data-plane transport for a remote lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Tcp,
    Rdma,
}

#[derive(Clone, Copy)]
struct Header {
    op: u32,
    a: u64,
    b: u64,
    c: u64,
}

impl Header {
    fn new(op: u32, a: u64, b: u64, c: u64) -> Self {
        Self { op, a, b, c }
    }

    fn write(self, w: &mut impl Write) -> io::Result<()> {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&MAGIC_VER.to_le_bytes());
        buf[4..8].copy_from_slice(&self.op.to_le_bytes());
        buf[8..16].copy_from_slice(&self.a.to_le_bytes());
        buf[16..24].copy_from_slice(&self.b.to_le_bytes());
        buf[24..32].copy_from_slice(&self.c.to_le_bytes());
        w.write_all(&buf)
    }

    fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut buf = [0u8; 32];
        r.read_exact(&mut buf)?;
        let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
        if magic != MAGIC_VER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad remote KV magic {magic:#x}"),
            ));
        }
        Ok(Self {
            op: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            a: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            b: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            c: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        })
    }
}

fn read_reply(s: &mut TcpStream) -> io::Result<Header> {
    let hdr = Header::read(s)?;
    if hdr.op == OP_OK {
        return Ok(hdr);
    }
    let len = (hdr.c as usize).min(MAX_ERR_MSG);
    let mut msg = vec![0u8; len];
    if len > 0 {
        s.read_exact(&mut msg)?;
    }
    let text = String::from_utf8_lossy(&msg);
    Err(io::Error::other(format!(
        "remote KV error {}: {text}",
        hdr.op
    )))
}

fn connect(address: &str) -> io::Result<TcpStream> {
    if address == "auto" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "remote:auto requires an explicit host:port",
        ));
    }
    let addr = address.to_socket_addrs()?.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("remote KV address {address} did not resolve"),
        )
    })?;
    let stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))?;
    stream.set_nodelay(true)?;
    Ok(stream)
}

/// Queries the JSON `STATS` document from a `kvman-remote` node.
pub fn stats_json(address: &str) -> io::Result<String> {
    let mut s = connect(address)?;
    Header::new(OP_STATS, 0, 0, 0).write(&mut s)?;
    let hdr = read_reply(&mut s)?;
    let mut buf = vec![0u8; hdr.a as usize];
    s.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn lease_name(local: SocketAddr, rank: u32) -> String {
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tag: String = local
        .ip()
        .to_string()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    format!("tessera-{tag}-p{pid}-r{rank}-n{seq}")
}

fn fresh_psn() -> u32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(7, |d| d.subsec_nanos());
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed) as u32;
    (nanos ^ seq.wrapping_mul(2_654_435_761) ^ std::process::id()) & 0x00ff_ffff
}

/// RDMA state in strict reverse-destruction field order.
struct RdmaWire {
    qp: Qp,
    mr: Option<Mr>,
    staging: Vec<u8>,
    pd: Arc<Pd>,
    dev: Arc<Device>,
    span: u64,
    segs: Vec<(u64, u32)>,
}

impl RdmaWire {
    fn setup(
        ctl: &mut TcpStream,
        local: SocketAddr,
        per_seg: u64,
        lease_bytes: u64,
        stage_bytes: usize,
    ) -> io::Result<Self> {
        let IpAddr::V4(ip) = local.ip() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "RDMA requires IPv4",
            ));
        };
        let dev = Device::open(ip)?;
        let pd = Pd::new(&dev)?;
        let cq = Cq::new(&dev, QP_DEPTH + 16)?;
        let qp = Qp::new(&pd, &cq, QP_DEPTH, fresh_psn())?;
        let end = qp.end();
        Header::new(OP_RDMA, 1, dev.mtu as u64, dev.max_init_rd_atom as u64).write(ctl)?;
        let mut req = [0u8; 24];
        req[0..16].copy_from_slice(&dev.gid);
        req[16..20].copy_from_slice(&end.qpn.to_le_bytes());
        req[20..24].copy_from_slice(&end.psn.to_le_bytes());
        ctl.write_all(&req)?;
        let hdr = read_reply(ctl)?;
        let peer_mtu = hdr.c as u32;
        let peer_rd = (hdr.c >> 32) as u32;
        let mut rep = [0u8; 24];
        ctl.read_exact(&mut rep)?;
        let peer_gid: [u8; 16] = rep[0..16].try_into().unwrap();
        let peer_end = QpEnd {
            qpn: u32::from_le_bytes(rep[16..20].try_into().unwrap()),
            psn: u32::from_le_bytes(rep[20..24].try_into().unwrap()),
        };
        qp.connect(
            peer_end,
            &peer_gid,
            peer_mtu.min(dev.mtu),
            dev.max_init_rd_atom.min(peer_rd).max(1),
            QP_TIMEOUT,
        )?;
        let (span, segs) = if per_seg > 0 {
            fetch_segs(ctl)?
        } else {
            (lease_bytes, vec![(hdr.a, hdr.b as u32)])
        };
        let len = stage_bytes.max(MIN_STAGE_BYTES);
        let mut staging = vec![0u8; len];
        let mr = Mr::new(&pd, staging.as_mut_ptr(), len, ibv::ACCESS_LOCAL_WRITE)?;
        Ok(Self {
            qp,
            mr: Some(mr),
            staging,
            pd,
            dev,
            span,
            segs,
        })
    }

    fn ensure_stage(&mut self, need: usize) -> io::Result<()> {
        if self.staging.len() >= need {
            return Ok(());
        }
        // Deregister MR before reallocating staging storage.
        self.mr = None;
        self.staging.resize(need, 0);
        let mr = Mr::new(
            &self.pd,
            self.staging.as_mut_ptr(),
            self.staging.len(),
            ibv::ACCESS_LOCAL_WRITE,
        )?;
        self.mr = Some(mr);
        Ok(())
    }

    fn target(&self, off: u64, len: usize) -> io::Result<(u64, u32)> {
        let seg = (off / self.span) as usize;
        let at = off % self.span;
        match self.segs.get(seg) {
            Some(&(addr, rkey)) if len as u64 <= self.span - at => Ok((addr + at, rkey)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "remote offset out of segment bounds",
            )),
        }
    }

    fn post_batch(&mut self, opcode: u32, ops: &[(usize, u64, usize)]) -> io::Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let lkey = self
            .mr
            .as_ref()
            .ok_or_else(|| io::Error::other("missing RDMA staging MR"))?
            .lkey();
        let base = self.staging.as_ptr() as u64;
        let max_wr = (self.qp.depth as usize).max(1);
        for chunk in ops.chunks(max_wr) {
            let mut sges = Vec::with_capacity(chunk.len());
            let mut wrs = Vec::with_capacity(chunk.len());
            let mut expected = 0usize;
            for (i, &(local_off, remote_off, len)) in chunk.iter().enumerate() {
                let (raddr, rkey) = self.target(remote_off, len)?;
                sges.push(Sge {
                    addr: base + local_off as u64,
                    length: len as u32,
                    lkey,
                });
                let is_last = i + 1 == chunk.len();
                let signaled = is_last || (i + 1) % SIGNAL_STRIDE == 0;
                if signaled {
                    expected += 1;
                }
                wrs.push(SendWr {
                    wr_id: i as u64,
                    num_sge: 1,
                    opcode,
                    send_flags: if signaled { ibv::SEND_SIGNALED } else { 0 },
                    remote_addr: raddr,
                    rkey,
                    ..Default::default()
                });
            }
            for i in 0..chunk.len() {
                wrs[i].sg_list = &mut sges[i];
                if i + 1 < chunk.len() {
                    wrs[i].next = &mut wrs[i + 1];
                }
            }
            // SAFETY: `wrs` and `sges` stay pinned until completions drain.
            unsafe { self.qp.post(wrs.as_mut_ptr())? };
            let mut done = 0usize;
            let mut wc = [Wc::default(); 32];
            while done < expected {
                let n = self.qp.cq.poll(&mut wc)?;
                for item in &wc[..n] {
                    if item.status != 0 {
                        return Err(io::Error::other(format!(
                            "RDMA completion error on {}: {} (vendor {:#x})",
                            self.dev.name,
                            verbs::wc_status(item.status),
                            item.vendor_err
                        )));
                    }
                }
                done += n;
                if n == 0 {
                    std::hint::spin_loop();
                }
            }
        }
        Ok(())
    }
}

fn fetch_segs(ctl: &mut TcpStream) -> io::Result<(u64, Vec<(u64, u32)>)> {
    Header::new(OP_SEGS, 0, 0, 0).write(ctl)?;
    let hdr = read_reply(ctl)?;
    let mut buf = vec![0u8; hdr.a as usize * 16];
    ctl.read_exact(&mut buf)?;
    let mut segs = Vec::with_capacity(hdr.a as usize);
    for chunk in buf.as_chunks::<16>().0 {
        let addr = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let rkey = u64::from_le_bytes(chunk[8..16].try_into().unwrap()) as u32;
        segs.push((addr, rkey));
    }
    Ok((hdr.b, segs))
}

enum Wire {
    Tcp,
    Rdma(Box<RdmaWire>),
}

/// LRU-bounded remote KV page store over TCP or RoCEv2 RDMA.
pub struct RemoteStore {
    // Declare `wire` before `ctl` so QPs drop first.
    wire: Wire,
    ctl: TcpStream,
    span: u64,
    segs: u64,
    slot_bytes: usize,
    max_slots: u64,
    next_slot: u64,
    free_slots: Vec<u64>,
    entries: HashMap<PageKey, u64>,
    lru: LruClock,
    hits: u64,
    misses: u64,
    saves: u64,
    evictions: u64,
}

impl RemoteStore {
    /// Opens a remote lease on `address` for `rank`/`ranks`.
    pub fn open(
        address: &str,
        bytes: u64,
        group: Option<&GroupSpec>,
        rank: u32,
        ranks: u32,
        page_bytes: Option<usize>,
    ) -> io::Result<Self> {
        let mut ctl = connect(address)?;
        let local = ctl.local_addr()?;
        let name = lease_name(local, rank);
        let init_block = page_bytes
            .map(|b| b as u64)
            .unwrap_or_else(|| bytes.clamp(1, 4096));
        let (lease_bytes, span, segs, per_seg) = match group {
            None => {
                let blocks = (bytes / init_block).max(1);
                Header::new(OP_OPEN, init_block, blocks, name.len() as u64).write(&mut ctl)?;
                ctl.write_all(name.as_bytes())?;
                let hdr = read_reply(&mut ctl)?;
                (hdr.b, hdr.b, 1u64, 0u64)
            }
            Some(g) => {
                let nr = ranks.max(1);
                let weight = g.weight.unwrap_or(1000);
                let cap = g.cap.unwrap_or(0);
                let names = format!("{} {name}", g.name);
                let mut payload = Vec::with_capacity(40 + names.len());
                for x in [init_block, bytes, cap] {
                    payload.extend_from_slice(&x.to_le_bytes());
                }
                for x in [nr, rank, weight, 0] {
                    payload.extend_from_slice(&x.to_le_bytes());
                }
                payload.extend_from_slice(names.as_bytes());
                Header::new(OP_GOPEN, payload.len() as u64, 0, 0).write(&mut ctl)?;
                ctl.write_all(&payload)?;
                let hdr = read_reply(&mut ctl)?;
                let seg_span = hdr.c.saturating_mul(init_block);
                let total = hdr.b.saturating_mul(seg_span);
                (total, seg_span, hdr.b, hdr.c)
            }
        };
        let mut token = [0u8; 16];
        ctl.read_exact(&mut token)?;
        let stage_bytes = page_bytes.unwrap_or(MIN_STAGE_BYTES);
        let wire = match RdmaWire::setup(&mut ctl, local, per_seg, lease_bytes, stage_bytes) {
            Ok(rdma) => Wire::Rdma(Box::new(rdma)),
            Err(_) => Wire::Tcp,
        };
        let (slot_bytes, max_slots) = match page_bytes {
            Some(pb) if pb > 0 => (pb, segs.saturating_mul(span / pb as u64)),
            _ => (0, 0),
        };
        Ok(Self {
            wire,
            ctl,
            span,
            segs,
            slot_bytes,
            max_slots,
            next_slot: 0,
            free_slots: Vec::new(),
            entries: HashMap::new(),
            lru: LruClock::default(),
            hits: 0,
            misses: 0,
            saves: 0,
            evictions: 0,
        })
    }

    /// Active transport (`Rdma` or `Tcp`).
    pub fn transport(&self) -> Transport {
        match &self.wire {
            Wire::Tcp => Transport::Tcp,
            Wire::Rdma(_) => Transport::Rdma,
        }
    }

    /// Whether `key` lives in the remote lease.
    pub fn has(&self, key: PageKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Current page count, bytes, and hit/miss counters.
    pub fn stats(&self) -> StoreStats {
        StoreStats {
            pages: self.entries.len(),
            bytes: (self.entries.len() as u64).saturating_mul(self.slot_bytes as u64),
            hits: self.hits,
            misses: self.misses,
            saves: self.saves,
            evictions: self.evictions,
        }
    }

    fn bind_size(&mut self, len: usize) -> bool {
        if len == 0 || len as u64 > self.span {
            return false;
        }
        if self.slot_bytes == 0 {
            self.slot_bytes = len;
            self.max_slots = self.segs.saturating_mul(self.span / len as u64);
        }
        self.slot_bytes == len && self.max_slots > 0
    }

    fn slot_offset(&self, slot: u64) -> u64 {
        let per_seg = self.span / self.slot_bytes as u64;
        let seg = slot / per_seg;
        let in_seg = slot % per_seg;
        seg * self.span + in_seg * self.slot_bytes as u64
    }

    fn alloc_slot(&mut self) -> Option<u64> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        if self.next_slot < self.max_slots {
            let slot = self.next_slot;
            self.next_slot += 1;
            return Some(slot);
        }
        let victim = self.lru.pop_oldest()?;
        let slot = self.entries.remove(&victim)?;
        self.lru.remove(&victim);
        self.evictions += 1;
        Some(slot)
    }

    /// Reads `key` from the remote store into `dst`.
    pub fn load(&mut self, key: PageKey, dst: &mut [u8]) -> io::Result<bool> {
        let Some(&slot) = self.entries.get(&key) else {
            self.misses += 1;
            return Ok(false);
        };
        if dst.len() != self.slot_bytes {
            self.entries.remove(&key);
            self.lru.remove(&key);
            self.free_slots.push(slot);
            self.misses += 1;
            return Ok(false);
        }
        let off = self.slot_offset(slot);
        self.read_raw(off, dst)?;
        self.lru.touch(key);
        self.hits += 1;
        Ok(true)
    }

    /// Reads a batch of keys into contiguous `stride`-byte slices.
    pub fn load_many(
        &mut self,
        keys: &[PageKey],
        dst: &mut [u8],
        stride: usize,
    ) -> io::Result<usize> {
        if keys.is_empty() || stride == 0 || stride != self.slot_bytes {
            return Ok(0);
        }
        let mut plan = Vec::with_capacity(keys.len());
        for &key in keys {
            let Some(&slot) = self.entries.get(&key) else {
                self.misses += 1;
                break;
            };
            plan.push((key, self.slot_offset(slot)));
        }
        if plan.is_empty() {
            return Ok(0);
        }
        let count = plan.len();
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(stride)?;
                let cap = (rdma.staging.len() / stride).max(1);
                let mut idx = 0usize;
                while idx < count {
                    let take = (count - idx).min(cap);
                    let mut ops = Vec::with_capacity(take);
                    for j in 0..take {
                        ops.push((j * stride, plan[idx + j].1, stride));
                    }
                    rdma.post_batch(ibv::WR_RDMA_READ, &ops)?;
                    let bytes = take * stride;
                    dst[idx * stride..idx * stride + bytes].copy_from_slice(&rdma.staging[..bytes]);
                    idx += take;
                }
            }
            Wire::Tcp => {
                let mut idx = 0usize;
                while idx < count {
                    let take = (count - idx).min(MAX_RANGES);
                    Header::new(OP_GATHER, take as u64, 0, 0).write(&mut self.ctl)?;
                    let mut req = Vec::with_capacity(take * 16);
                    for j in 0..take {
                        req.extend_from_slice(&plan[idx + j].1.to_le_bytes());
                        req.extend_from_slice(&(stride as u64).to_le_bytes());
                    }
                    self.ctl.write_all(&req)?;
                    let hdr = read_reply(&mut self.ctl)?;
                    let want = take * stride;
                    if hdr.a as usize != want {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("remote gather returned {} bytes, expected {want}", hdr.a),
                        ));
                    }
                    self.ctl
                        .read_exact(&mut dst[idx * stride..idx * stride + want])?;
                    idx += take;
                }
            }
        }
        for &(key, _) in &plan {
            self.lru.touch(key);
        }
        self.hits += count as u64;
        Ok(count)
    }

    /// Writes `data` under `key`, evicting LRU slots when full.
    pub fn save(&mut self, key: PageKey, data: &[u8]) -> io::Result<bool> {
        if !self.bind_size(data.len()) {
            return Ok(false);
        }
        if self.entries.contains_key(&key) {
            self.lru.touch(key);
            return Ok(false);
        }
        let Some(slot) = self.alloc_slot() else {
            return Ok(false);
        };
        let off = self.slot_offset(slot);
        if let Err(err) = self.write_raw(off, data) {
            self.free_slots.push(slot);
            return Err(err);
        }
        self.entries.insert(key, slot);
        self.lru.touch(key);
        self.saves += 1;
        Ok(true)
    }

    /// Writes a batch of contiguous `stride`-byte pages.
    pub fn save_many(&mut self, keys: &[PageKey], src: &[u8], stride: usize) -> io::Result<usize> {
        if keys.is_empty() || !self.bind_size(stride) {
            return Ok(0);
        }
        let mut plan: Vec<(usize, PageKey, u64)> = Vec::with_capacity(keys.len());
        let mut held = 0u64;
        for (i, &key) in keys.iter().enumerate() {
            if self.entries.contains_key(&key) {
                self.lru.touch(key);
                held += 1;
                continue;
            }
            // Past the lease, a new page would evict this batch.
            if held >= self.max_slots {
                break;
            }
            held += 1;
            let Some(slot) = self.alloc_slot() else {
                break;
            };
            self.entries.insert(key, slot);
            self.lru.touch(key);
            plan.push((i, key, slot));
        }
        if plan.is_empty() {
            return Ok(0);
        }
        let res = self.write_batch(&plan, src, stride);
        if let Err(err) = res {
            for &(_, key, slot) in &plan {
                self.entries.remove(&key);
                self.lru.remove(&key);
                self.free_slots.push(slot);
            }
            return Err(err);
        }
        self.saves += plan.len() as u64;
        Ok(plan.len())
    }

    fn write_batch(
        &mut self,
        plan: &[(usize, PageKey, u64)],
        src: &[u8],
        stride: usize,
    ) -> io::Result<()> {
        let offs: Vec<u64> = plan.iter().map(|&(_, _, s)| self.slot_offset(s)).collect();
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(stride)?;
                let cap = (rdma.staging.len() / stride).max(1);
                let mut idx = 0usize;
                while idx < plan.len() {
                    let take = (plan.len() - idx).min(cap);
                    let mut ops = Vec::with_capacity(take);
                    for j in 0..take {
                        let src_i = plan[idx + j].0;
                        let dst_off = j * stride;
                        rdma.staging[dst_off..dst_off + stride]
                            .copy_from_slice(&src[src_i * stride..(src_i + 1) * stride]);
                        ops.push((dst_off, offs[idx + j], stride));
                    }
                    rdma.post_batch(ibv::WR_RDMA_WRITE, &ops)?;
                    idx += take;
                }
                Ok(())
            }
            Wire::Tcp => {
                for (j, &(src_i, _, _)) in plan.iter().enumerate() {
                    let data = &src[src_i * stride..(src_i + 1) * stride];
                    Header::new(OP_WRITE, offs[j], stride as u64, 0).write(&mut self.ctl)?;
                    self.ctl.write_all(data)?;
                    let _ = read_reply(&mut self.ctl)?;
                }
                Ok(())
            }
        }
    }

    fn read_raw(&mut self, off: u64, dst: &mut [u8]) -> io::Result<()> {
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(dst.len())?;
                rdma.post_batch(ibv::WR_RDMA_READ, &[(0, off, dst.len())])?;
                dst.copy_from_slice(&rdma.staging[..dst.len()]);
                Ok(())
            }
            Wire::Tcp => {
                Header::new(OP_READ, off, dst.len() as u64, 0).write(&mut self.ctl)?;
                let hdr = read_reply(&mut self.ctl)?;
                if hdr.a as usize != dst.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "remote read returned {} bytes, expected {}",
                            hdr.a,
                            dst.len()
                        ),
                    ));
                }
                self.ctl.read_exact(dst)
            }
        }
    }

    fn write_raw(&mut self, off: u64, data: &[u8]) -> io::Result<()> {
        match &mut self.wire {
            Wire::Rdma(rdma) => {
                rdma.ensure_stage(data.len())?;
                rdma.staging[..data.len()].copy_from_slice(data);
                rdma.post_batch(ibv::WR_RDMA_WRITE, &[(0, off, data.len())])
            }
            Wire::Tcp => {
                Header::new(OP_WRITE, off, data.len() as u64, 0).write(&mut self.ctl)?;
                self.ctl.write_all(data)?;
                let _ = read_reply(&mut self.ctl)?;
                Ok(())
            }
        }
    }
}
