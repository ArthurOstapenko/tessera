//! Shared loopback harness for communicating ARX CUDA parity tests.
#![cfg(feature = "cuda")]
#![allow(dead_code)]
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, DeviceBuffer};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::Backing;

pub type B = DeviceBuffer<Context>;
pub const LANES_SINGLE_BIT: u32 = 1 << 16;
pub const LANES_RING_BIT: u32 = 1 << 17;
const TAIL_TAG: u64 = 0x7FF5_D1A9_0000_0000;
const FLAG_STRIDE: u64 = 32;
pub static GPU_LOCK: Mutex<()> = Mutex::new(());
pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn at(p: u64, i: usize) -> &'static AtomicU64 {
    unsafe { &*(p as *const AtomicU64).add(i) }
}

pub struct RankArena {
    pub h: [u64; 4],
    pub d: [u64; 4],
    pub state: B,
    pub blocks: B,
}
impl RankArena {
    pub fn new(ctx: &Context, ranks: usize) -> Self {
        let st = 2 * ArxLink::SEND_BYTES + ArxLink::DIRECT_SLOTS * ArxLink::DIRECT_SLOT_BYTES;
        let p = [st, 2 * ranks * ArxLink::SLOT_BYTES, 4096, 8192].map(|n| ctx.pin(n).unwrap());
        let (h, d) = (p.map(|x| x.0), p.map(|x| x.1));
        unsafe {
            std::ptr::write_bytes(h[2] as *mut u8, 0, 4096);
            std::ptr::write_bytes(h[3] as *mut u8, 0, 8192);
        }
        let [state, blocks] = alloc_n::<2>(ctx, 256);
        let _ = (state.zero().unwrap(), blocks.zero().unwrap());
        Self {
            h,
            d,
            state,
            blocks,
        }
    }
    pub fn args(&self, full: bool) -> KernelArgs {
        let mut a = KernelArgs::new();
        let (s, b) = (self.state.device_ptr(), self.blocks.device_ptr());
        if full {
            push_u64s(&mut a, &[self.d[0], self.d[1], self.d[2], self.d[3], s, b]);
        } else {
            push_u64s(&mut a, &[self.d[0], self.d[3], s, b]);
        }
        a
    }
    pub fn send_args(&self, from: u64, n: usize) -> KernelArgs {
        let mut a = self.args(false);
        a.u64(from).u32(n as u32);
        a
    }
}

pub struct LoopbackGuard<'a, const N: usize> {
    pub ctx: &'a Context,
    pub arenas: [RankArena; N],
    pub stop: Arc<AtomicBool>,
    pub proxy: Option<thread::JoinHandle<()>>,
}
impl<const N: usize> Drop for LoopbackGuard<'_, N> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.proxy.take() {
            let _ = h.join();
        }
        let _ = self.ctx.synchronize();
        for a in &self.arenas {
            a.h.into_iter().for_each(|x| self.ctx.unpin(x));
        }
    }
}

type Addrs = [u64; 4];
type SpawnFn<const N: usize> = fn(&[Addrs; N], Arc<AtomicBool>) -> thread::JoinHandle<()>;
fn spawn_loopback(ranks: &[Addrs; 2], stop: Arc<AtomicBool>) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        let mut done = [0u64; 2];
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..2usize {
                let ([sh, _, _, ch], [_, prh, pfh, _]) = (info[r], info[1 - r]);
                let Some((op, seq, piece, slice, lo, hi)) = poll_ctl(ch, &mut done[r]) else {
                    continue;
                };
                worked = true;
                let (par, len) = ((seq & 1) as usize, hi.saturating_sub(lo));
                let flag = seq * FLAG_STRIDE + piece + 1;
                let dst = (par * 2 + r) * ArxLink::SLOT_BYTES + lo;
                let src = match op {
                    8 => slice + lo,
                    3 => par * ArxLink::SEND_BYTES + (1 - r) * slice + lo,
                    _ => par * ArxLink::SEND_BYTES + lo,
                };
                copy_flag(sh, src, (prh, dst, pfh, r), len, flag, op == 5);
                if op == 8 {
                    at(ch, 9).store(seq, Ordering::Release);
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}

pub fn upload_bytes(ctx: &Context, bytes: &[u8]) -> B {
    let mut b = B::alloc(ctx, bytes.len()).unwrap();
    b.upload(0, bytes).unwrap();
    b
}
macro_rules! rw_slice {
    ($up:ident, $dn:ident, $ty:ty, $sz:literal) => {
        pub fn $up(ctx: &Context, v: &[$ty]) -> B {
            upload_bytes(
                ctx,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
        }
        pub fn $dn(buf: &B, n: usize) -> Vec<$ty> {
            let mut raw = vec![0u8; n * $sz];
            buf.download(0, &mut raw).unwrap();
            raw.as_chunks::<$sz>()
                .0
                .iter()
                .map(|&c| <$ty>::from_le_bytes(c))
                .collect()
        }
    };
}
rw_slice!(upload_bf16, download_bf16, u16, 2);
rw_slice!(upload_f32, download_f32, f32, 4);
pub fn to_bf(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}
pub fn upload_f32_as_bf16(ctx: &Context, v: &[f32]) -> B {
    upload_bf16(ctx, &to_bf(v))
}
pub fn push_u64s(a: &mut KernelArgs, xs: &[u64]) {
    for &x in xs {
        a.u64(x);
    }
}
pub fn push_u32s(a: &mut KernelArgs, xs: &[u32]) {
    for &x in xs {
        a.u32(x);
    }
}
pub fn launch256(ctx: &Context, k: &<Context as Device>::Kernel, gr: u32, a: &mut KernelArgs) {
    ctx.launch(k, (gr, 1, 1), (256, 1, 1), 0, a).unwrap();
}
pub fn assert_no_gpu_err(ar: &[RankArena]) {
    for (r, a) in ar.iter().enumerate() {
        let e = at(a.h[3], 8).load(Ordering::Acquire);
        assert_eq!(e, 0, "rank {r} ctl.gpu_err={e}");
    }
}
pub fn check_bf16(
    ar: &[RankArena],
    bs: &[B],
    n: usize,
    step: usize,
    tol: f32,
    want: impl Fn(usize, usize) -> f32,
) {
    assert_no_gpu_err(ar);
    for (r, b) in bs.iter().enumerate() {
        let got = download_bf16(b, n);
        for i in (0..n).step_by(step) {
            let w = want(r, i);
            assert!(
                (tol == 0.0 && got[i] == f32_to_bf16(w)) || (bf16_to_f32(got[i]) - w).abs() <= tol
            );
        }
    }
}
pub fn verify_pair(
    ar: &[RankArena],
    bf: bool,
    sp: &[B],
    mn: &[B],
    n: usize,
    tol: f32,
    want: impl Fn(usize, usize) -> f32,
) {
    if bf {
        (0..sp.len()).for_each(|r| assert_eq!(download_bf16(&sp[r], n), download_bf16(&mn[r], n)));
        return check_bf16(ar, sp, n, 1, tol, want);
    }
    assert_no_gpu_err(ar);
    for r in 0..sp.len() {
        let (sf, mf) = (download_f32(&sp[r], n), download_f32(&mn[r], n));
        assert_eq!(sf, mf);
        for (i, v) in sf.into_iter().enumerate() {
            let w = want(r, i);
            assert!((tol == 0.0 && v.to_bits() == w.to_bits()) || (v - w).abs() <= tol);
        }
    }
}
pub fn with_gpu(f: impl FnOnce(&Context)) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(ctx) = tessera_gpukit::device::cached_context::<Context>() {
        f(ctx);
    }
}
pub fn flatten_arx(file: &str, src: &str) -> String {
    let opt = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    tessera_device::flatten(file, src, &arx::include, &opt)
        .unwrap()
        .text
}
fn open_loopback<const N: usize>(ctx: &Context, spawn: SpawnFn<N>) -> LoopbackGuard<'_, N> {
    let arenas: [_; N] = std::array::from_fn(|_| RankArena::new(ctx, N));
    ctx.finish().unwrap();
    let (stop, info) = (
        Arc::new(AtomicBool::new(false)),
        std::array::from_fn(|r| arenas[r].h),
    );
    let proxy = Some(spawn(&info, stop.clone()));
    LoopbackGuard {
        ctx,
        arenas,
        stop,
        proxy,
    }
}
pub fn open_loopback2(ctx: &Context) -> LoopbackGuard<'_, 2> {
    open_loopback(ctx, spawn_loopback)
}
pub fn open_ring4_loopback(ctx: &Context) -> LoopbackGuard<'_, 4> {
    open_loopback(ctx, spawn_ring4_loopback)
}
pub fn run_ranks(ctx: &Context, n: usize, f: &dyn Fn(usize)) {
    ctx.finish().unwrap();
    (0..n).for_each(|r| {
        ctx.set_lane(1 + r as u8);
        f(r);
    });
    ctx.set_lane(0);
    ctx.synchronize().unwrap();
}
pub fn mk_f32(n: usize, f: impl Fn(usize) -> f32) -> Vec<f32> {
    (0..n).map(f).collect()
}
pub fn mk_bf(n: usize, f: impl Fn(usize) -> f32) -> Vec<u16> {
    (0..n).map(|i| f32_to_bf16(f(i))).collect()
}
pub fn up_bf<const N: usize>(ctx: &Context, v: &[Vec<u16>; N]) -> [B; N] {
    std::array::from_fn(|r| upload_bf16(ctx, &v[r]))
}
pub fn alloc_n<const N: usize>(ctx: &Context, bytes: usize) -> [B; N] {
    std::array::from_fn(|_| B::alloc(ctx, bytes).unwrap())
}
pub fn poll_ctl(ctl_h: u64, done: &mut u64) -> Option<(u64, u64, u64, usize, usize, usize)> {
    let base = 16 + (*done as usize % 64) * 7;
    if at(ctl_h, base + 6).load(Ordering::Acquire) != *done + 1 {
        return None;
    }
    *done += 1;
    let w = |i: usize| at(ctl_h, base + i).load(Ordering::Relaxed);
    Some((
        w(0),
        w(1),
        w(2),
        w(3) as usize,
        w(4) as usize,
        w(5) as usize,
    ))
}

fn copy_flag(src: u64, off: usize, dst: (u64, usize, u64, usize), len: usize, flag: u64, sl: bool) {
    unsafe {
        let (s, d) = ((src as *const u8).add(off), (dst.0 as *mut u8).add(dst.1));
        std::ptr::copy_nonoverlapping(s, d, len);
        let p = if sl {
            d.add((len + 7) & !7) as *const AtomicU64
        } else {
            (dst.2 as *const AtomicU64).add(dst.3)
        };
        (*p).store(if sl { flag ^ TAIL_TAG } else { flag }, Ordering::Release);
    }
}

fn spawn_ring4_loopback(ranks: &[Addrs; 4], stop: Arc<AtomicBool>) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        type Relay = (u64, u64, usize, usize, bool);
        let mut done = [0u64; 4];
        let mut relay: [VecDeque<Relay>; 4] = std::array::from_fn(|_| VecDeque::new());
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..4usize {
                let (prev, next) = ((r + 3) % 4, (r + 1) % 4);
                while let Some(&(seq, piece, lo, hi, single)) = relay[r].front() {
                    let (flag, len) = (seq * FLAG_STRIDE + piece + 1, hi.saturating_sub(lo));
                    let slot = (((seq & 1) as usize) * 4 + prev) * ArxLink::SLOT_BYTES + lo;
                    let ready = if single {
                        let tp = (info[r][1] as usize + slot + ((len + 7) & !7)) as u64;
                        at(tp, 0).load(Ordering::Acquire) == flag ^ TAIL_TAG
                    } else {
                        at(info[r][2], prev).load(Ordering::Acquire) >= flag
                    };
                    if !ready {
                        break;
                    }
                    relay[r].pop_front();
                    let d = (info[next][1], slot, info[next][2], prev);
                    copy_flag(info[r][1], slot, d, len, flag, single);
                    worked = true;
                }
                let [sh, _, _, ch] = info[r];
                let Some((op, seq, piece, slice, lo, hi)) = poll_ctl(ch, &mut done[r]) else {
                    continue;
                };
                worked = true;
                let (par, len) = ((seq & 1) as usize, hi.saturating_sub(lo));
                let (flag, pair, opp) = (seq * FLAG_STRIDE + piece + 1, r ^ 1, (r + 2) % 4);
                let cross = if r.is_multiple_of(2) { prev } else { next };
                let send_to = |p: usize, s: usize, d: usize, fi: usize, sl: bool| {
                    copy_flag(sh, s, (info[p][1], d, info[p][2], fi), len, flag, sl);
                };
                let (sb, lb) = (ArxLink::SEND_BYTES, ArxLink::SLOT_BYTES);
                if op == 6 {
                    send_to(
                        pair,
                        par * sb + opp * slice + lo,
                        (par * 4 + pair) * lb + lo,
                        pair,
                        false,
                    );
                } else if op == 7 {
                    let dst = (par * 4 + r) * lb + lo;
                    for p in [cross, pair] {
                        send_to(p, par * sb + p * slice + lo, dst, r, false);
                    }
                } else {
                    let (sl, s, dst) = (op == 5, par * sb + lo, (par * 4 + r) * lb + lo);
                    for p in [prev, next] {
                        send_to(p, s, dst, r, sl);
                    }
                    relay[r].push_back((seq, piece, lo, hi, sl));
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}
