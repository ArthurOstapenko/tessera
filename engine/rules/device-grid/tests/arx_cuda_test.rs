//! Communicating two-rank CUDA parity tests for ARX collective kernels.

#![cfg(feature = "cuda")]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use tessera_device_grid::arx;
use tessera_engine_comm::ArxLink;
use tessera_gpukit::cuda::Context;
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_mem::Backing;

const CTL_DIRECT_ACK: usize = 9;
const CTL_RING: usize = 16;
const RING_CAP: usize = 64;
const WORK_WORDS: usize = 7;
const MODE_SCATTER_PIECE: u64 = 3;
const MODE_FULL_SINGLE: u64 = 5;
const MODE_DIRECT_FULL: u64 = 8;
const TAIL_TAG: u64 = 0x7FF5_D1A9_0000_0000;
const FLAG_STRIDE: u64 = 32;
const LANES_SINGLE_BIT: u32 = 1 << 16;
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

struct RankArena {
    send_h: u64,
    send_d: u64,
    recv_h: u64,
    recv_d: u64,
    flag_h: u64,
    flag_d: u64,
    ctl_h: u64,
    ctl_d: u64,
    state: DeviceBuffer<Context>,
    blocks: DeviceBuffer<Context>,
}

impl RankArena {
    fn new(ctx: &Context, ranks: usize) -> Self {
        let send_total =
            2 * ArxLink::SEND_BYTES + ArxLink::DIRECT_SLOTS * ArxLink::DIRECT_SLOT_BYTES;
        let (send_h, send_d) = ctx.pin(send_total).unwrap();
        let (recv_h, recv_d) = ctx.pin(2 * ranks * ArxLink::SLOT_BYTES).unwrap();
        let (flag_h, flag_d) = ctx.pin(4096).unwrap();
        let (ctl_h, ctl_d) = ctx.pin(8192).unwrap();
        unsafe {
            std::ptr::write_bytes(flag_h as *mut u8, 0, 4096);
            std::ptr::write_bytes(ctl_h as *mut u8, 0, 8192);
        }
        let state = DeviceBuffer::alloc(ctx, 256).unwrap();
        let blocks = DeviceBuffer::alloc(ctx, 256).unwrap();
        state.zero().unwrap();
        blocks.zero().unwrap();
        Self {
            send_h,
            send_d,
            recv_h,
            recv_d,
            flag_h,
            flag_d,
            ctl_h,
            ctl_d,
            state,
            blocks,
        }
    }

    fn free(&self, ctx: &Context) {
        ctx.unpin(self.send_h);
        ctx.unpin(self.recv_h);
        ctx.unpin(self.flag_h);
        ctx.unpin(self.ctl_h);
    }
}

struct LoopbackGuard<'a> {
    ctx: &'a Context,
    arenas: [RankArena; 2],
    stop: Arc<AtomicBool>,
    proxy: Option<thread::JoinHandle<()>>,
}

impl Drop for LoopbackGuard<'_> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.proxy.take() {
            let _ = h.join();
        }
        let _ = self.ctx.synchronize();
        for a in &self.arenas {
            a.free(self.ctx);
        }
    }
}

fn spawn_loopback(
    ranks: &[(u64, u64, u64, u64); 2],
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        let mut done = [0u64; 2];
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..2usize {
                let (send_h, _, _, ctl_h) = info[r];
                let (_, peer_recv_h, peer_flag_h, _) = info[1 - r];
                let base = CTL_RING + (done[r] as usize % RING_CAP) * WORK_WORDS;
                let ctl = ctl_h as *const AtomicU64;
                let tag = unsafe { (*ctl.add(base + WORK_WORDS - 1)).load(Ordering::Acquire) };
                if tag != done[r] + 1 {
                    continue;
                }
                worked = true;
                done[r] += 1;
                let w = |i: usize| unsafe { (*ctl.add(base + i)).load(Ordering::Relaxed) };
                let (op, seq, piece, slice, lo, hi) = (
                    w(0),
                    w(1),
                    w(2),
                    w(3) as usize,
                    w(4) as usize,
                    w(5) as usize,
                );
                let par = (seq & 1) as usize;
                let len = hi.saturating_sub(lo);
                let flag = seq * FLAG_STRIDE + piece + 1;
                let peer = 1 - r;
                let dst_slot = (par * 2 + r) * ArxLink::SLOT_BYTES + lo;
                let direct = op == MODE_DIRECT_FULL;
                let single = op == MODE_FULL_SINGLE;
                let src_off = if direct {
                    slice + lo
                } else if op == MODE_SCATTER_PIECE {
                    par * ArxLink::SEND_BYTES + peer * slice + lo
                } else {
                    par * ArxLink::SEND_BYTES + lo
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (send_h as *const u8).add(src_off),
                        (peer_recv_h as *mut u8).add(dst_slot),
                        len,
                    );
                    if single {
                        let tail_off = (len + 7) & !7;
                        let tail_ptr =
                            (peer_recv_h as *mut u8).add(dst_slot + tail_off) as *const AtomicU64;
                        (*tail_ptr).store(flag ^ TAIL_TAG, Ordering::Release);
                    } else {
                        let fptr = (peer_flag_h as *const AtomicU64).add(r);
                        (*fptr).store(flag, Ordering::Release);
                    }
                    if direct {
                        (*ctl.add(CTL_DIRECT_ACK)).store(seq, Ordering::Release);
                    }
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}

fn upload_bytes(ctx: &Context, bytes: &[u8]) -> DeviceBuffer<Context> {
    let mut buf = DeviceBuffer::alloc(ctx, bytes.len()).unwrap();
    buf.upload(0, bytes).unwrap();
    buf
}

fn upload_bf16(ctx: &Context, vals: &[u16]) -> DeviceBuffer<Context> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(ctx, &bytes)
}

fn download_bf16(buf: &DeviceBuffer<Context>, n: usize) -> Vec<u16> {
    let mut raw = vec![0u8; n * 2];
    buf.download(0, &mut raw).unwrap();
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn upload_f32(ctx: &Context, vals: &[f32]) -> DeviceBuffer<Context> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(ctx, &bytes)
}

fn download_f32(buf: &DeviceBuffer<Context>, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 4];
    buf.download(0, &mut raw).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn flatten_arx(file: &str, src: &str) -> String {
    let (_, self_copy, wire, split) = arx::source();
    let options = tessera_device::Options::plain(tessera_device::Backend::Cuda);
    tessera_device::flatten(
        file,
        src,
        &|name| match name {
            "self_copy.cuh" => Some(self_copy.to_string()),
            "arx_wire.cuh" => Some(wire.to_string()),
            "split.cuh" => Some(split.to_string()),
            _ => None,
        },
        &options,
    )
    .unwrap()
    .text
}

fn open_loopback2(ctx: &Context) -> LoopbackGuard<'_> {
    let arenas = [RankArena::new(ctx, 2), RankArena::new(ctx, 2)];
    ctx.finish().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let info = std::array::from_fn(|r| {
        (
            arenas[r].send_h,
            arenas[r].recv_h,
            arenas[r].flag_h,
            arenas[r].ctl_h,
        )
    });
    let proxy = spawn_loopback(&info, stop.clone());
    LoopbackGuard {
        ctx,
        arenas,
        stop,
        proxy: Some(proxy),
    }
}

impl RankArena {
    fn base_args(&self) -> KernelArgs {
        let mut a = KernelArgs::new();
        a.u64(self.send_d).u64(self.recv_d).u64(self.flag_d);
        a.u64(self.ctl_d).device_ptr(self.state.device_ptr());
        a.device_ptr(self.blocks.device_ptr());
        a
    }

    fn send_args(&self, from: u64, n: usize) -> KernelArgs {
        let mut a = KernelArgs::new();
        a.u64(self.send_d).u64(self.ctl_d);
        a.device_ptr(self.state.device_ptr());
        a.device_ptr(self.blocks.device_ptr());
        a.u64(from).u32(n as u32);
        a
    }
}

#[test]
fn arx_cuda_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let text = flatten_arx("arx.cu", arx::source().0);
    let k_one = ctx.compile(&text, "tessera_arx_one_bf16io_bf16").unwrap();
    let k_two = ctx.compile(&text, "tessera_arx_two_bf16io_bf16").unwrap();
    let k_rs = ctx.compile(&text, "tessera_arx_rs_bf16io_bf16").unwrap();
    let k_norm = ctx
        .compile(&text, "tessera_arx_one_norm_bf16io_bf16")
        .unwrap();
    let k_ag_f32 = ctx.compile(&text, "tessera_arx_allgather").unwrap();
    let k_ag_bf16 = ctx.compile(&text, "tessera_arx_allgather_bf16io").unwrap();
    let k_agu_f32 = ctx.compile(&text, "tessera_arx_allgather_uneven").unwrap();
    let k_agu_bf16 = ctx
        .compile(&text, "tessera_arx_allgather_uneven_bf16io")
        .unwrap();

    let guard = open_loopback2(ctx);
    let timeout = (5.0 * ctx.ticks()) as u64;
    let base_args = |r: usize| guard.arenas[r].base_args();

    // One-shot, direct-staged, and two-shot BF16 all_reduce.
    let sl = 1 | LANES_SINGLE_BIT;
    for (label, kernel, n, grid, lanes, direct) in [
        ("one-single", &k_one, 64usize, 1u32, sl, None),
        ("one-multi", &k_one, 256, 1, 1, None),
        ("two-shot", &k_two, 2048, 2, 1, None),
        ("direct-0", &k_one, 7168, 1, 1, Some(0usize)),
        ("direct-1", &k_one, 4 * 7168, 4, 1, Some(1)),
        ("direct-2", &k_one, 7168, 2, 1, Some(2)),
    ] {
        let v0: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16((i % 31) as f32 * 0.25 + 1.0))
            .collect();
        let v1: Vec<u16> = (0..n)
            .map(|i| f32_to_bf16(0.5 - (i % 17) as f32 * 0.125))
            .collect();
        let in_b = direct
            .is_none()
            .then(|| [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)]);
        let off = direct.map(|s| 2 * ArxLink::SEND_BYTES + s * ArxLink::DIRECT_SLOT_BYTES);
        if let Some(o) = off {
            for (r, v) in [&v0, &v1].into_iter().enumerate() {
                let dst = (guard.arenas[r].send_h as *mut u8).wrapping_add(o);
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, dst, n * 2) };
            }
        }
        let out_b = [0, 1].map(|_| DeviceBuffer::alloc(ctx, n * 2).unwrap());
        ctx.finish().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            ctx.set_lane(1 + r as u8);
            let from = off.map_or_else(
                || in_b.as_ref().unwrap()[r].device_ptr(),
                |o| guard.arenas[r].send_d + o as u64,
            );
            let mut args = base_args(r);
            args.u64(from).u64(ob.device_ptr()).u32(n as u32);
            args.u32(r as u32).u32(2).u32(lanes).u64(timeout);
            ctx.launch(kernel, (grid, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            for (i, g) in download_bf16(ob, n).into_iter().enumerate() {
                let want = f32_to_bf16(bf16_to_f32(v0[i]) + bf16_to_f32(v1[i]));
                assert_eq!(g, want, "{label} r={r} i={i}");
            }
        }
    }

    // Multi-chunk reduce_scatter (two chunks with parity flip).
    {
        let part = 128usize;
        let total = part * 2;
        let v0: Vec<u16> = (0..total)
            .map(|i| f32_to_bf16((i as f32) * 0.125))
            .collect();
        let v1: Vec<u16> = (0..total)
            .map(|i| f32_to_bf16(1.0 + (i as f32) * 0.0625))
            .collect();
        let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
        let out_b = [
            DeviceBuffer::alloc(ctx, part * 2).unwrap(),
            DeviceBuffer::alloc(ctx, part * 2).unwrap(),
        ];
        ctx.finish().unwrap();
        for r in 0..2 {
            ctx.set_lane(1 + r as u8);
            let mut args = base_args(r);
            args.u64(in_b[r].device_ptr())
                .u64(out_b[r].device_ptr())
                .u32(part as u32)
                .u32(64)
                .u32(r as u32)
                .u32(2)
                .u32(1)
                .u64(timeout);
            ctx.launch(&k_rs, (2, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            let got = download_bf16(ob, part);
            for (i, &g) in got.iter().enumerate() {
                let idx = r * part + i;
                let want = f32_to_bf16(bf16_to_f32(v0[idx]) + bf16_to_f32(v1[idx]));
                assert_eq!(g, want, "rs_bf16 r={r} i={i}");
            }
        }
    }

    // Fused BF16 add+norm across the 8192 cache cutoff.
    for width in [64usize, 8256usize] {
        let mut prev_out: Option<Vec<u16>> = None;
        for with_save in [false, true] {
            // Sum rounds in BF16 before residual add.
            let v0 = vec![f32_to_bf16(1.0); width];
            let v1 = vec![f32_to_bf16(0.005859375); width];
            let resid = vec![f32_to_bf16(-1.0); width];
            let weight = vec![f32_to_bf16(1.0); width];
            let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
            let res_b = upload_bf16(ctx, &resid);
            let w_b = upload_bf16(ctx, &weight);
            let out_b = [
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
            ];
            let save_b = [
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
                DeviceBuffer::alloc(ctx, width * 2).unwrap(),
            ];
            let eps = 1e-6f32;
            ctx.finish().unwrap();
            for r in 0..2 {
                ctx.set_lane(1 + r as u8);
                let mut args = base_args(r);
                args.u64(in_b[r].device_ptr())
                    .u64(res_b.device_ptr())
                    .u64(w_b.device_ptr())
                    .u64(out_b[r].device_ptr())
                    .u64(if with_save { save_b[r].device_ptr() } else { 0 })
                    .u32(1)
                    .u32(width as u32)
                    .u32(eps.to_bits())
                    .u32(1)
                    .u32(r as u32)
                    .u32(2)
                    .u32(1)
                    .u64(timeout);
                ctx.launch(&k_norm, (1, 1, 1), (256, 1, 1), 0, &mut args)
                    .unwrap();
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();

            // Expected: round_bf16(r0 + r1) + resid = 0.0078125.
            let ar_rounded = bf16_to_f32(f32_to_bf16(bf16_to_f32(v0[0]) + bf16_to_f32(v1[0])));
            let s_val = ar_rounded + bf16_to_f32(resid[0]);
            let inv = 1.0f32 / (s_val * s_val + eps).sqrt();
            let want_out = bf16_to_f32(f32_to_bf16(s_val * inv));
            let want_save = f32_to_bf16(s_val);
            // Skipping BF16 rounding shifts save by 25%.
            for r in 0..2 {
                let got_out = download_bf16(&out_b[r], width);
                for i in [0, width / 2, width - 1] {
                    let g = bf16_to_f32(got_out[i]);
                    assert!(
                        (g - want_out).abs() <= 1e-2,
                        "one_norm width={width} save={with_save} r={r} i={i}: got {g} want {want_out}"
                    );
                }
                if r == 0 {
                    if let Some(ref p) = prev_out {
                        assert_eq!(got_out, *p, "one_norm width={width} save vs no-save drift");
                    } else {
                        prev_out = Some(got_out);
                    }
                }
                if with_save {
                    let got_save = download_bf16(&save_b[r], width);
                    assert_eq!(got_save[0], want_save, "one_norm save width={width} r={r}");
                    assert_eq!(got_save[width - 1], want_save);
                }
            }
        }
    }

    // One-shot, pipelined, and uneven F32/BF16 all_gather.
    let run_ag2 = |kernel: &_,
                   rows: usize,
                   w: [usize; 2],
                   grid: u32,
                   elem: usize,
                   lanes: u32,
                   aliased: bool,
                   uneven: bool,
                   b0: &[u8],
                   b1: &[u8]| {
        let in_b = [upload_bytes(ctx, b0), upload_bytes(ctx, b1)];
        let tot = rows * (w[0] + w[1]) * elem;
        let mut out_b = [
            DeviceBuffer::alloc(ctx, tot).unwrap(),
            DeviceBuffer::alloc(ctx, tot).unwrap(),
        ];
        if aliased {
            out_b[0].upload(0, b0).unwrap();
            out_b[1].upload(0, b1).unwrap();
        }
        ctx.finish().unwrap();
        let p01 = (w[0] as u64) | ((w[1] as u64) << 32);
        for r in 0..2 {
            ctx.set_lane(1 + r as u8);
            let mut args = base_args(r);
            let from_p = if aliased {
                out_b[r].device_ptr()
            } else {
                in_b[r].device_ptr()
            };
            args.u64(from_p).u64(out_b[r].device_ptr()).u32(rows as u32);
            if uneven {
                args.u64(p01).u64(0).u64(0).u64(0);
            } else {
                args.u32(w[0] as u32);
            }
            args.u32(r as u32).u32(2).u32(lanes).u64(timeout);
            ctx.launch(kernel, (grid, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        let (r0, r1, stride_b) = (w[0] * elem, w[1] * elem, (w[0] + w[1]) * elem);
        let mut raw = vec![0u8; tot];
        for (r, ob) in out_b.iter().enumerate() {
            ob.download(0, &mut raw).unwrap();
            for row in 0..rows {
                assert_eq!(
                    &raw[row * stride_b..row * stride_b + r0],
                    &b0[row * r0..(row + 1) * r0],
                    "ag r={r} row={row} s=0"
                );
                assert_eq!(
                    &raw[row * stride_b + r0..(row + 1) * stride_b],
                    &b1[row * r1..(row + 1) * r1],
                    "ag r={r} row={row} s=1"
                );
            }
        }
    };
    for (rows, w, grid, aliased) in [
        (2, 64, 1, false),
        (4, 20_480, 4, false),
        (4, 20_480, 4, true),
    ] {
        let b0: Vec<u8> = (0..rows * w)
            .flat_map(|i| ((i % 97) as f32 * 0.25 + 1.0).to_le_bytes())
            .collect();
        let b1: Vec<u8> = (0..rows * w)
            .flat_map(|i| (-((i % 89) as f32) * 0.125 - 0.5).to_le_bytes())
            .collect();
        run_ag2(
            &k_ag_f32,
            rows,
            [w, w],
            grid,
            4,
            1,
            aliased,
            false,
            &b0,
            &b1,
        );
    }
    for (rows, w, grid) in [(2, 64, 1), (4, 40_960, 4)] {
        let b0: Vec<u8> = (0..rows * w)
            .flat_map(|i| f32_to_bf16((i % 73) as f32 * 0.25 + 0.5).to_le_bytes())
            .collect();
        let b1: Vec<u8> = (0..rows * w)
            .flat_map(|i| f32_to_bf16((i % 67) as f32 * 0.125 - 1.0).to_le_bytes())
            .collect();
        run_ag2(&k_ag_bf16, rows, [w, w], grid, 2, 1, false, false, &b0, &b1);
    }
    for (k, rows, w, grid, elem, lanes, aliased) in [
        (&k_agu_f32, 3, [13, 19], 1, 4, sl, false),
        (&k_agu_f32, 4, [27_296, 27_312], 4, 4, 1, true),
        (&k_agu_bf16, 1, [27_296, 27_312], 1, 2, sl, false),
        (&k_agu_bf16, 8, [27_296, 27_312], 4, 2, 1, false),
    ] {
        let b0: Vec<u8> = (0..rows * w[0] * elem)
            .map(|i| (i * 31 + 7) as u8)
            .collect();
        let b1: Vec<u8> = (0..rows * w[1] * elem)
            .map(|i| (i * 17 + 3) as u8)
            .collect();
        run_ag2(k, rows, w, grid, elem, lanes, aliased, true, &b0, &b1);
    }

    drop(guard);
}

const MODE_RS_RING_HOP1: u64 = 6;
const MODE_RS_RING_HOP2: u64 = 7;

struct RingGuard<'a> {
    ctx: &'a Context,
    arenas: [RankArena; 4],
    stop: Arc<AtomicBool>,
    proxy: Option<thread::JoinHandle<()>>,
}

impl Drop for RingGuard<'_> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.proxy.take() {
            let _ = h.join();
        }
        let _ = self.ctx.synchronize();
        for a in &self.arenas {
            a.free(self.ctx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_flag(
    src_base: u64,
    src_off: usize,
    dst_recv: u64,
    dst_slot: usize,
    dst_flag: u64,
    flag_peer: usize,
    len: usize,
    flag: u64,
) {
    unsafe {
        std::ptr::copy_nonoverlapping(
            (src_base as *const u8).add(src_off),
            (dst_recv as *mut u8).add(dst_slot),
            len,
        );
        let fptr = (dst_flag as *const AtomicU64).add(flag_peer);
        (*fptr).store(flag, Ordering::Release);
    }
}

fn spawn_ring4_loopback(
    ranks: &[(u64, u64, u64, u64); 4],
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let info = *ranks;
    thread::spawn(move || {
        let mut done = [0u64; 4];
        let mut relay: [std::collections::VecDeque<(u64, u64, usize, usize)>; 4] =
            std::array::from_fn(|_| std::collections::VecDeque::new());
        while !stop.load(Ordering::Acquire) {
            let mut worked = false;
            for r in 0..4usize {
                let prev = (r + 3) % 4;
                let next = (r + 1) % 4;
                while let Some(&(seq, piece, lo, hi)) = relay[r].front() {
                    let flag = seq * FLAG_STRIDE + piece + 1;
                    let fptr = unsafe { &*(info[r].2 as *const AtomicU64).add(prev) };
                    if fptr.load(Ordering::Acquire) < flag {
                        break;
                    }
                    relay[r].pop_front();
                    let par = (seq & 1) as usize;
                    let slot = (par * 4 + prev) * ArxLink::SLOT_BYTES + lo;
                    copy_flag(
                        info[r].1,
                        slot,
                        info[next].1,
                        slot,
                        info[next].2,
                        prev,
                        hi.saturating_sub(lo),
                        flag,
                    );
                    worked = true;
                }
                let (send_h, _, _, ctl_h) = info[r];
                let base = CTL_RING + (done[r] as usize % RING_CAP) * WORK_WORDS;
                let ctl = ctl_h as *const AtomicU64;
                let tag = unsafe { (*ctl.add(base + WORK_WORDS - 1)).load(Ordering::Acquire) };
                if tag != done[r] + 1 {
                    continue;
                }
                worked = true;
                done[r] += 1;
                let w = |i: usize| unsafe { (*ctl.add(base + i)).load(Ordering::Relaxed) };
                let (op, seq, piece, slice, lo, hi) = (
                    w(0),
                    w(1),
                    w(2),
                    w(3) as usize,
                    w(4) as usize,
                    w(5) as usize,
                );
                let par = (seq & 1) as usize;
                let len = hi.saturating_sub(lo);
                let flag = seq * FLAG_STRIDE + piece + 1;
                let pair = r ^ 1;
                let cross = if r.is_multiple_of(2) { prev } else { next };
                let opp = (r + 2) % 4;
                if op == MODE_RS_RING_HOP1 {
                    let src = par * ArxLink::SEND_BYTES + opp * slice + lo;
                    let dst = (par * 4 + pair) * ArxLink::SLOT_BYTES + lo;
                    copy_flag(
                        send_h,
                        src,
                        info[pair].1,
                        dst,
                        info[pair].2,
                        pair,
                        len,
                        flag,
                    );
                } else if op == MODE_RS_RING_HOP2 {
                    let dst = (par * 4 + r) * ArxLink::SLOT_BYTES + lo;
                    let c_src = par * ArxLink::SEND_BYTES + cross * slice + lo;
                    let p_src = par * ArxLink::SEND_BYTES + pair * slice + lo;
                    copy_flag(
                        send_h,
                        c_src,
                        info[cross].1,
                        dst,
                        info[cross].2,
                        r,
                        len,
                        flag,
                    );
                    copy_flag(send_h, p_src, info[pair].1, dst, info[pair].2, r, len, flag);
                } else {
                    let src = par * ArxLink::SEND_BYTES + lo;
                    let dst = (par * 4 + r) * ArxLink::SLOT_BYTES + lo;
                    for peer in [prev, next] {
                        copy_flag(send_h, src, info[peer].1, dst, info[peer].2, r, len, flag);
                    }
                    relay[r].push_back((seq, piece, lo, hi));
                }
            }
            if !worked {
                std::hint::spin_loop();
            }
        }
    })
}

#[test]
fn arx_ring4_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let flat = flatten_arx("arx.cu", arx::source().0);
    let text = format!("#define ARX_RING_RS 1\n{flat}");
    let k_rs_bf = ctx.compile(&text, "tessera_arx_rs_bf16io_bf16").unwrap();
    let k_rs_fp8 = ctx.compile(&text, "tessera_arx_rs_bf16io_fp8").unwrap();
    let k_two_bf = ctx.compile(&text, "tessera_arx_two_bf16io_bf16").unwrap();
    let k_ag_f32 = ctx.compile(&text, "tessera_arx_allgather").unwrap();

    let arenas = std::array::from_fn(|_| RankArena::new(ctx, 4));
    ctx.finish().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let info = std::array::from_fn(|r| {
        let a = &arenas[r];
        (a.send_h, a.recv_h, a.flag_h, a.ctl_h)
    });
    let proxy = Some(spawn_ring4_loopback(&info, stop.clone()));
    let guard = RingGuard {
        ctx,
        arenas,
        stop,
        proxy,
    };
    let timeout = (10.0 * ctx.ticks()) as u64;

    let run_ring4 = |kernel: &_,
                     in_b: &[DeviceBuffer<Context>; 4],
                     out_b: &[DeviceBuffer<Context>; 4],
                     len: u32,
                     max_part: Option<u32>,
                     grid: u32| {
        ctx.finish().unwrap();
        for r in 0..4 {
            ctx.set_lane(1 + r as u8);
            let mut args = guard.arenas[r].base_args();
            args.u64(in_b[r].device_ptr())
                .u64(out_b[r].device_ptr())
                .u32(len);
            if let Some(mp) = max_part {
                args.u32(mp);
            }
            args.u32(r as u32).u32(4).u32(1).u64(timeout);
            ctx.launch(kernel, (grid, 1, 1), (256, 1, 1), 0, &mut args)
                .unwrap();
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
    };

    // 4-rank ring reduce_scatter (multi-chunk BF16 and multi-piece FP8).
    for (label, kernel, part, max_part, grid, step, tol) in [
        (
            "rs_bf16", &k_rs_bf, 256usize, 128u32, 2u32, 1usize, 0.0625f32,
        ),
        ("rs_fp8", &k_rs_fp8, 262_144, 262_144, 4, 257, 0.25),
    ] {
        let total = part * 4;
        let vals: [Vec<u16>; 4] = std::array::from_fn(|r| {
            (0..total)
                .map(|i| f32_to_bf16(((r + 1) as f32) * 0.25 + ((i % 13) as f32 - 6.0) * 0.125))
                .collect()
        });
        let in_b: [_; 4] = std::array::from_fn(|r| upload_bf16(ctx, &vals[r]));
        let out_b: [_; 4] = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, part * 2).unwrap());
        run_ring4(kernel, &in_b, &out_b, part as u32, Some(max_part), grid);
        for (r, ob) in out_b.iter().enumerate() {
            let got = download_bf16(ob, part);
            for i in (0..part).step_by(step) {
                let idx = r * part + i;
                let want: f32 = (0..4).map(|k| bf16_to_f32(vals[k][idx])).sum();
                let diff = (bf16_to_f32(got[i]) - want).abs();
                assert!(
                    diff <= tol,
                    "ring {label} r={r} i={i} got={} want={want}",
                    bf16_to_f32(got[i])
                );
            }
        }
    }

    // 4-rank ring two-shot BF16 all_reduce.
    let n = 4096usize;
    let vals: [Vec<u16>; 4] = std::array::from_fn(|r| {
        (0..n)
            .map(|i| f32_to_bf16(((r + 1) as f32) * 0.5 + (i % 11) as f32 * 0.125))
            .collect()
    });
    let in_b: [_; 4] = std::array::from_fn(|r| upload_bf16(ctx, &vals[r]));
    let out_b: [_; 4] = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, n * 2).unwrap());
    run_ring4(&k_two_bf, &in_b, &out_b, n as u32, None, 2);
    for (r, ob) in out_b.iter().enumerate() {
        let got = download_bf16(ob, n);
        for (i, &g) in got.iter().enumerate() {
            let want: f32 = (0..4).map(|k| bf16_to_f32(vals[k][i])).sum();
            let diff = (bf16_to_f32(g) - want).abs();
            assert!(
                diff <= 0.0625,
                "ring two_bf16 r={r} i={i} got={} want={want}",
                bf16_to_f32(g)
            );
        }
    }

    // 4-rank ring pipelined F32 all_gather (>256 KiB).
    let (rows, width) = (4usize, 20_480usize);
    let n = rows * width;
    let vals_f32: [Vec<f32>; 4] = std::array::from_fn(|r| {
        (0..n)
            .map(|i| ((r + 1) as f32) * 10.0 + (i % 61) as f32 * 0.25)
            .collect()
    });
    let in_ag: [_; 4] = std::array::from_fn(|r| upload_f32(ctx, &vals_f32[r]));
    let out_ag: [_; 4] = std::array::from_fn(|_| DeviceBuffer::alloc(ctx, n * 4 * 4).unwrap());
    run_ring4(
        &k_ag_f32,
        &in_ag,
        &out_ag,
        rows as u32,
        Some(width as u32),
        4,
    );
    let cols = width * 4;
    for (r, ob) in out_ag.iter().enumerate() {
        let got = download_f32(ob, rows * cols);
        for row in 0..rows {
            for src in 0..4 {
                for col in (0..width).step_by(257) {
                    assert_eq!(
                        got[row * cols + src * width + col],
                        vals_f32[src][row * width + col],
                        "ring ag_f32 r={r} row={row} src={src} col={col}"
                    );
                }
            }
        }
    }
}

#[test]
fn arx_split_parity() {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = cached_context::<Context>() else {
        return;
    };
    let sp_t = flatten_arx("arx_split.cu", arx::split_source());
    let mn_t = flatten_arx("arx.cu", arx::source().0);
    let c = |t: &str, name| ctx.compile(t, name).unwrap();
    let k_s1 = c(&sp_t, "tessera_arx_one_send_bf16io_bf16");
    let k_w1 = c(&sp_t, "tessera_arx_one_wait_bf16io_bf16");
    let k_wn = c(&sp_t, "tessera_arx_one_wait_norm_bf16io_bf16");
    let k_norm = c(&mn_t, "tessera_arx_one_norm_bf16io_bf16");
    let g = open_loopback2(ctx);
    let (timeout, sl) = ((5.0 * ctx.ticks()) as u64, 1 | LANES_SINGLE_BIT);
    let go = |k, gr, a: &mut KernelArgs| ctx.launch(k, (gr, 1, 1), (256, 1, 1), 0, a).unwrap();

    // One-shot split sum, direct-stage reuse, and wait-norm parity.
    let (rows, w) = (4usize, 3584usize);
    let n = rows * w;
    let mk = |m, f: fn(usize) -> f32| (0..m).map(|i| f32_to_bf16(f(i))).collect::<Vec<u16>>();
    let v0 = mk(n, |i| ((i % 31) as f32 - 14.0) * 0.05);
    let v1 = mk(n, |i| ((i % 17) as f32 - 8.0) * 0.07);
    let res = mk(n, |i| ((i % 19) as f32 - 9.0) * 0.03);
    let wt = mk(w, |i| 0.5 + (i % 13) as f32 * 0.08);
    let want = (0..n)
        .map(|i| f32_to_bf16(bf16_to_f32(v0[i]) + bf16_to_f32(v1[i])))
        .collect::<Vec<_>>();
    let in_b = [upload_bf16(ctx, &v0), upload_bf16(ctx, &v1)];
    let (rb, wb) = (upload_bf16(ctx, &res), upload_bf16(ctx, &wt));
    let alloc = |b| [0, 1].map(|_| DeviceBuffer::alloc(ctx, b).unwrap());
    let (out_b, sav_b) = (alloc(n * 2), alloc(n * 2));
    let off = 2 * ArxLink::SEND_BYTES;
    for (r, v) in [&v0, &v1].into_iter().enumerate() {
        let d = (g.arenas[r].send_h as *mut u8).wrapping_add(off);
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, d, n * 2) };
    }
    ctx.finish().unwrap();
    for &(direct, lanes, sg) in &[(false, sl, 4u32), (true, 1, 1), (true, 1, 1), (true, 1, 1)] {
        out_b.iter().for_each(|ob| ob.zero().unwrap());
        ctx.finish().unwrap();
        for (r, ob) in out_b.iter().enumerate() {
            ctx.set_lane(1 + r as u8);
            let ar = &g.arenas[r];
            let p = if direct {
                ar.send_d + off as u64
            } else {
                in_b[r].device_ptr()
            };
            go(&k_s1, sg, ar.send_args(p, n).u32(lanes));
            let mut wa = ar.base_args();
            wa.u64(p).u64(ob.device_ptr()).u32(n as u32);
            go(&k_w1, 4, wa.u32(r as u32).u32(2).u32(lanes).u64(timeout));
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        for ob in &out_b {
            assert_eq!(download_bf16(ob, n), want);
        }
    }
    let mut got_norm = Vec::new();
    for split in [true, false] {
        out_b.iter().chain(&sav_b).for_each(|b| b.zero().unwrap());
        ctx.finish().unwrap();
        for r in 0..2usize {
            ctx.set_lane(1 + r as u8);
            let (ar, p) = (&g.arenas[r], in_b[r].device_ptr());
            if split {
                go(&k_s1, 4, ar.send_args(p, n).u32(sl));
            }
            let mut a = ar.base_args();
            a.u64(p).u64(rb.device_ptr()).u64(wb.device_ptr());
            a.u64(out_b[r].device_ptr()).u64(sav_b[r].device_ptr());
            for u in [rows as u32, w as u32, 1e-6f32.to_bits(), 1] {
                a.u32(u);
            }
            let k = if split { &k_wn } else { &k_norm };
            go(k, rows as u32, a.u32(r as u32).u32(2).u32(sl).u64(timeout));
        }
        ctx.set_lane(0);
        ctx.synchronize().unwrap();
        got_norm.push([0, 1].map(|r| (download_bf16(&out_b[r], n), download_bf16(&sav_b[r], n))));
    }
    assert_eq!(got_norm[0], got_norm[1]);
    // Mixed-dtype one_norm and two_norm_fp8 parity.
    let (mr, mw, mn) = (128usize, 4096usize, 128 * 4096);
    let f0: Vec<f32> = (0..mn).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
    let f1: Vec<f32> = (0..mn).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let up_bf =
        |f: &[f32]| upload_bf16(ctx, &f.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<_>>());
    let mb_bf = [up_bf(&f0), up_bf(&f1)];
    let mb_f32 = [upload_f32(ctx, &f0), upload_f32(ctx, &f1)];
    let mres: Vec<f32> = (0..mn).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    let mrb = upload_f32(ctx, &mres);
    let mwb = upload_bf16(ctx, &mk(mw, |i| 0.5 + (i % 13) as f32 * 0.06));
    let (mo, ms) = (alloc(mn * 2), alloc(mn * 4));
    let k_bf = [
        "tessera_arx_one_norm_bf16io_fp8",
        "tessera_arx_two_norm_bf16io_fp8",
    ]
    .map(|n| c(&mn_t, n));
    let k_f32 = ["tessera_arx_one_norm_fp8", "tessera_arx_two_norm_fp8"].map(|n| c(&mn_t, n));
    for (ks, ib, nflags, inplace) in [
        (&k_bf, &mb_bf, 0b10101u32, true),
        (&k_f32, &mb_f32, 0b110101u32, false),
    ] {
        let mut mixed_out = Vec::new();
        for (ti, k) in ks.iter().enumerate() {
            mo.iter().chain(&ms).for_each(|b| b.zero().unwrap());
            ctx.finish().unwrap();
            let out_b = if inplace && ti == 1 { ib } else { &mo };
            for r in 0..2usize {
                ctx.set_lane(1 + r as u8);
                let mut a = g.arenas[r].base_args();
                for b in [&ib[r], &mrb, &mwb, &out_b[r], &ms[r]] {
                    a.u64(b.device_ptr());
                }
                for u in [mr as u32, mw as u32, 1e-6f32.to_bits(), nflags] {
                    a.u32(u);
                }
                go(k, 4, a.u32(r as u32).u32(2).u32(1).u64(timeout));
            }
            ctx.set_lane(0);
            ctx.synchronize().unwrap();
            mixed_out.push((download_bf16(&out_b[0], mn), download_f32(&ms[0], mn)));
        }
        assert!(mixed_out[0].1[0].abs() > 0.1);
        for i in (0..mn).step_by(97) {
            let d_o = (bf16_to_f32(mixed_out[0].0[i]) - bf16_to_f32(mixed_out[1].0[i])).abs();
            assert!(d_o <= 0.16 && (mixed_out[0].1[i] - mixed_out[1].1[i]).abs() <= 0.08);
        }
    }
}
