//! Runtime FFI bindings for `libax_sys.so` and `libax_interpreter.so`.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::Error;
use tessera_dl::Library;

type Ptr = *mut c_void;
type CPtr = *const c_void;
type U32Fn = unsafe extern "C" fn(u32) -> c_int;
type OptCb = Option<unsafe extern "C" fn(u32, u32, u32, i32, Ptr)>;
type TaskFn = unsafe extern "C" fn(u32, *const AxNpuTask, *const AxNpuTaskAttr, *mut u32) -> c_int;
pub(super) type AxNpuStreamAttr = [u8; 2];
pub(super) type AxNpuStreamId = [u8; 4];
pub(super) type CmmMap = HashMap<u64, CmmBlock>;
#[repr(C)]
pub(super) struct AxNpuIoMeta(pub *const c_char, pub u64, pub u64, pub u32, pub [u8; 20]);
#[repr(C)]
pub(super) struct AxNpuIoInfo(pub *const AxNpuIoMeta, pub u32, pub u32, pub [u64; 10]);
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AxNpuIoBuf(pub u64, pub Ptr, pub u64);
unsafe impl Send for AxNpuIoBuf {}
unsafe impl Sync for AxNpuIoBuf {}
#[repr(C)]
pub(super) struct AxNpuTask(pub *const AxNpuIoBuf, pub u32, pub u32, pub OptCb, pub Ptr);
#[repr(C)]
pub(super) struct AxNpuTaskAttr(pub u32, pub u32, pub AxNpuStreamId, pub u32);
pub(super) type AllocFn =
    unsafe extern "C" fn(*mut u64, *mut Ptr, u64, u32, *const c_char) -> c_int;
pub(super) type CacheFn = unsafe extern "C" fn(u64, Ptr, u64) -> c_int;

pub(super) fn err(msg: impl Into<String>) -> Error {
    Error::Ax8860(msg.into())
}
pub(super) fn need(ok: bool, msg: &str) -> Result<(), Error> {
    ok.then_some(()).ok_or_else(|| err(msg))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CmmBlock(pub u64, pub usize, pub bool);

/// Resolve a base or interior CMM span with bounds checks.
pub(super) fn resolve_cmm(a: &CmmMap, vir: u64, sz: usize) -> Result<CmmBlock, Error> {
    for (&base, &CmmBlock(phy, avail, cached)) in a {
        let off = match vir.checked_sub(base).and_then(|o| usize::try_from(o).ok()) {
            Some(o) if o < avail => o,
            _ => continue,
        };
        let end = off.checked_add(sz).ok_or_else(|| err("CMM overflow"))?;
        need(end <= avail, "CMM span out of bounds")?;
        let p = phy.checked_add(off as u64).ok_or_else(|| err("CMM phys"))?;
        return Ok(CmmBlock(p, avail - off, cached));
    }
    Err(err(format!("unknown CMM span {vir:#x}+{sz}")))
}

pub(super) fn raw_alloc(api: &Api, sz: usize, cached: bool) -> Result<(u64, u64, usize), Error> {
    let f = match cached {
        true => api.alloc_cached.ok_or_else(|| err("MemAllocCached"))?,
        false => api.alloc,
    };
    let (size, mut phy, mut vir, tag) = (sz.max(64), 0u64, null_mut(), c"ax8860".as_ptr());
    check(
        unsafe { f(&mut phy, &mut vir, size as u64, 128, tag) },
        "MemAlloc",
    )?;
    need(!vir.is_null(), "MemAlloc returned null")?;
    Ok((vir as u64, phy, size))
}

/// Cache-line-aligned completion flag signaled by `libax_interpreter.so`.
#[repr(C, align(64))]
pub(super) struct CompletionToken(AtomicU32, AtomicI32);
impl CompletionToken {
    pub(super) const fn new() -> Self {
        Self(AtomicU32::new(0), AtomicI32::new(0))
    }
    pub(super) fn complete(&self, status: i32) {
        self.1.store(status, Ordering::Relaxed);
        self.0.store(1, Ordering::Release);
    }
    /// Waits for completion. Zero `timeout_ms` disables the timeout.
    pub(super) fn wait(&self, spin_us: u64, timeout_ms: u64) -> Result<(), Error> {
        let (t0, mut n) = (Instant::now(), 0u32);
        while self.0.load(Ordering::Acquire) == 0 {
            let y = spin_us == 0
                || (spin_us < u64::MAX
                    && (n & 63) == 0
                    && t0.elapsed().as_micros() as u64 >= spin_us);
            if y {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
            n = n.wrapping_add(1);
            let lim = timeout_ms > 0 && t0.elapsed().as_millis() as u64 >= timeout_ms;
            need((n & 4095) != 0 || !lim, "AX_NPU async task timed out")?;
        }
        check(self.1.load(Ordering::Relaxed), "AX_NPU task")
    }
}

pub(super) unsafe extern "C" fn on_task_finish(_: u32, _: u32, _: u32, st: i32, ud: Ptr) {
    if !ud.is_null() {
        unsafe { Arc::from_raw(ud.cast::<CompletionToken>()) }.complete(st);
    }
}

/// Function table loaded from `libax_sys.so` and `libax_interpreter.so`.
pub(super) struct Api {
    pub alloc: AllocFn,
    pub alloc_cached: Option<AllocFn>,
    pub free: unsafe extern "C" fn(u64, Ptr) -> c_int,
    pub flush: Option<CacheFn>,
    pub invalidate: Option<CacheFn>,
    pub create_handle: unsafe extern "C" fn(*mut u32, CPtr, u32, CPtr) -> c_int,
    pub destroy_handle: U32Fn,
    pub get_io_info: unsafe extern "C" fn(u32) -> *const AxNpuIoInfo,
    pub create_stream: unsafe extern "C" fn(*const AxNpuStreamAttr, *mut AxNpuStreamId) -> c_int,
    pub destroy_stream: unsafe extern "C" fn(*const AxNpuStreamId) -> c_int,
    pub create_task: TaskFn,
    pub cancel_task: U32Fn,
}
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    fn open() -> Result<Self, String> {
        let s = Library::open_global("/opt/lib/libax_sys.so")
            .or_else(|_| Library::open_global("libax_sys.so"))?;
        let names = [
            "/opt/lib/libax_interpreter.so".into(),
            "libax_interpreter.so".into(),
        ];
        let i = Library::open_first(&names)?;
        type VoidFn = unsafe extern "C" fn() -> c_int;
        type InitFn = unsafe extern "C" fn(CPtr) -> c_int;
        unsafe {
            let rc = s.function::<VoidFn>("AX_SYS_Init")?();
            (rc == 0)
                .then_some(())
                .ok_or_else(|| format!("AX_SYS_Init: {rc:#x}"))?;
            let irc = i.function::<InitFn>("AX_NPU_Init_with_attr")?(null());
            if irc != 0 {
                let _ = s.function::<VoidFn>("AX_SYS_Deinit").map(|f| f());
                return Err(format!("AX_NPU_Init_with_attr: {irc:#x}"));
            }
            Ok(Self {
                alloc: s.function("AX_SYS_MemAlloc")?,
                alloc_cached: s.function("AX_SYS_MemAllocCached").ok(),
                free: s.function("AX_SYS_MemFree")?,
                flush: s.function("AX_SYS_MflushCache").ok(),
                invalidate: s.function("AX_SYS_MinvalidateCache").ok(),
                create_handle: i.function("AX_NPU_Create_handle")?,
                destroy_handle: i.function("AX_NPU_Destroy_handle")?,
                get_io_info: i.function("AX_NPU_Get_io_info")?,
                create_stream: i.function("AX_NPU_Create_stream")?,
                destroy_stream: i.function("AX_NPU_Destroy_stream")?,
                create_task: i.function("AX_NPU_Create_task")?,
                cancel_task: i.function("AX_NPU_Cancel_task")?,
            })
        }
    }
}

pub(super) fn check(c: c_int, op: &str) -> Result<(), Error> {
    (c == 0)
        .then_some(())
        .ok_or_else(|| err(format!("{op}: {c:#x}")))
}

pub(super) fn api() -> Result<&'static Api, Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    crate::dl::once(&API, Api::open, |m| err(m))
}
