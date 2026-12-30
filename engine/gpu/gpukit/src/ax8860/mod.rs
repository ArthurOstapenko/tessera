//! AX8860P async NPU backend over `libax_sys.so` and `libax_interpreter.so`.

mod runtime;
#[cfg(test)]
mod runtime_test;

use crate::backend::Backend;
use crate::device::{Caches, Device};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::{Error, Limits, Platform, platform::Asked};
use runtime::{
    Api, AxNpuIoBuf, AxNpuStreamId, AxNpuTask, AxNpuTaskAttr, CmmBlock, CmmMap, CompletionToken,
    check, err, need, raw_alloc, resolve_cmm,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, copy, copy_nonoverlapping, null, null_mut, write_bytes};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
/// Hardware limits reported for one AX8860P Neutron v7 cluster.
pub(super) const LIMITS: Limits = Limits {
    lanes: 16,
    group_bytes: 0,
    group_threads: 1,
    ..Limits::assumed()
};
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
/// Tensor metadata reported by `AX_NPU_Get_io_info`.
#[derive(Clone, Debug)]
pub struct IoSpec {
    pub name: String,
    pub bytes: u64,
    pub shape: Vec<i32>,
}
type Dim = (u32, u32, u32);
type Specs = Vec<IoSpec>;
type Slot = Option<(bool, usize, u64)>;
type PtrPair = (Vec<u64>, Vec<u64>);
type ShapeMap = HashMap<String, Vec<i32>>;
struct ModelInner(Option<&'static Api>, u32, Specs, Specs, Vec<Slot>);
impl Drop for ModelInner {
    fn drop(&mut self) {
        if let Some(api) = self.0 {
            let _ = unsafe { (api.destroy_handle)(self.1) };
        }
    }
}

/// Compiled `.neu` kernel loaded on the AX8860P NPU.
#[derive(Clone)]
pub struct Kernel(Arc<ModelInner>);
impl Kernel {
    pub fn inputs(&self) -> &[IoSpec] {
        &self.0.2
    }
    pub fn outputs(&self) -> &[IoSpec] {
        &self.0.3
    }
}
type Pending = (Kernel, Vec<AxNpuIoBuf>, u32, Option<Arc<CompletionToken>>);
struct Queue(Option<AxNpuStreamId>, Vec<Pending>, u64, u64);
struct State {
    api: &'static Api,
    platform: Platform,
    allocs: Mutex<CmmMap>,
    zero: (u64, u64),
    queue: Mutex<Queue>,
    pending: AtomicUsize,
    drain_fails: AtomicU64,
}
impl State {
    fn drain(&self, close: bool) -> Result<(), Error> {
        if !close && self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut q = lock(&self.queue);
        let (tasks, mut first) = (std::mem::take(&mut q.1), None);
        self.pending.store(0, Ordering::Release);
        for t in &tasks {
            if let Some(tok) = &t.3
                && let Err(e) = tok.wait(q.2, q.3)
            {
                let _ = unsafe { (self.api.cancel_task)(t.2) };
                first = first.or(Some(e));
            }
        }
        if close && let Some(sid) = q.0.take() {
            let _ = unsafe { (self.api.destroy_stream)(&sid) };
        }
        if let Some(e) = first {
            self.drain_fails.fetch_add(1, Ordering::AcqRel);
            return Err(e);
        }
        Ok(())
    }
}
impl Drop for State {
    fn drop(&mut self) {
        let _ = self.drain(true);
        if self.zero.0 != 0 {
            let _ = unsafe { (self.api.free)(self.zero.1, self.zero.0 as *mut c_void) };
        }
    }
}

/// Handle to the AX8860P async NPU runtime and CMM allocator.
#[derive(Clone)]
pub struct Context(Arc<State>);
pub(super) type GraphStep = (Kernel, Vec<u64>, Vec<u64>);
/// Captured AX8860P kernel dispatches for pipelined async replay.
#[derive(Clone, Default)]
pub struct Graph(pub(super) Vec<GraphStep>);
thread_local! {
    static CAPTURING: RefCell<Option<Vec<GraphStep>>> = const { RefCell::new(None) };
}
struct CaptureGuard;
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURING.with(|c| c.borrow_mut().take());
    }
}
pub(super) fn push_captured(k: &Kernel, ins: &[u64], outs: &[u64]) -> bool {
    CAPTURING.with(|c| {
        c.borrow_mut().as_mut().is_some_and(|v| {
            v.push((k.clone(), ins.to_vec(), outs.to_vec()));
            true
        })
    })
}
pub(super) fn capture_graph<E: From<Error>>(f: impl FnOnce() -> Result<(), E>) -> Result<Graph, E> {
    need(CAPTURING.with(|c| c.borrow().is_none()), "capture active")?;
    CAPTURING.with(|c| *c.borrow_mut() = Some(Vec::new()));
    let _g = CaptureGuard;
    f()?;
    let v = CAPTURING
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    Ok(Graph(v))
}

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        need(ordinal == 0, "AX8860P ordinal unavailable")?;
        let api = runtime::api()?;
        let (zv, zp, _) = raw_alloc(api, 64, false)?;
        let (mut sid, aligned) = (AxNpuStreamId::default(), zp != 0 && (zp & 0x1f) == 0);
        let rc = if aligned {
            unsafe { (api.create_stream)(&[0, 0], &mut sid) }
        } else {
            -1
        };
        if rc != 0 {
            let _ = unsafe { (api.free)(zp, zv as *mut c_void) };
            return Err(err(format!("stream init: {rc:#x}")));
        }
        unsafe { write_bytes(zv as *mut u8, 0, 64) };
        Ok(Self(Arc::new(State {
            api,
            platform: Platform::new(Asked {
                backend: Backend::Ax8860.name(),
                arch: "neutron-v7".into(),
                name: "AX8860P".into(),
                driver: "ax_interpreter".into(),
                limits: LIMITS,
                units: 4,
                bandwidth: 0.0,
                integrated: true,
                memory: crate::platform::host_memory(),
            }),
            allocs: Mutex::default(),
            zero: (zv, zp),
            queue: Mutex::new(Queue(Some(sid), vec![], 200, 30_000)),
            pending: AtomicUsize::new(0),
            drain_fails: AtomicU64::new(0),
        })))
    }
    /// Tunes sync spin microseconds and timeout (`0` disables timeout).
    pub fn set_wait_tuning(&self, spin_us: u64, timeout_ms: u64) {
        let mut q = lock(&self.0.queue);
        (q.2, q.3) = (spin_us, timeout_ms);
    }
    fn alloc_cmm(&self, sz: usize, cached: bool) -> Result<u64, Error> {
        let (vir, phy, size) = raw_alloc(self.0.api, sz, cached)?;
        lock(&self.0.allocs).insert(vir, CmmBlock(phy, size, cached));
        Ok(vir)
    }
    /// Allocate cacheable CMM memory for fast CPU reads.
    pub fn alloc_cached(&self, size: usize) -> Result<u64, Error> {
        self.alloc_cmm(size, true)
    }
    fn cache_op(&self, vir: u64, sz: usize, flush: bool, only_cached: bool) -> Result<(), Error> {
        if sz == 0 {
            return Ok(());
        }
        let CmmBlock(phy, _, cached) = resolve_cmm(&lock(&self.0.allocs), vir, sz)?;
        if only_cached && !cached {
            return Ok(());
        }
        let (f, op) = match flush {
            true => (self.0.api.flush, "Mflush"),
            false => (self.0.api.invalidate, "Minval"),
        };
        let f = f.ok_or_else(|| err(format!("{op} unavailable")))?;
        check(unsafe { f(phy, vir as *mut c_void, sz as u64) }, op)
    }
    /// Flush dirty CPU cache lines to CMM.
    pub fn flush_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.cache_op(vir, size, true, false)
    }
    /// Invalidate CPU cache lines before reading CMM.
    pub fn invalidate_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.cache_op(vir, size, false, false)
    }
    /// Resolve a base or interior CMM span to `(phy_addr, available_bytes)`.
    pub fn resolve_span(&self, vir: u64, size: usize) -> Result<(u64, usize), Error> {
        let CmmBlock(phy, avail, _) = resolve_cmm(&lock(&self.0.allocs), vir, size)?;
        Ok((phy, avail))
    }
    /// Physical address of a buffer from `Device::alloc`.
    pub fn phys_addr(&self, vir: u64) -> Result<u64, Error> {
        Ok(self.resolve_span(vir, 0)?.0)
    }
    /// Load a raw `.neu` FlatBuffer directly into `libax_interpreter.so`.
    pub fn load_neu(&self, neu: &[u8]) -> Result<Kernel, Error> {
        self.load_neu_shaped(neu, None)
    }
    /// Load an `.axmodel` container by extracting its `.neu` payload.
    pub fn load_axmodel(&self, bytes: &[u8]) -> Result<Kernel, Error> {
        need(!bytes.is_empty(), "axmodel payload empty")?;
        let s = ax_tinyc::axmodel::find_dot_neu_span(bytes).map_err(err)?;
        self.load_neu(&bytes[s.offset..s.offset + s.len])
    }
    fn load_neu_shaped(&self, neu: &[u8], shapes: Option<&ShapeMap>) -> Result<Kernel, Error> {
        need(!neu.is_empty(), "neu payload empty")?;
        let (api, mut h) = (self.0.api, 0u32);
        let len = u32::try_from(neu.len()).map_err(|_| err("neu > u32"))?;
        let rc = unsafe { (api.create_handle)(&mut h, neu.as_ptr().cast(), len, null()) };
        check(rc, "Create_handle")?;
        let mut model = ModelInner(Some(api), h, vec![], vec![], vec![]);
        let ip = unsafe { (api.get_io_info)(h) };
        need(!ip.is_null(), "Get_io_info null")?;
        let (mp, n) = unsafe { ((*ip).0, (*ip).1 as usize) };
        need(n == 0 || !mp.is_null(), "Get_io_info null meta")?;
        let metas = if n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(mp, n) }
        };
        for m in metas {
            let name: String = match m.0.is_null() {
                true => String::new(),
                false => unsafe { CStr::from_ptr(m.0) }.to_string_lossy().into(),
            };
            if m.3 == 0 && name.ends_with("_offset") && m.1 == 4 {
                model.4.push(None);
                continue;
            }
            let (is_in, dst) = (m.3 == 0, if m.3 == 0 { &mut model.2 } else { &mut model.3 });
            let sh = shapes
                .and_then(|s| s.get(&name).cloned())
                .unwrap_or_default();
            model.4.push(Some((is_in, dst.len(), m.1)));
            dst.push(IoSpec {
                name,
                bytes: m.1,
                shape: sh,
            });
        }
        Ok(Kernel(Arc::new(model)))
    }
    fn resolve_io(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<Vec<AxNpuIoBuf>, Error> {
        let m = &k.0;
        let ok = ins.len() == m.2.len() && outs.len() == m.3.len();
        need(ok, "io count mismatch")?;
        let (allocs, (zv, zp)) = (lock(&self.0.allocs), self.0.zero);
        let mut bufs = Vec::with_capacity(m.4.len());
        for &slot in &m.4 {
            let Some((is_in, idx, min_b)) = slot else {
                bufs.push(AxNpuIoBuf(zp, zv as *mut c_void, 64));
                continue;
            };
            let req = usize::try_from(min_b).map_err(|_| err("io size overflow"))?;
            let vir = if is_in { ins[idx] } else { outs[idx] };
            let CmmBlock(phy, avail, _) = resolve_cmm(&allocs, vir, req)?;
            need(phy != 0 && (phy & 0x1f) == 0, "unaligned io phy addr")?;
            bufs.push(AxNpuIoBuf(phy, vir as *mut c_void, avail as u64));
        }
        Ok(bufs)
    }
    fn submit_batch(&self, steps: Vec<(Kernel, Vec<AxNpuIoBuf>)>) -> Result<(), Error> {
        if steps.is_empty() {
            return Ok(());
        }
        let (mut q, last) = (lock(&self.0.queue), steps.len() - 1);
        let attr = AxNpuTaskAttr(0, 0, q.0.ok_or_else(|| err("stream closed"))?, 0);
        for (i, (k, bufs)) in steps.into_iter().enumerate() {
            let tok = (i == last).then(|| Arc::new(CompletionToken::new()));
            let cb = tok.as_ref().map(|_| runtime::on_task_finish as _);
            let ud = tok
                .as_ref()
                .map_or(null_mut(), |t| Arc::into_raw(t.clone()) as *mut c_void);
            let (desc, mut tid) = (AxNpuTask(bufs.as_ptr(), bufs.len() as u32, 0, cb, ud), 0u32);
            let rc = unsafe { (self.0.api.create_task)(k.0.1, &desc, &attr, &mut tid) };
            if rc != 0 {
                if !ud.is_null() {
                    unsafe { drop(Arc::from_raw(ud.cast::<CompletionToken>())) };
                }
                return Err(err(format!("Create_task: {rc:#x}")));
            }
            q.1.push((k, bufs, tid, tok));
            self.0.pending.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }
    /// Asynchronously enqueues `kernel` on the default NPU stream.
    pub fn enqueue(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        let bufs = self.resolve_io(k, ins, outs)?;
        if !push_captured(k, ins, outs) {
            self.submit_batch(vec![(k.clone(), bufs)])?;
        }
        Ok(())
    }
    /// Enqueues `kernel` and waits until completion.
    pub fn run_sync(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        self.enqueue(k, ins, outs)?;
        if !self.capturing() {
            self.0.drain(false)?;
        }
        Ok(())
    }
    fn host_write(&self, ptr: u64, n: usize, f: impl FnOnce(*mut u8)) -> Result<(), Error> {
        if n > 0 {
            self.0.drain(false)?;
            self.resolve_span(ptr, n)?;
            f(ptr as *mut u8);
            self.cache_op(ptr, n, true, true)?;
        }
        Ok(())
    }
}

/// The process-wide context, opened on first use.
pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
}
/// Split pointer arguments in `args` into `(inputs, outputs)`.
pub(crate) fn split_launch_ptrs(a: &KernelArgs, ni: usize, no: usize) -> Result<PtrPair, Error> {
    let mut ptrs = Vec::with_capacity(ni + no);
    for arg in a.bound() {
        if let Bound::Pointer(p) = arg {
            ptrs.push(p);
        }
    }
    need(ptrs.len() == ni + no, "launch pointer count mismatch")?;
    let outs = ptrs.split_off(ni);
    Ok((ptrs, outs))
}
impl Launch for Context {
    type Kernel = Kernel;
    fn launch(&self, k: &Kernel, _: Dim, _: Dim, _: u32, a: &mut KernelArgs) -> Result<(), Error> {
        let (ins, outs) = split_launch_ptrs(a, k.inputs().len(), k.outputs().len())?;
        self.enqueue(k, &ins, &outs)
    }
}
impl Device for Context {
    crate::device_platform_methods!(
        Backend::Ax8860,
        Error::Ax8860,
        Self::new(crate::device::ordinal())
    );
    fn alloc(&self, size: usize) -> Result<u64, Error> {
        self.alloc_cmm(size, false)
    }
    fn free(&self, ptr: u64) {
        let _ = self.0.drain(false);
        if let Some(CmmBlock(phy, _, _)) = lock(&self.0.allocs).remove(&ptr) {
            let _ = unsafe { (self.0.api.free)(phy, ptr as *mut c_void) };
        }
    }
    fn mapped(&self, ptr: u64, size: usize) -> Option<NonNull<u8>> {
        self.resolve_span(ptr, size).ok()?;
        NonNull::new(ptr as *mut u8)
    }
    fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), Error> {
        self.host_write(ptr, b.len(), |d| unsafe {
            copy_nonoverlapping(b.as_ptr(), d, b.len())
        })
    }
    fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), Error> {
        if !b.is_empty() {
            self.0.drain(false)?;
            self.cache_op(ptr, b.len(), false, true)?;
            unsafe { copy_nonoverlapping(ptr as *const u8, b.as_mut_ptr(), b.len()) };
        }
        Ok(())
    }
    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        self.host_write(ptr, size, |d| unsafe { write_bytes(d, 0, size) })
    }
    fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), Error> {
        if n > 0 && dst != src {
            self.0.drain(false)?;
            self.cache_op(src, n, false, true)?;
            self.host_write(dst, n, |d| unsafe { copy(src as *const u8, d, n) })?;
        }
        Ok(())
    }
    fn compile(&self, source: &str, _entry: &str) -> Result<Self::Kernel, Error> {
        let m = ax_tinyc::asm::parse(source).map_err(err)?;
        let c = ax_tinyc::asm::write_axmodel(&m).map_err(err)?;
        let s = ax_tinyc::axmodel::find_dot_neu_span(&c).map_err(err)?;
        let mut shapes = ShapeMap::new();
        for a in m.inputs.iter().chain(&m.outputs) {
            shapes.insert(a.name.clone(), a.shape.iter().map(|&d| d as i32).collect());
        }
        self.load_neu_shaped(&c[s.offset..s.offset + s.len], Some(&shapes))
    }
    fn finish(&self) -> Result<Option<f64>, Error> {
        self.0.drain(false).map(|()| None)
    }
    fn drain_failures(&self) -> u64 {
        self.0.drain_fails.load(Ordering::Acquire)
    }
    fn close(&self) -> Result<(), Error> {
        self.0.drain(true)
    }
    fn graphs(&self) -> bool {
        true
    }
    fn capturing(&self) -> bool {
        CAPTURING.with(|c| c.borrow().is_some())
    }
    fn capture<E: From<Error>>(&self, f: impl FnOnce() -> Result<(), E>) -> Result<Self::Graph, E> {
        capture_graph(f)
    }
    fn replay(&self, graph: &Self::Graph) -> Result<(), Error> {
        let mut steps = Vec::with_capacity(graph.0.len());
        for (k, ins, outs) in &graph.0 {
            steps.push((k.clone(), self.resolve_io(k, ins, outs)?));
        }
        self.submit_batch(steps)
    }
}
