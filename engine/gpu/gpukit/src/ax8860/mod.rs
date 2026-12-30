//! AX8860P NPU backend. `libax_sys.so` and `libax_engine.so` load at runtime.

mod runtime;
#[cfg(test)]
mod runtime_test;

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::backend::Backend;
use crate::device::{Caches, Device};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::{Error, Limits, Platform, platform::Asked};
use runtime::{Api, AxEngineIo, AxEngineIoBuffer, check};

/// Hardware limits reported for one AX8860P Neutron v7 cluster.
pub(super) const LIMITS: Limits = Limits {
    lanes: 16,
    group_bytes: 0,
    group_threads: 1,
    ..Limits::assumed()
};

fn err(msg: impl Into<String>) -> Error {
    Error::Ax8860(msg.into())
}

/// Blocks SIGTERM, SIGINT, and SIGHUP during `AX_ENGINE_RunSync`.
struct SignalGuard(#[cfg(target_os = "linux")] libc::sigset_t);
impl Drop for SignalGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, &self.0, null_mut());
        }
    }
}
fn enter_guard() -> SignalGuard {
    #[cfg(target_os = "linux")]
    unsafe {
        let (mut set, mut old) = (std::mem::zeroed(), std::mem::zeroed());
        libc::sigemptyset(&mut set);
        for s in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::sigaddset(&mut set, s);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        SignalGuard(old)
    }
    #[cfg(not(target_os = "linux"))]
    SignalGuard()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CmmBlock(pub u64, pub usize, pub bool);

/// Resolve a base or interior CMM span with bounds checks.
fn resolve_cmm(a: &HashMap<u64, CmmBlock>, vir: u64, size: usize) -> Result<CmmBlock, Error> {
    for (&base, &CmmBlock(phy, avail, cached)) in a {
        let off = match vir.checked_sub(base).and_then(|o| usize::try_from(o).ok()) {
            Some(o) if o < avail => o,
            _ => continue,
        };
        let end = off.checked_add(size).ok_or_else(|| err("CMM overflow"))?;
        if end > avail {
            return Err(err(format!("CMM OOB: {vir:#x}+{size} > {avail}")));
        }
        let p = phy.checked_add(off as u64).ok_or_else(|| err("CMM phys"))?;
        return Ok(CmmBlock(p, avail - off, cached));
    }
    Err(err(format!("unknown CMM span {vir:#x}+{size}")))
}

struct State {
    api: &'static Api,
    platform: Platform,
    allocs: Mutex<HashMap<u64, CmmBlock>>,
}

/// A handle to the AX8860P NPU runtime and CMM allocator.
#[derive(Clone)]
pub struct Context(Arc<State>);

/// A compiled `.axmodel` graph loaded on the AX8860P NPU.
#[derive(Clone)]
pub struct Kernel(Arc<ModelInner>);

pub(super) type GraphStep = (Kernel, Vec<u64>, Vec<u64>);

/// Captured sequence of AX8860P kernel dispatches for deterministic replay.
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
        c.borrow_mut().as_mut().is_some_and(|s| {
            s.push((k.clone(), ins.to_vec(), outs.to_vec()));
            true
        })
    })
}

pub(super) fn capture_graph<E: From<Error>>(f: impl FnOnce() -> Result<(), E>) -> Result<Graph, E> {
    if CAPTURING.with(|c| c.borrow().is_some()) {
        return Err(err("graph capture already active").into());
    }
    CAPTURING.with(|c| *c.borrow_mut() = Some(Vec::new()));
    let _guard = CaptureGuard;
    f()?;
    let steps = CAPTURING
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    Ok(Graph(steps))
}

/// Tensor metadata reported by `AX_ENGINE_GetIOInfo`.
#[derive(Clone, Debug)]
pub struct IoSpec {
    pub name: String,
    pub bytes: u64,
    pub shape: Vec<i32>,
}

struct ModelInner {
    api: Option<&'static Api>,
    handle: *mut c_void,
    inputs: Vec<IoSpec>,
    outputs: Vec<IoSpec>,
}

unsafe impl Send for ModelInner {}
unsafe impl Sync for ModelInner {}

impl Drop for ModelInner {
    fn drop(&mut self) {
        if let Some(api) = self.api.filter(|_| !self.handle.is_null()) {
            let _ = unsafe { (api.destroy_handle)(self.handle) };
        }
    }
}

impl Kernel {
    pub fn inputs(&self) -> &[IoSpec] {
        &self.0.inputs
    }

    pub fn outputs(&self) -> &[IoSpec] {
        &self.0.outputs
    }
}

fn read_io_specs(ptr: *mut runtime::AxEngineIoMeta, count: u32) -> Result<Vec<IoSpec>, Error> {
    if count > 0 && ptr.is_null() {
        return Err(err("AX_ENGINE_GetIOInfo null IO metadata"));
    }
    let mut specs = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let m = unsafe { &*ptr.add(i) };
        if m.n_shape_size > 0 && m.p_shape.is_null() {
            return Err(err(format!("IO tensor[{i}] null shape")));
        }
        let shape = match m.n_shape_size {
            0 => vec![],
            n => unsafe { std::slice::from_raw_parts(m.p_shape, n as usize) }.to_vec(),
        };
        let name = if m.p_name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(m.p_name) }.to_string_lossy().into()
        };
        specs.push(IoSpec {
            name,
            bytes: m.n_size,
            shape,
        });
    }
    Ok(specs)
}

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        if ordinal != 0 {
            return Err(err(format!("AX8860P ordinal {ordinal} unavailable")));
        }
        let api = runtime::api()?;
        let asked = Asked {
            backend: Backend::Ax8860.name(),
            arch: "neutron-v7".into(),
            name: "AX8860P".into(),
            driver: api.version.clone(),
            limits: LIMITS,
            units: 4,
            bandwidth: 0.0,
            integrated: true,
            memory: crate::platform::host_memory(),
        };
        Ok(Self(Arc::new(State {
            api,
            platform: Platform::new(asked),
            allocs: Mutex::default(),
        })))
    }

    fn allocs(&self) -> MutexGuard<'_, HashMap<u64, CmmBlock>> {
        self.0.allocs.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn alloc_cmm(&self, sz: usize, cached: bool) -> Result<u64, Error> {
        let (f, op) = if cached {
            let Some(f) = self.0.api.mem_alloc_cached else {
                return Err(err("AX_SYS_MemAllocCached missing"));
            };
            (f, "AX_SYS_MemAllocCached")
        } else {
            (self.0.api.mem_alloc, "AX_SYS_MemAlloc")
        };
        let (size, mut phy, mut vir) = (sz.max(64), 0u64, null_mut());
        let rc = unsafe {
            f(
                &mut phy,
                &mut vir,
                size as u64,
                128,
                c"tessera_ax8860".as_ptr(),
            )
        };
        check(rc, op)?;
        if vir.is_null() {
            return Err(err(format!("{op} returned null")));
        }
        let addr = vir as u64;
        self.allocs().insert(addr, CmmBlock(phy, size, cached));
        Ok(addr)
    }

    /// Allocate cacheable CMM memory for fast CPU reads.
    pub fn alloc_cached(&self, size: usize) -> Result<u64, Error> {
        self.alloc_cmm(size, true)
    }

    fn cache_op(&self, vir: u64, size: usize, flush: bool, only_cached: bool) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let CmmBlock(phy, _, cached) = resolve_cmm(&self.allocs(), vir, size)?;
        if only_cached && !cached {
            return Ok(());
        }
        let (func, op) = match flush {
            true => (self.0.api.mflush_cache, "AX_SYS_MflushCache"),
            false => (self.0.api.minvalidate_cache, "AX_SYS_MinvalidateCache"),
        };
        let f = func.ok_or_else(|| err(format!("{op} symbol unavailable")))?;
        check(unsafe { f(phy, vir as *mut c_void, size as u64) }, op)
    }

    /// Flush dirty CPU cache lines to CMM.
    pub fn flush_cache(&self, vir_ptr: u64, size: usize) -> Result<(), Error> {
        self.cache_op(vir_ptr, size, true, false)
    }

    /// Invalidate CPU cache lines before reading CMM.
    pub fn invalidate_cache(&self, vir_ptr: u64, size: usize) -> Result<(), Error> {
        self.cache_op(vir_ptr, size, false, false)
    }

    /// Resolve a base or interior CMM span to `(phy_addr, available_bytes)`.
    pub fn resolve_span(&self, vir_ptr: u64, size: usize) -> Result<(u64, usize), Error> {
        let CmmBlock(phy, avail, _) = resolve_cmm(&self.allocs(), vir_ptr, size)?;
        Ok((phy, avail))
    }

    /// Physical address of a buffer from `Device::alloc`.
    pub fn phys_addr(&self, vir_ptr: u64) -> Result<u64, Error> {
        Ok(self.resolve_span(vir_ptr, 0)?.0)
    }

    /// Load a compiled `.axmodel` binary into the NPU engine.
    pub fn load_axmodel(&self, bytes: &[u8]) -> Result<Kernel, Error> {
        if bytes.is_empty() {
            return Err(err("axmodel payload is empty"));
        }
        let api = self.0.api;
        let sz = u32::try_from(bytes.len()).map_err(|_| err("axmodel > u32"))?;
        let (mut handle, mut info_ptr) = (null_mut(), null_mut());
        let rc = unsafe { (api.create_handle)(&mut handle, bytes.as_ptr().cast(), sz) };
        check(rc, "CreateHandle")?;
        if handle.is_null() {
            return Err(err("AX_ENGINE_CreateHandle null handle"));
        }
        let mut model = ModelInner {
            api: Some(api),
            handle,
            inputs: vec![],
            outputs: vec![],
        };
        check(unsafe { (api.create_context)(handle) }, "CreateContext")?;
        check(
            unsafe { (api.get_io_info)(handle, &mut info_ptr) },
            "GetIOInfo",
        )?;
        if info_ptr.is_null() {
            return Err(err("AX_ENGINE_GetIOInfo null pointer"));
        }
        let info = unsafe { &*info_ptr };
        model.inputs = read_io_specs(info.p_inputs, info.n_input_size)?;
        model.outputs = read_io_specs(info.p_outputs, info.n_output_size)?;
        Ok(Kernel(Arc::new(model)))
    }

    fn resolve_io(
        &self,
        ptrs: &[u64],
        specs: &[IoSpec],
        k: &str,
    ) -> Result<Vec<AxEngineIoBuffer>, Error> {
        if ptrs.len() != specs.len() {
            return Err(err(format!("{k}: {} != {}", ptrs.len(), specs.len())));
        }
        let mut bufs = Vec::with_capacity(ptrs.len());
        for (i, (&vir, spec)) in ptrs.iter().zip(specs).enumerate() {
            let need = usize::try_from(spec.bytes).map_err(|_| err(format!("{k}[{i}]")))?;
            let (phy, avail) = self.resolve_span(vir, need)?;
            let mut b: AxEngineIoBuffer = unsafe { std::mem::zeroed() };
            (b.phy_addr, b.p_vir_addr, b.n_size) = (phy, vir as *mut c_void, avail as u64);
            bufs.push(b);
        }
        Ok(bufs)
    }

    /// Execute a loaded `.axmodel` synchronously using CMM virtual addresses.
    pub fn run_sync(&self, kernel: &Kernel, inputs: &[u64], outputs: &[u64]) -> Result<(), Error> {
        let model = &kernel.0;
        let mut in_bufs = self.resolve_io(inputs, &model.inputs, "input")?;
        let mut out_bufs = self.resolve_io(outputs, &model.outputs, "output")?;
        if push_captured(kernel, inputs, outputs) {
            return Ok(());
        }
        let api = model.api.ok_or_else(|| err("kernel missing handle"))?;
        let mut io: AxEngineIo = unsafe { std::mem::zeroed() };
        (io.p_inputs, io.n_input_size) = (in_bufs.as_mut_ptr(), in_bufs.len() as u32);
        (io.p_outputs, io.n_output_size) = (out_bufs.as_mut_ptr(), out_bufs.len() as u32);
        let _sig = enter_guard();
        check(unsafe { (api.run_sync)(model.handle, &mut io) }, "RunSync")
    }
}

/// The process-wide context, opened on first use.
pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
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
        if let Some(CmmBlock(phy, _, _)) = self.allocs().remove(&ptr) {
            let _ = unsafe { (self.0.api.mem_free)(phy, ptr as *mut c_void) };
        }
    }

    fn mapped(&self, ptr: u64, size: usize) -> Option<NonNull<u8>> {
        self.resolve_span(ptr, size).ok()?;
        NonNull::new(ptr as *mut u8)
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        if !bytes.is_empty() {
            self.resolve_span(ptr, bytes.len())?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len()) };
            self.cache_op(ptr, bytes.len(), true, true)?;
        }
        Ok(())
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        if !bytes.is_empty() {
            self.cache_op(ptr, bytes.len(), false, true)?;
            let dst = bytes.as_mut_ptr();
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, dst, bytes.len()) };
        }
        Ok(())
    }

    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        if size > 0 {
            self.resolve_span(ptr, size)?;
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, size) };
            self.cache_op(ptr, size, true, true)?;
        }
        Ok(())
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if size > 0 && dst != src {
            self.cache_op(src, size, false, true)?;
            self.resolve_span(dst, size)?;
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, size) };
            self.cache_op(dst, size, true, true)?;
        }
        Ok(())
    }

    fn compile(&self, source: &str, _entry: &str) -> Result<Self::Kernel, Error> {
        let m = ax_tinyc::asm::parse(source).map_err(err)?;
        self.load_axmodel(&ax_tinyc::asm::write_axmodel(&m).map_err(err)?)
    }

    fn finish(&self) -> Result<Option<f64>, Error> {
        Ok(None)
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
        for (k, ins, outs) in &graph.0 {
            self.run_sync(k, ins, outs)?;
        }
        Ok(())
    }
}

/// Split pointer arguments in `args` into `(inputs, outputs)`.
pub(crate) fn split_launch_ptrs(
    args: &KernelArgs,
    n_in: usize,
    n_out: usize,
) -> Result<(Vec<u64>, Vec<u64>), Error> {
    let mut ptrs = Vec::with_capacity(n_in + n_out);
    for arg in args.bound() {
        if let Bound::Pointer(p) = arg {
            ptrs.push(p);
        }
    }
    let want = n_in + n_out;
    if ptrs.len() != want {
        return Err(err(format!("launch pointers: {} != {want}", ptrs.len())));
    }
    let outputs = ptrs.split_off(n_in);
    Ok((ptrs, outputs))
}

impl Launch for Context {
    type Kernel = Kernel;

    fn launch(
        &self,
        k: &Self::Kernel,
        _g: (u32, u32, u32),
        _b: (u32, u32, u32),
        _s: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        let (inputs, outputs) = split_launch_ptrs(args, k.inputs().len(), k.outputs().len())?;
        self.run_sync(k, &inputs, &outputs)
    }
}
