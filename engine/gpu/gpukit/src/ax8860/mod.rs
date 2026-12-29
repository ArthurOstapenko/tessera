//! AX8860P NPU backend. `libax_sys.so` and `libax_engine.so` load at runtime.

mod runtime;
#[cfg(test)]
mod runtime_test;

use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, Mutex, OnceLock};

use crate::device::{Caches, Device};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::platform::Asked;
use crate::{Error, Limits, Platform, backend::Backend};
use runtime::{Api, AxEngineIo, AxEngineIoBuffer, AxEngineIoInfo, check};

const CMM_ALIGN: u32 = 128;
const CMM_TAG: &[u8] = b"tessera_ax8860\0";

/// Blocks SIGTERM, SIGINT, and SIGHUP during `AX_ENGINE_RunSync`.
#[cfg(target_os = "linux")]
struct RunSyncSignalGuard {
    old: libc::sigset_t,
}

#[cfg(target_os = "linux")]
impl RunSyncSignalGuard {
    fn enter() -> Self {
        let mut set: libc::sigset_t = unsafe { std::mem::zeroed() };
        let mut old: libc::sigset_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, libc::SIGTERM);
            libc::sigaddset(&mut set, libc::SIGINT);
            libc::sigaddset(&mut set, libc::SIGHUP);
            libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        }
        Self { old }
    }
}

#[cfg(target_os = "linux")]
impl Drop for RunSyncSignalGuard {
    fn drop(&mut self) {
        unsafe {
            libc::pthread_sigmask(libc::SIG_SETMASK, &self.old, null_mut());
        }
    }
}

#[cfg(not(target_os = "linux"))]
struct RunSyncSignalGuard;

#[cfg(not(target_os = "linux"))]
impl RunSyncSignalGuard {
    fn enter() -> Self {
        Self
    }
}

struct CmmBlock {
    phy_addr: u64,
    size: usize,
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

/// Placeholder graph type until multi-model capture is implemented.
pub struct Graph;

/// Tensor metadata reported by `AX_ENGINE_GetIOInfo`.
#[derive(Clone, Debug)]
pub struct IoSpec {
    pub name: String,
    pub bytes: u64,
    pub shape: Vec<i32>,
}

struct ModelInner {
    api: &'static Api,
    handle: *mut c_void,
    inputs: Vec<IoSpec>,
    outputs: Vec<IoSpec>,
}

unsafe impl Send for ModelInner {}
unsafe impl Sync for ModelInner {}

impl Drop for ModelInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.api.destroy_handle)(self.handle) };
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

fn read_io_specs(ptr: *mut runtime::AxEngineIoMeta, count: u32) -> Vec<IoSpec> {
    let mut specs = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let meta = unsafe { &*ptr.add(i) };
        let shape = if !meta.p_shape.is_null() && meta.n_shape_size > 0 {
            unsafe { std::slice::from_raw_parts(meta.p_shape, meta.n_shape_size as usize) }.to_vec()
        } else {
            Vec::new()
        };
        let name = if !meta.p_name.is_null() {
            unsafe { std::ffi::CStr::from_ptr(meta.p_name) }
                .to_string_lossy()
                .into_owned()
        } else {
            String::new()
        };
        specs.push(IoSpec {
            name,
            bytes: meta.n_size,
            shape,
        });
    }
    specs
}

fn build_platform(api: &Api) -> Platform {
    let memory = crate::platform::host_memory();
    Platform::new(Asked {
        backend: Backend::Ax8860.name(),
        arch: "neutron-v7".to_string(),
        name: "AX8860P".to_string(),
        driver: api.version.clone(),
        limits: Limits {
            lanes: 16,
            group_bytes: 0,
            group_threads: 1,
            compiler: true,
            msl_bfloat: true,
            tensor_ops: true,
            ..Limits::assumed()
        },
        units: 4,
        bandwidth: 0.0,
        integrated: true,
        memory,
    })
}

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        if ordinal != 0 {
            return Err(Error::Ax8860(format!(
                "AX8860P device ordinal {ordinal} is unavailable (single NPU device)"
            )));
        }
        let api = runtime::api()?;
        Ok(Self(Arc::new(State {
            platform: build_platform(api),
            api,
            allocs: Mutex::new(HashMap::new()),
        })))
    }

    /// Allocate cacheable CMM memory for fast CPU reads.
    fn alloc_with(&self, size: usize, f: runtime::MemAllocFn, op: &str) -> Result<u64, Error> {
        let sz = size.max(64);
        let (mut phy, mut vir) = (0u64, null_mut());
        let tag = CMM_TAG.as_ptr() as *const c_char;
        check(
            unsafe { f(&mut phy, &mut vir, sz as u64, CMM_ALIGN, tag) },
            op,
        )?;
        if vir.is_null() {
            return Err(Error::Ax8860(format!("{op} returned null virtual address")));
        }
        let addr = vir as u64;
        self.0
            .allocs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                addr,
                CmmBlock {
                    phy_addr: phy,
                    size: sz,
                },
            );
        Ok(addr)
    }

    pub fn alloc_cached(&self, size: usize) -> Result<u64, Error> {
        let f =
            self.0.api.mem_alloc_cached.ok_or_else(|| {
                Error::Ax8860("AX_SYS_MemAllocCached symbol unavailable".to_string())
            })?;
        self.alloc_with(size, f, "AX_SYS_MemAllocCached")
    }

    fn cache_op(
        &self,
        f: Option<unsafe extern "C" fn(u64, *mut c_void, u64) -> i32>,
        name: &str,
        vir_ptr: u64,
        size: usize,
    ) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let f = f.ok_or_else(|| Error::Ax8860(format!("{name} symbol unavailable")))?;
        let (phy, _) = self.resolve_span(vir_ptr, size)?;
        check(unsafe { f(phy, vir_ptr as *mut c_void, size as u64) }, name)
    }

    /// Flush dirty CPU cache lines to CMM.
    pub fn flush_cache(&self, vir_ptr: u64, size: usize) -> Result<(), Error> {
        self.cache_op(self.0.api.mflush_cache, "AX_SYS_MflushCache", vir_ptr, size)
    }

    /// Invalidate CPU cache lines before reading CMM.
    pub fn invalidate_cache(&self, vir_ptr: u64, size: usize) -> Result<(), Error> {
        self.cache_op(
            self.0.api.minvalidate_cache,
            "AX_SYS_MinvalidateCache",
            vir_ptr,
            size,
        )
    }

    /// Resolves a base or interior CMM span to `(phy_addr, available_bytes)`.
    pub fn resolve_span(&self, vir_ptr: u64, size: usize) -> Result<(u64, usize), Error> {
        let allocs = self.0.allocs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = allocs.get(&vir_ptr) {
            if size <= b.size {
                return Ok((b.phy_addr, b.size));
            }
            return Err(Error::Ax8860(format!(
                "CMM span out of bounds: {vir_ptr:#x}+{size} > {}",
                b.size
            )));
        }
        for (&base, b) in allocs.iter() {
            if vir_ptr >= base
                && let Some(off) = vir_ptr.checked_sub(base)
                && let Some(end) = (off as usize).checked_add(size)
                && end <= b.size
            {
                return Ok((b.phy_addr + off, b.size - off as usize));
            }
        }
        Err(Error::Ax8860(format!(
            "unknown CMM span {vir_ptr:#x}+{size}"
        )))
    }

    /// Physical address of a buffer from `Device::alloc`.
    pub fn phys_addr(&self, vir_ptr: u64) -> Result<u64, Error> {
        let (phy, _) = self.resolve_span(vir_ptr, 0)?;
        Ok(phy)
    }

    /// Load a compiled `.axmodel` binary into the NPU engine.
    pub fn load_axmodel(&self, bytes: &[u8]) -> Result<Kernel, Error> {
        let size = u32::try_from(bytes.len())
            .map_err(|_| Error::Ax8860("axmodel exceeds u32 API size limit".to_string()))?;
        let mut handle: *mut c_void = null_mut();
        check(
            unsafe { (self.0.api.create_handle)(&mut handle, bytes.as_ptr().cast(), size) },
            "AX_ENGINE_CreateHandle",
        )?;
        if handle.is_null() {
            return Err(Error::Ax8860(
                "AX_ENGINE_CreateHandle returned null handle".to_string(),
            ));
        }
        let mut model = ModelInner {
            api: self.0.api,
            handle,
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        check(
            unsafe { (self.0.api.create_context)(model.handle) },
            "AX_ENGINE_CreateContext",
        )?;
        let mut info_ptr: *mut AxEngineIoInfo = null_mut();
        check(
            unsafe { (self.0.api.get_io_info)(model.handle, &mut info_ptr) },
            "AX_ENGINE_GetIOInfo",
        )?;
        if info_ptr.is_null() {
            return Err(Error::Ax8860(
                "AX_ENGINE_GetIOInfo returned null pointer".to_string(),
            ));
        }
        let info = unsafe { &*info_ptr };
        model.inputs = read_io_specs(info.p_inputs, info.n_input_size);
        model.outputs = read_io_specs(info.p_outputs, info.n_output_size);
        Ok(Kernel(Arc::new(model)))
    }

    /// Execute a loaded `.axmodel` synchronously using CMM buffer virtual addresses.
    pub fn run_sync(&self, kernel: &Kernel, inputs: &[u64], outputs: &[u64]) -> Result<(), Error> {
        let model = &kernel.0;
        let check_len = |kind: &str, got: usize, want: usize| -> Result<(), Error> {
            (got == want).then_some(()).ok_or_else(|| {
                Error::Ax8860(format!("{kind} count mismatch: got {got}, expected {want}"))
            })
        };
        check_len("input", inputs.len(), model.inputs.len())?;
        check_len("output", outputs.len(), model.outputs.len())?;
        let make_bufs = |ptrs: &[u64], specs: &[IoSpec]| -> Result<Vec<AxEngineIoBuffer>, Error> {
            let mut bufs = Vec::with_capacity(ptrs.len());
            for (&vir, spec) in ptrs.iter().zip(specs) {
                let (phy, avail) = self.resolve_span(vir, spec.bytes as usize)?;
                bufs.push(AxEngineIoBuffer {
                    phy_addr: phy,
                    p_vir_addr: vir as *mut c_void,
                    n_size: avail as u64,
                    ..Default::default()
                });
            }
            Ok(bufs)
        };
        let mut in_bufs = make_bufs(inputs, &model.inputs)?;
        let mut out_bufs = make_bufs(outputs, &model.outputs)?;

        let mut io = AxEngineIo {
            p_inputs: in_bufs.as_mut_ptr(),
            n_input_size: in_bufs.len() as u32,
            p_outputs: out_bufs.as_mut_ptr(),
            n_output_size: out_bufs.len() as u32,
            n_batch_size: 0,
            p_io_setting: null_mut(),
            u64_reserved: [0; 11],
        };
        let _sig_guard = RunSyncSignalGuard::enter();
        check(
            unsafe { (model.api.run_sync)(model.handle, &mut io) },
            "AX_ENGINE_RunSync",
        )
    }
}

/// Process-wide cached context, opened lazily on first call.
pub fn cached_context() -> Result<Context, Error> {
    static CTX: OnceLock<Result<Context, String>> = OnceLock::new();
    CTX.get_or_init(|| Context::new(crate::device::ordinal()).map_err(|e| e.to_string()))
        .as_ref()
        .cloned()
        .map_err(|msg| Error::Ax8860(msg.clone()))
}

impl Device for Context {
    crate::device_platform_methods!(Backend::Ax8860, Error::Ax8860, cached_context());

    fn alloc(&self, size: usize) -> Result<u64, Error> {
        self.alloc_with(size, self.0.api.mem_alloc, "AX_SYS_MemAlloc")
    }

    fn free(&self, ptr: u64) {
        let mut allocs = self.0.allocs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(block) = allocs.remove(&ptr) {
            let _ = unsafe { (self.0.api.mem_free)(block.phy_addr, ptr as *mut c_void) };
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
        }
        Ok(())
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        if !bytes.is_empty() {
            self.resolve_span(ptr, bytes.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(ptr as *const u8, bytes.as_mut_ptr(), bytes.len())
            };
        }
        Ok(())
    }

    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        if size > 0 {
            self.resolve_span(ptr, size)?;
            unsafe { std::ptr::write_bytes(ptr as *mut u8, 0, size) };
        }
        Ok(())
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if size > 0 && dst != src {
            self.resolve_span(dst, size)?;
            self.resolve_span(src, size)?;
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, size) };
        }
        Ok(())
    }

    fn compile(&self, source: &str, _entry: &str) -> Result<Self::Kernel, Error> {
        let module = ax_tinyc::asm::parse(source).map_err(Error::Ax8860)?;
        self.load_axmodel(&ax_tinyc::asm::write_axmodel(&module).map_err(Error::Ax8860)?)
    }

    fn finish(&self) -> Result<Option<f64>, Error> {
        Ok(None)
    }
}

/// Split pointer arguments in `args` into `(inputs, outputs)`.
pub(crate) fn split_launch_ptrs(
    args: &KernelArgs,
    n_in: usize,
    n_out: usize,
) -> Result<(Vec<u64>, Vec<u64>), Error> {
    let mut ptrs = Vec::new();
    for a in args.bound() {
        if let Bound::Pointer(p) = a {
            ptrs.push(p);
        }
    }
    if ptrs.len() != n_in + n_out {
        let want = n_in + n_out;
        return Err(Error::Ax8860(format!(
            "launch pointer count mismatch: got {}, expected {want}",
            ptrs.len()
        )));
    }
    let outputs = ptrs.split_off(n_in);
    Ok((ptrs, outputs))
}

impl Launch for Context {
    type Kernel = Kernel;

    fn launch(
        &self,
        kernel: &Self::Kernel,
        _grid: (u32, u32, u32),
        _block: (u32, u32, u32),
        _shared_bytes: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        let (inputs, outputs) =
            split_launch_ptrs(args, kernel.inputs().len(), kernel.outputs().len())?;
        self.run_sync(kernel, &inputs, &outputs)
    }
}
