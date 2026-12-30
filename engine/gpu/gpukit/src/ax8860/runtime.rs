//! Runtime FFI bindings for `libax_sys.so` and `libax_engine.so` on AX8860P.

use crate::Error;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::OnceLock;
use tessera_dl::Library;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct AxEngineNpuAttr {
    pub e_hard_mode: i32,
    pub reserve: [u32; 8],
}

#[repr(C)]
pub(super) struct AxEngineIoMeta {
    pub p_name: *mut c_char,
    pub p_shape: *mut i32,
    pub n_shape_size: u8,
    pub e_layout: i32,
    pub e_memory_type: i32,
    pub e_data_type: i32,
    pub p_extra_meta: *mut c_void,
    pub n_size: u64,
    pub n_quantization_value: u32,
    pub p_stride: *mut i32,
    pub u64_reserved: [u64; 8],
}

#[repr(C)]
pub(super) struct AxEngineIoInfo {
    pub p_inputs: *mut AxEngineIoMeta,
    pub n_input_size: u32,
    pub p_outputs: *mut AxEngineIoMeta,
    pub n_output_size: u32,
    pub n_max_batch_size: u32,
    pub b_dynamic_batch_size: i32,
    pub u64_reserved: [u64; 11],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AxEngineIoBuffer {
    pub phy_addr: u64,
    pub p_vir_addr: *mut c_void,
    pub n_size: u64,
    pub p_stride: *mut i32,
    pub n_stride_size: u8,
    pub u64_reserved: [u64; 11],
}

#[repr(C)]
pub(super) struct AxEngineIo {
    pub p_inputs: *mut AxEngineIoBuffer,
    pub n_input_size: u32,
    pub p_outputs: *mut AxEngineIoBuffer,
    pub n_output_size: u32,
    pub n_batch_size: u32,
    pub p_io_setting: *mut c_void,
    pub u64_reserved: [u64; 11],
}

pub(super) type MemAllocFn =
    unsafe extern "C" fn(*mut u64, *mut *mut c_void, u64, u32, *const c_char) -> c_int;
pub(super) type MemCacheFn = unsafe extern "C" fn(u64, *mut c_void, u64) -> c_int;

/// Function table loaded once from `libax_sys.so` and `libax_engine.so`.
pub(super) struct Api {
    _sys_lib: Library,
    _engine_lib: Library,
    pub version: String,
    pub mem_alloc: MemAllocFn,
    pub mem_alloc_cached: Option<MemAllocFn>,
    pub mem_free: unsafe extern "C" fn(u64, *mut c_void) -> c_int,
    pub mflush_cache: Option<MemCacheFn>,
    pub minvalidate_cache: Option<MemCacheFn>,
    pub create_handle: unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32) -> c_int,
    pub destroy_handle: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub create_context: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub get_io_info: unsafe extern "C" fn(*mut c_void, *mut *mut AxEngineIoInfo) -> c_int,
    pub run_sync: unsafe extern "C" fn(*mut c_void, *mut AxEngineIo) -> c_int,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    fn open() -> Result<Self, String> {
        let open = |n: &str| Library::open_first(&[format!("/opt/lib/{n}"), n.into()]);
        let (sys, eng) = (open("libax_sys.so")?, open("libax_engine.so")?);
        type VoidFn = unsafe extern "C" fn() -> c_int;
        type InitFn = unsafe extern "C" fn(*const AxEngineNpuAttr) -> c_int;
        type VerFn = unsafe extern "C" fn() -> *const c_char;
        // AX_SYS_Init must succeed before AX_ENGINE_Init.
        let src = unsafe { sys.function::<VoidFn>("AX_SYS_Init")?() };
        if src != 0 {
            return Err(format!("AX_SYS_Init failed: {src:#x}"));
        }
        let erc = unsafe { eng.function::<InitFn>("AX_ENGINE_Init")?(&AxEngineNpuAttr::default()) };
        if erc != 0 {
            let _ = unsafe { sys.function::<VoidFn>("AX_SYS_Deinit").map(|f| f()) };
            return Err(format!("AX_ENGINE_Init failed: {erc:#x}"));
        }
        let ptr = unsafe { eng.function::<VerFn>("AX_ENGINE_GetVersion")?() };
        if ptr.is_null() {
            return Err("AX_ENGINE_GetVersion returned null".into());
        }
        let version = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into();
        Ok(Self {
            version,
            mem_alloc: unsafe { sys.function("AX_SYS_MemAlloc")? },
            mem_alloc_cached: unsafe { sys.function("AX_SYS_MemAllocCached").ok() },
            mem_free: unsafe { sys.function("AX_SYS_MemFree")? },
            mflush_cache: unsafe { sys.function("AX_SYS_MflushCache").ok() },
            minvalidate_cache: unsafe { sys.function("AX_SYS_MinvalidateCache").ok() },
            create_handle: unsafe { eng.function("AX_ENGINE_CreateHandle")? },
            destroy_handle: unsafe { eng.function("AX_ENGINE_DestroyHandle")? },
            create_context: unsafe { eng.function("AX_ENGINE_CreateContext")? },
            get_io_info: unsafe { eng.function("AX_ENGINE_GetIOInfo")? },
            run_sync: unsafe { eng.function("AX_ENGINE_RunSync")? },
            _sys_lib: sys,
            _engine_lib: eng,
        })
    }
}

pub(super) fn check(code: c_int, call: &str) -> Result<(), Error> {
    (code == 0)
        .then_some(())
        .ok_or_else(|| Error::Ax8860(format!("{call} failed: {code:#x}")))
}

pub(super) fn api() -> Result<&'static Api, Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    crate::dl::once(&API, Api::open, |msg| Error::Ax8860(msg.to_string()))
}
