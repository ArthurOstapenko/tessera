//! Runtime FFI bindings for `libax_sys.so` and `libax_engine.so` on AX8860P.

use crate::Error;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;
use tessera_dl::Library;

const DEFAULT_SYS_LIBS: &[&str] = &["/opt/lib/libax_sys.so", "libax_sys.so"];
const DEFAULT_ENGINE_LIBS: &[&str] = &["/opt/lib/libax_engine.so", "libax_engine.so"];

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

impl Default for AxEngineIoBuffer {
    fn default() -> Self {
        Self {
            phy_addr: 0,
            p_vir_addr: null_mut(),
            n_size: 0,
            p_stride: null_mut(),
            n_stride_size: 0,
            u64_reserved: [0; 11],
        }
    }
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

type SysInitFn = unsafe extern "C" fn() -> c_int;
type SysDeinitFn = unsafe extern "C" fn() -> c_int;
pub(super) type MemAllocFn =
    unsafe extern "C" fn(*mut u64, *mut *mut c_void, u64, u32, *const c_char) -> c_int;
type MemFreeFn = unsafe extern "C" fn(u64, *mut c_void) -> c_int;
type MemCacheFn = unsafe extern "C" fn(u64, *mut c_void, u64) -> c_int;

type InitFn = unsafe extern "C" fn(*const AxEngineNpuAttr) -> c_int;
type GetVersionFn = unsafe extern "C" fn() -> *const c_char;
type CreateHandleFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32) -> c_int;
type DestroyHandleFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CreateContextFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type GetIoInfoFn = unsafe extern "C" fn(*mut c_void, *mut *mut AxEngineIoInfo) -> c_int;
type RunSyncFn = unsafe extern "C" fn(*mut c_void, *mut AxEngineIo) -> c_int;

/// Function table loaded once from `libax_sys.so` and `libax_engine.so`.
pub(super) struct Api {
    _sys_lib: Library,
    _engine_lib: Library,
    pub version: String,
    pub mem_alloc: MemAllocFn,
    pub mem_alloc_cached: Option<MemAllocFn>,
    pub mem_free: MemFreeFn,
    pub mflush_cache: Option<MemCacheFn>,
    pub minvalidate_cache: Option<MemCacheFn>,
    pub create_handle: CreateHandleFn,
    pub destroy_handle: DestroyHandleFn,
    pub create_context: CreateContextFn,
    pub get_io_info: GetIoInfoFn,
    pub run_sync: RunSyncFn,
}

unsafe impl Send for Api {}
unsafe impl Sync for Api {}

impl Api {
    fn open() -> Result<Self, String> {
        let sys_names: Vec<String> = DEFAULT_SYS_LIBS.iter().map(|s| (*s).to_string()).collect();
        let engine_names: Vec<String> = DEFAULT_ENGINE_LIBS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let sys_lib = Library::open_first(&sys_names)?;
        let engine_lib = Library::open_first(&engine_names)?;

        let sys_init: SysInitFn = unsafe { sys_lib.function("AX_SYS_Init")? };
        let sys_deinit: SysDeinitFn = unsafe { sys_lib.function("AX_SYS_Deinit")? };
        let mem_alloc: MemAllocFn = unsafe { sys_lib.function("AX_SYS_MemAlloc")? };
        let mem_alloc_cached: Option<MemAllocFn> =
            unsafe { sys_lib.function("AX_SYS_MemAllocCached").ok() };
        let mem_free: MemFreeFn = unsafe { sys_lib.function("AX_SYS_MemFree")? };
        let mflush_cache: Option<MemCacheFn> =
            unsafe { sys_lib.function("AX_SYS_MflushCache").ok() };
        let minvalidate_cache: Option<MemCacheFn> =
            unsafe { sys_lib.function("AX_SYS_MinvalidateCache").ok() };

        let get_version: GetVersionFn = unsafe { engine_lib.function("AX_ENGINE_GetVersion")? };
        let engine_init: InitFn = unsafe { engine_lib.function("AX_ENGINE_Init")? };
        let create_handle: CreateHandleFn =
            unsafe { engine_lib.function("AX_ENGINE_CreateHandle")? };
        let destroy_handle: DestroyHandleFn =
            unsafe { engine_lib.function("AX_ENGINE_DestroyHandle")? };
        let create_context: CreateContextFn =
            unsafe { engine_lib.function("AX_ENGINE_CreateContext")? };
        let get_io_info: GetIoInfoFn = unsafe { engine_lib.function("AX_ENGINE_GetIOInfo")? };
        let run_sync: RunSyncFn = unsafe { engine_lib.function("AX_ENGINE_RunSync")? };

        // AX_SYS_Init must succeed before AX_ENGINE_Init.
        let src = unsafe { sys_init() };
        if src != 0 {
            return Err(format!("AX_SYS_Init failed: {src:#x}"));
        }

        let attr = AxEngineNpuAttr::default();
        let erc = unsafe { engine_init(&attr) };
        if erc != 0 {
            let _ = unsafe { sys_deinit() };
            return Err(format!("AX_ENGINE_Init failed: {erc:#x}"));
        }

        let version = unsafe {
            let ptr = get_version();
            if ptr.is_null() {
                String::from("unknown")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };

        Ok(Self {
            _sys_lib: sys_lib,
            _engine_lib: engine_lib,
            version,
            mem_alloc,
            mem_alloc_cached,
            mem_free,
            mflush_cache,
            minvalidate_cache,
            create_handle,
            destroy_handle,
            create_context,
            get_io_info,
            run_sync,
        })
    }
}

pub(super) fn check(code: c_int, call: &str) -> Result<(), Error> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Ax8860(format!("{call} failed: {code:#x}")))
    }
}

pub(super) fn api() -> Result<&'static Api, Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    crate::dl::once(&API, Api::open, |msg| Error::Ax8860(msg.to_string()))
}
