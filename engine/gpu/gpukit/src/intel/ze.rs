//! The Level Zero core API used by the Intel backend.

use crate::Error;
use std::ffi::{c_char, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct Handle(pub *mut c_void);

// Callers serialize list and kernel changes.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

macro_rules! descriptor {
    ($name:ident, $tag:literal, $($field:ident: $ty:ty),* $(,)?) => {
        #[repr(C)]
        pub(super) struct $name {
            pub kind: u32,
            pub next: *mut c_void,
            $(pub $field: $ty,)*
        }

        impl Default for $name {
            fn default() -> Self {
                Self { kind: $tag, next: null_mut(), $($field: Default::default(),)* }
            }
        }
    };
}

#[repr(transparent)]
pub(super) struct Name(pub [c_char; 256]);

impl Default for Name {
    fn default() -> Self {
        Self([0; 256])
    }
}

descriptor!(Properties, 3,
    device_type: u32, vendor: u32, device_id: u32, flags: u32,
    subdevice: u32, clock: u32, max_alloc: u64, contexts: u32,
    priority: u32, threads_per_eu: u32, simd: u32, eus: u32,
    subslices: u32, slices: u32, timer: u64, timestamp_bits: u32,
    kernel_timestamp_bits: u32, uuid: [u8; 16], name: Name,
);
descriptor!(Compute, 4, group_size: u32, group_dims: [u32; 3],
    grid_dims: [u32; 3], local_bytes: u32, subgroup_count: u32, subgroups: [u32; 8],
);
descriptor!(QueueGroup, 6, flags: u32, fill_pattern: usize, queues: u32);
descriptor!(Memory, 7, flags: u32, clock: u32, bus: u32, bytes: u64, name: Name);
descriptor!(Driver, 1, uuid: [u8; 16], version: u32);
descriptor!(ContextDesc, 0xd, flags: u32);
descriptor!(QueueDesc, 0xe, ordinal: u32, index: u32, flags: u32, mode: u32, priority: u32);
descriptor!(AllocDesc, 0x15, flags: u32, ordinal: u32);
descriptor!(ModuleDesc, 0x1b, format: u32, len: usize, image: *const u8,
    build_flags: *const c_char, constants: *const c_void,
);
descriptor!(KernelDesc, 0x1d, flags: u32, name: *const c_char);

type ResultCode = u32;
type Destroy = unsafe extern "C" fn(Handle) -> ResultCode;
type WaitList = *const Handle;

tessera_dl::library! {
    pub(super) struct Api as "Level Zero" in ["libze_loader.so.1", "libze_loader.so"] {
        pub init: unsafe extern "C" fn(u32) -> ResultCode = "zeInit",
        pub drivers: unsafe extern "C" fn(*mut u32, *mut Handle) -> ResultCode = "zeDriverGet",
        pub devices: unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> ResultCode = "zeDeviceGet",
        pub driver_properties: unsafe extern "C" fn(Handle, *mut Driver) -> ResultCode = "zeDriverGetProperties",
        pub properties: unsafe extern "C" fn(Handle, *mut Properties) -> ResultCode = "zeDeviceGetProperties",
        pub compute: unsafe extern "C" fn(Handle, *mut Compute) -> ResultCode = "zeDeviceGetComputeProperties",
        pub memory: unsafe extern "C" fn(Handle, *mut u32, *mut Memory) -> ResultCode = "zeDeviceGetMemoryProperties",
        pub groups: unsafe extern "C" fn(Handle, *mut u32, *mut QueueGroup) -> ResultCode = "zeDeviceGetCommandQueueGroupProperties",
        pub context_create: unsafe extern "C" fn(Handle, *const ContextDesc, *mut Handle) -> ResultCode = "zeContextCreate",
        pub context_destroy: Destroy = "zeContextDestroy",
        pub list_create: unsafe extern "C" fn(Handle, Handle, *const QueueDesc, *mut Handle) -> ResultCode = "zeCommandListCreateImmediate",
        pub list_destroy: Destroy = "zeCommandListDestroy",
        pub wait: unsafe extern "C" fn(Handle, u64) -> ResultCode = "zeCommandListHostSynchronize",
        pub alloc: unsafe extern "C" fn(Handle, *const AllocDesc, usize, usize, Handle, *mut *mut c_void) -> ResultCode = "zeMemAllocDevice",
        pub free: unsafe extern "C" fn(Handle, *mut c_void) -> ResultCode = "zeMemFree",
        pub copy: unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendMemoryCopy",
        pub fill: unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, usize, Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendMemoryFill",
        pub module_create: unsafe extern "C" fn(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle) -> ResultCode = "zeModuleCreate",
        pub module_destroy: Destroy = "zeModuleDestroy",
        pub log_string: unsafe extern "C" fn(Handle, *mut usize, *mut c_char) -> ResultCode = "zeModuleBuildLogGetString",
        pub log_destroy: Destroy = "zeModuleBuildLogDestroy",
        pub kernel_create: unsafe extern "C" fn(Handle, *const KernelDesc, *mut Handle) -> ResultCode = "zeKernelCreate",
        pub kernel_destroy: Destroy = "zeKernelDestroy",
        pub group_size: unsafe extern "C" fn(Handle, u32, u32, u32) -> ResultCode = "zeKernelSetGroupSize",
        pub argument: unsafe extern "C" fn(Handle, u32, usize, *const c_void) -> ResultCode = "zeKernelSetArgumentValue",
        pub launch: unsafe extern "C" fn(Handle, Handle, *const [u32; 3], Handle, u32, WaitList) -> ResultCode = "zeCommandListAppendLaunchKernel",
    }
}

pub(super) fn api() -> Result<&'static Api, Error> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    crate::dl::once(&API, || Api::open(&[]), |e| Error::Intel(e.into()))
}

pub(super) fn check(code: ResultCode, call: &str) -> Result<(), Error> {
    if code == 0 {
        return Ok(());
    }
    Err(Error::Intel(format!("{call} returned {code:#010x}")))
}

pub(super) fn enumerate<T: Default>(
    call: &str,
    query: impl Fn(*mut u32, *mut T) -> ResultCode,
) -> Result<Vec<T>, Error> {
    let mut count = 0;
    check(query(&mut count, null_mut()), call)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut items: Vec<_> = (0..count).map(|_| T::default()).collect();
    check(query(&mut count, items.as_mut_ptr()), call)?;
    items.truncate(count as usize);
    Ok(items)
}

pub(super) struct Owned {
    raw: Handle,
    destroy: Destroy,
}

impl Owned {
    pub fn new(raw: Handle, destroy: Destroy) -> Self {
        Self { raw, destroy }
    }

    pub fn create(
        name: &str,
        destroy: Destroy,
        call: impl FnOnce(*mut Handle) -> ResultCode,
    ) -> Result<Self, Error> {
        let mut handle = Handle::default();
        check(call(&mut handle), name)?;
        Ok(Self::new(handle, destroy))
    }

    pub fn raw(&self) -> Handle {
        self.raw
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.raw) };
    }
}
