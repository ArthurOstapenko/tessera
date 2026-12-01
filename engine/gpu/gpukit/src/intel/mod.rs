//! Intel GPU backend. Level Zero and ocloc load at runtime.

mod ocloc;
mod ze;

use std::ffi::{CString, c_void};
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex};

use crate::cache::{self, CacheKey};
use crate::device::{Caches, Device};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::platform::Asked;
use crate::{Error, Limits, Platform, backend::Backend};
use ze::{Api, Handle, Owned, check, enumerate};

const INTEL_VENDOR: u32 = 0x8086;
const NO_EVENT: Handle = Handle(null_mut());

struct Queues {
    work: Owned,
    host: Owned,
    pending: Vec<Kernel>,
}

impl Queues {
    fn wait(&mut self, api: &Api) -> Result<(), Error> {
        check(
            unsafe { (api.wait)(self.work.raw(), u64::MAX) },
            "zeCommandListHostSynchronize",
        )?;
        self.pending.clear();
        Ok(())
    }
}

struct State {
    queues: Mutex<Queues>,
    context: Arc<Owned>,
    device: Handle,
    api: &'static Api,
    platform: Platform,
}

impl Drop for State {
    fn drop(&mut self) {
        let queues = self.queues.get_mut().unwrap_or_else(|e| e.into_inner());
        let _ = queues.wait(self.api);
    }
}

#[derive(Clone)]
pub struct Context(Arc<State>);

#[derive(Clone)]
pub struct Kernel(Arc<Loaded>);

struct Loaded {
    kernel: Owned,
    _module: Owned,
    context: Arc<Owned>,
}

fn devices(api: &Api) -> Result<Vec<(Handle, Handle, ze::Properties)>, Error> {
    check(unsafe { (api.init)(1) }, "zeInit")?;
    let drivers = enumerate("zeDriverGet", |n, out| unsafe { (api.drivers)(n, out) })?;
    let mut out = Vec::new();
    for driver in drivers {
        let devices = enumerate("zeDeviceGet", |n, out| unsafe {
            (api.devices)(driver, n, out)
        })?;
        for device in devices {
            let mut props = ze::Properties::default();
            check(
                unsafe { (api.properties)(device, &mut props) },
                "zeDeviceGetProperties",
            )?;
            if props.vendor == INTEL_VENDOR && props.device_type == 1 {
                out.push((driver, device, props));
            }
        }
    }
    Ok(out)
}

fn platform(
    api: &Api,
    driver: Handle,
    device: Handle,
    props: ze::Properties,
) -> Result<Platform, Error> {
    let mut compute = ze::Compute::default();
    check(
        unsafe { (api.compute)(device, &mut compute) },
        "zeDeviceGetComputeProperties",
    )?;
    let mut version = ze::Driver::default();
    check(
        unsafe { (api.driver_properties)(driver, &mut version) },
        "zeDriverGetProperties",
    )?;
    let memories = enumerate("zeDeviceGetMemoryProperties", |n, out| unsafe {
        (api.memory)(device, n, out)
    })?;
    let integrated = props.flags & 1 != 0;
    let subgroups =
        &compute.subgroups[..(compute.subgroup_count as usize).min(compute.subgroups.len())];
    let Some(lanes) = subgroups.iter().copied().max() else {
        return Err(Error::Intel("subgroup sizes are missing".into()));
    };
    let lanes = lanes as usize;
    let memory = if integrated {
        crate::platform::host_memory()
    } else {
        memories.iter().map(|m| m.bytes).sum()
    };
    Ok(Platform::new(Asked {
        backend: Backend::Intel.name(),
        arch: format!("{:#06x}", props.device_id),
        name: unsafe { tessera_dl::message(props.name.0.as_ptr()) },
        driver: version.version.to_string(),
        limits: Limits {
            lanes,
            group_bytes: compute.local_bytes as usize,
            dynamic_group_bytes: 0,
            group_threads: compute.group_size as usize,
            compiler: true,
            pdl: false,
            msl_bfloat: false,
        },
        units: props.slices as usize * props.subslices as usize,
        bandwidth: 0.0,
        integrated,
        memory,
    }))
}

impl Context {
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        let api = ze::api()?;
        let devices = devices(api)?;
        let count = devices.len();
        let (driver, device, props) = devices.into_iter().nth(ordinal).ok_or_else(|| {
            Error::Intel(format!(
                "device {ordinal} is unavailable ({count} Intel GPUs found)"
            ))
        })?;
        ocloc::compiler()?;
        let platform = platform(api, driver, device, props)?;
        let groups = enumerate("zeDeviceGetCommandQueueGroupProperties", |n, out| unsafe {
            (api.groups)(device, n, out)
        })?;
        let group = groups
            .iter()
            .position(|g| g.flags & 1 != 0 && g.queues > 0)
            .ok_or_else(|| Error::Intel("no compute queue".into()))? as u32;
        let context = Arc::new(Owned::create(
            "zeContextCreate",
            api.context_destroy,
            |out| unsafe { (api.context_create)(driver, &ze::ContextDesc::default(), out) },
        )?);
        let queue = |mode| {
            let desc = ze::QueueDesc {
                ordinal: group,
                mode,
                flags: 2,
                ..Default::default()
            };
            Owned::create(
                "zeCommandListCreateImmediate",
                api.list_destroy,
                |out| unsafe { (api.list_create)(context.raw(), device, &desc, out) },
            )
        };
        let queues = Mutex::new(Queues {
            work: queue(2)?,
            host: queue(1)?,
            pending: Vec::new(),
        });
        Ok(Self(Arc::new(State {
            queues,
            context,
            device,
            api,
            platform,
        })))
    }

    fn transfer(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        host: bool,
    ) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let list = if host {
            queues.wait(api)?;
            queues.host.raw()
        } else {
            queues.work.raw()
        };
        check(
            unsafe { (api.copy)(list, dst, src, size, NO_EVENT, 0, null()) },
            "zeCommandListAppendMemoryCopy",
        )
    }

    fn cache_key<'a>(
        &'a self,
        compiler: &'a str,
        source: &'a str,
        flags: &'a [&'a str],
    ) -> CacheKey<'a> {
        CacheKey {
            backend: Self::BACKEND.name(),
            compiler,
            arch: &self.0.platform.arch,
            unit: "opencl-c",
            base: flags,
            source,
        }
    }

    fn load(&self, image: &[u8], entry: &str) -> Result<Kernel, Error> {
        let state = &self.0;
        let api = state.api;
        let entry = CString::new(entry).map_err(|e| Self::error(e.to_string()))?;
        let desc = ze::ModuleDesc {
            len: image.len(),
            image: image.as_ptr(),
            ..Default::default()
        };
        let mut log = Handle::default();
        let module = Owned::create("zeModuleCreate", api.module_destroy, |out| unsafe {
            (api.module_create)(state.context.raw(), state.device, &desc, out, &mut log)
        });
        let log = (!log.0.is_null()).then(|| Owned::new(log, api.log_destroy));
        let module = module.map_err(|e| {
            let detail = log
                .and_then(|log| build_log(api, log.raw()))
                .unwrap_or_default();
            Self::error(format!("{e}: {detail}"))
        })?;
        let desc = ze::KernelDesc {
            name: entry.as_ptr(),
            ..Default::default()
        };
        let kernel = Owned::create("zeKernelCreate", api.kernel_destroy, |out| unsafe {
            (api.kernel_create)(module.raw(), &desc, out)
        })
        .map_err(|e| Self::error(format!("kernel {}: {e}", entry.to_string_lossy())))?;
        Ok(Kernel(Arc::new(Loaded {
            kernel,
            _module: module,
            context: state.context.clone(),
        })))
    }
}

fn build_log(api: &Api, log: Handle) -> Option<String> {
    let mut size = 0;
    check(
        unsafe { (api.log_string)(log, &mut size, null_mut()) },
        "zeModuleBuildLogGetString",
    )
    .ok()?;
    let mut bytes = vec![0u8; size];
    check(
        unsafe { (api.log_string)(log, &mut size, bytes.as_mut_ptr().cast()) },
        "zeModuleBuildLogGetString",
    )
    .ok()?;
    Some(
        String::from_utf8_lossy(&bytes)
            .trim_end_matches('\0')
            .into(),
    )
}

impl Device for Context {
    type Kernel = Kernel;
    type Graph = ();

    const BACKEND: Backend = Backend::Intel;

    fn open() -> Result<Self, Error> {
        Self::new(crate::device::ordinal())
    }

    fn error(msg: String) -> Error {
        Error::Intel(msg)
    }

    fn caches() -> &'static Caches<Self> {
        static CACHE: Caches<Context> = Caches::new();
        &CACHE
    }

    fn name(&self) -> String {
        self.0.platform.name.clone()
    }

    fn platform(&self) -> Platform {
        self.0.platform.clone()
    }

    fn alloc(&self, size: usize) -> Result<u64, Error> {
        let state = &self.0;
        let mut ptr = null_mut();
        check(
            unsafe {
                (state.api.alloc)(
                    state.context.raw(),
                    &ze::AllocDesc::default(),
                    size.max(1),
                    0,
                    state.device,
                    &mut ptr,
                )
            },
            "zeMemAllocDevice",
        )?;
        Ok(ptr as u64)
    }

    fn free(&self, ptr: u64) {
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        if queues.wait(self.0.api).is_ok() {
            unsafe { (self.0.api.free)(self.0.context.raw(), ptr as *mut c_void) };
        }
    }

    fn upload(&self, ptr: u64, bytes: &[u8]) -> Result<(), Error> {
        self.transfer(ptr as *mut c_void, bytes.as_ptr().cast(), bytes.len(), true)
    }

    fn download(&self, ptr: u64, bytes: &mut [u8]) -> Result<(), Error> {
        self.transfer(
            bytes.as_mut_ptr().cast(),
            ptr as *const c_void,
            bytes.len(),
            true,
        )
    }

    fn copy_d2d(&self, dst: u64, src: u64, size: usize) -> Result<(), Error> {
        if dst == src {
            return Ok(());
        }
        self.transfer(dst as *mut c_void, src as *const c_void, size, false)
    }

    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        if size == 0 {
            return Ok(());
        }
        let queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        check(
            unsafe {
                (self.0.api.fill)(
                    queues.work.raw(),
                    ptr as *mut c_void,
                    (&0u8 as *const u8).cast(),
                    1,
                    size,
                    NO_EVENT,
                    0,
                    null(),
                )
            },
            "zeCommandListAppendMemoryFill",
        )
    }

    fn compile(&self, source: &str, entry: &str) -> Result<Kernel, Error> {
        self.compile_with(source, entry, &[])
    }

    fn image_cached(&self, source: &str, _entry: &str) -> bool {
        let Some(id) = ocloc::compiler().ok().and_then(ocloc::Compiler::identity) else {
            return false;
        };
        cache::current()
            .without_flags()
            .has(self.cache_key(id, source, &[]), "spv")
    }

    fn compile_with(&self, source: &str, entry: &str, flags: &[&str]) -> Result<Kernel, Error> {
        let compiler = ocloc::compiler()?;
        let compile = |opts: &[&str]| compiler.spirv(&self.0.platform.arch, source, opts);
        let image = match compiler.identity() {
            Some(id) => cache::current().without_flags().load_or(
                self.cache_key(id, source, flags),
                "spv",
                compile,
            )?,
            None => compile(flags)?,
        };
        self.load(&image, entry)
    }

    fn finish(&self) -> Result<Option<f64>, Error> {
        self.0
            .queues
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wait(self.0.api)?;
        Ok(None)
    }
}

impl Launch for Context {
    type Kernel = Kernel;

    fn launch(
        &self,
        kernel: &Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        if !Arc::ptr_eq(&self.0.context, &kernel.0.context) {
            return Err(Self::error("kernel belongs to another context".into()));
        }
        let api = self.0.api;
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let k = kernel.0.kernel.raw();
        check(
            unsafe { (api.group_size)(k, block.0, block.1, block.2) },
            "zeKernelSetGroupSize",
        )?;
        for (index, arg) in args.bound().enumerate() {
            let call = |size, ptr| {
                check(
                    unsafe { (api.argument)(k, index as u32, size, ptr) },
                    "zeKernelSetArgumentValue",
                )
            };
            match arg {
                Bound::Pointer(ptr) => {
                    call(size_of::<*const c_void>(), (&ptr as *const u64).cast())?
                }
                Bound::Bytes(bytes) => call(bytes.len(), bytes.as_ptr().cast())?,
            }
        }
        if shared > 0 {
            check(
                unsafe { (api.argument)(k, args.bound().count() as u32, shared as usize, null()) },
                "zeKernelSetArgumentValue",
            )?;
        }
        check(
            unsafe {
                (api.launch)(
                    queues.work.raw(),
                    k,
                    &[grid.0, grid.1, grid.2],
                    NO_EVENT,
                    0,
                    null(),
                )
            },
            "zeCommandListAppendLaunchKernel",
        )?;
        queues.pending.push(kernel.clone());
        Ok(())
    }
}

pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
}
