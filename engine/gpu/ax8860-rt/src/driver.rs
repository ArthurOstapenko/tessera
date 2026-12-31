//! Async AX8860P runtime FFI over `libax_sys.so` and `libax_interpreter.so`.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::{copy, copy_nonoverlapping, null, null_mut, write_bytes};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::session::{Block, Host, Session, Stay, Task};
use npu_tinyc::compile::{Commands, Source};
use tessera_dl::Library;

type Ptr = *mut c_void;
type CPtr = *const c_void;
type U32Fn = unsafe extern "C" fn(u32) -> c_int;
type OptCb = Option<unsafe extern "C" fn(u32, u32, u32, i32, Ptr)>;
type TaskFn = unsafe extern "C" fn(u32, *const AxNpuTask, *const AxNpuTaskAttr, *mut u32) -> c_int;
type AllocFn = unsafe extern "C" fn(*mut u64, *mut Ptr, u64, u32, *const c_char) -> c_int;
type CacheFn = unsafe extern "C" fn(u64, Ptr, u64) -> c_int;

pub(crate) type AxNpuStreamAttr = [u8; 2];
pub(crate) type AxNpuStreamId = [u8; 4];
pub(crate) type CmmMap = HashMap<u64, CmmBlock>;
type Specs = Vec<IoSpec>;
type Slot = Option<(bool, usize, u64)>;
type ShapeMap = HashMap<String, Vec<i32>>;

#[repr(C)]
pub(crate) struct AxNpuIoMeta(pub *const c_char, pub u64, pub u64, pub u32, pub [u8; 20]);
#[repr(C)]
pub(crate) struct AxNpuIoInfo(pub *const AxNpuIoMeta, pub u32, pub u32, pub [u64; 10]);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AxNpuIoBuf(pub u64, pub Ptr, pub u64);
unsafe impl Send for AxNpuIoBuf {}
unsafe impl Sync for AxNpuIoBuf {}
#[repr(C)]
pub(crate) struct AxNpuTask(pub *const AxNpuIoBuf, pub u32, pub u32, pub OptCb, pub Ptr);
#[repr(C)]
pub(crate) struct AxNpuTaskAttr(pub u32, pub u32, pub AxNpuStreamId, pub u32);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn need(ok: bool, msg: &str) -> Result<(), String> {
    ok.then_some(()).ok_or_else(|| msg.to_string())
}

fn check(c: c_int, op: &str) -> Result<(), String> {
    (c == 0)
        .then_some(())
        .ok_or_else(|| format!("{op}: {c:#x}"))
}

/// CMM span metadata `(phys_addr, size, cached)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CmmBlock(pub u64, pub usize, pub bool);

/// Resolves a base or interior CMM span with bounds checks.
pub(crate) fn resolve_cmm(a: &CmmMap, vir: u64, sz: usize) -> Result<CmmBlock, String> {
    for (&base, &CmmBlock(phy, avail, cached)) in a {
        let off = match vir.checked_sub(base).and_then(|o| usize::try_from(o).ok()) {
            Some(o) if o < avail => o,
            _ => continue,
        };
        let end = off
            .checked_add(sz)
            .ok_or_else(|| "CMM overflow".to_string())?;
        need(end <= avail, "CMM span out of bounds")?;
        let p = phy
            .checked_add(off as u64)
            .ok_or_else(|| "CMM phys".to_string())?;
        return Ok(CmmBlock(p, avail - off, cached));
    }
    Err(format!("unknown CMM span {vir:#x}+{sz}"))
}

/// Cache-line-aligned completion flag signaled by `libax_interpreter.so`.
#[repr(C, align(64))]
pub(crate) struct CompletionToken(AtomicU32, AtomicI32);

impl CompletionToken {
    pub const fn new() -> Self {
        Self(AtomicU32::new(0), AtomicI32::new(0))
    }

    pub fn complete(&self, status: i32) {
        self.1.store(status, Ordering::Relaxed);
        self.0.store(1, Ordering::Release);
    }

    /// Waits for completion. Zero `timeout_ms` disables the timeout.
    pub fn wait(&self, spin_us: u64, timeout_ms: u64) -> Result<(), String> {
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

impl Default for CompletionToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Completion callback passed into `AX_NPU_Create_task`.
pub(crate) unsafe extern "C" fn on_task_finish(_: u32, _: u32, _: u32, st: i32, ud: Ptr) {
    if !ud.is_null() {
        unsafe { Arc::from_raw(ud.cast::<CompletionToken>()) }.complete(st);
    }
}

struct Api {
    alloc: AllocFn,
    alloc_cached: Option<AllocFn>,
    free: unsafe extern "C" fn(u64, Ptr) -> c_int,
    flush: Option<CacheFn>,
    invalidate: Option<CacheFn>,
    create_handle: unsafe extern "C" fn(*mut u32, CPtr, u32, CPtr) -> c_int,
    destroy_handle: U32Fn,
    get_io_info: unsafe extern "C" fn(u32) -> *const AxNpuIoInfo,
    create_stream: unsafe extern "C" fn(*const AxNpuStreamAttr, *mut AxNpuStreamId) -> c_int,
    destroy_stream: unsafe extern "C" fn(*const AxNpuStreamId) -> c_int,
    create_task: TaskFn,
    cancel_task: U32Fn,
}
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

unsafe fn load_fn<F: Copy>(find: &dyn Fn(&str) -> Option<Ptr>, name: &str) -> Result<F, String> {
    assert_eq!(size_of::<F>(), size_of::<Ptr>());
    let raw = find(name).ok_or_else(|| format!("missing symbol {name}"))?;
    Ok(unsafe { std::mem::transmute_copy::<Ptr, F>(&raw) })
}

impl Api {
    fn load(find: &dyn Fn(&str) -> Option<Ptr>) -> Result<Self, String> {
        type VoidFn = unsafe extern "C" fn() -> c_int;
        type InitFn = unsafe extern "C" fn(CPtr) -> c_int;
        unsafe {
            let rc = load_fn::<VoidFn>(find, "AX_SYS_Init")?();
            check(rc, "AX_SYS_Init")?;
            let irc = load_fn::<InitFn>(find, "AX_NPU_Init_with_attr")?(null());
            if irc != 0 {
                let _ = load_fn::<VoidFn>(find, "AX_SYS_Deinit").map(|f| f());
                return Err(format!("AX_NPU_Init_with_attr: {irc:#x}"));
            }
            Ok(Self {
                alloc: load_fn(find, "AX_SYS_MemAlloc")?,
                alloc_cached: load_fn(find, "AX_SYS_MemAllocCached").ok(),
                free: load_fn(find, "AX_SYS_MemFree")?,
                flush: load_fn(find, "AX_SYS_MflushCache").ok(),
                invalidate: load_fn(find, "AX_SYS_MinvalidateCache").ok(),
                create_handle: load_fn(find, "AX_NPU_Create_handle")?,
                destroy_handle: load_fn(find, "AX_NPU_Destroy_handle")?,
                get_io_info: load_fn(find, "AX_NPU_Get_io_info")?,
                create_stream: load_fn(find, "AX_NPU_Create_stream")?,
                destroy_stream: load_fn(find, "AX_NPU_Destroy_stream")?,
                create_task: load_fn(find, "AX_NPU_Create_task")?,
                cancel_task: load_fn(find, "AX_NPU_Cancel_task")?,
            })
        }
    }

    fn open() -> Result<Self, String> {
        let s = Library::open_global("/opt/lib/libax_sys.so")
            .or_else(|_| Library::open_global("/usr/lib/libax_sys.so"))
            .or_else(|_| Library::open_global("libax_sys.so"))?;
        let names = [
            "/opt/lib/libax_interpreter.so".into(),
            "/usr/lib/libax_interpreter.so".into(),
            "libax_interpreter.so".into(),
        ];
        let i = Library::open_first(&names)?;
        Self::load(&|name| {
            unsafe { s.function::<Ptr>(name) }
                .or_else(|_| unsafe { i.function::<Ptr>(name) })
                .ok()
        })
    }
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

fn api() -> Result<&'static Api, String> {
    API.get_or_init(Api::open).as_ref().map_err(Clone::clone)
}

/// Routes driver calls to an in-process simulator server.
#[cfg(feature = "testutil")]
pub fn simulate() {
    API.get_or_init(|| {
        use npu_client::{interpreter as npu, sys};
        let listener = std::net::TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("bind simulator: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("simulator addr: {e}"))?;
        // SAFETY: set once before the client connects.
        unsafe { std::env::set_var("NPU_SIM_SERVER", addr.to_string()) };
        std::thread::spawn(move || {
            let _ = npu_sim::server::serve(&listener);
        });
        Api::load(&|name| {
            Some(match name {
                "AX_SYS_Init" => sys::AX_SYS_Init as *const () as Ptr,
                "AX_SYS_Deinit" => sys::AX_SYS_Deinit as *const () as Ptr,
                "AX_SYS_MemAlloc" => sys::AX_SYS_MemAlloc as *const () as Ptr,
                "AX_SYS_MemAllocCached" => sys::AX_SYS_MemAllocCached as *const () as Ptr,
                "AX_SYS_MemFree" => sys::AX_SYS_MemFree as *const () as Ptr,
                "AX_SYS_MflushCache" => sys::AX_SYS_MflushCache as *const () as Ptr,
                "AX_SYS_MinvalidateCache" => sys::AX_SYS_MinvalidateCache as *const () as Ptr,
                "AX_NPU_Init_with_attr" => npu::AX_NPU_Init_with_attr as *const () as Ptr,
                "AX_NPU_Create_handle" => npu::AX_NPU_Create_handle as *const () as Ptr,
                "AX_NPU_Destroy_handle" => npu::AX_NPU_Destroy_handle as *const () as Ptr,
                "AX_NPU_Get_io_info" => npu::AX_NPU_Get_io_info as *const () as Ptr,
                "AX_NPU_Create_stream" => npu::AX_NPU_Create_stream as *const () as Ptr,
                "AX_NPU_Destroy_stream" => npu::AX_NPU_Destroy_stream as *const () as Ptr,
                "AX_NPU_Create_task" => npu::AX_NPU_Create_task as *const () as Ptr,
                "AX_NPU_Cancel_task" => npu::AX_NPU_Cancel_task as *const () as Ptr,
                _ => return None,
            })
        })
    })
    .as_ref()
    .expect("simulator driver initialized");
}

fn raw_alloc(api: &Api, sz: usize, cached: bool) -> Result<(u64, u64, usize), String> {
    let f = match cached {
        true => api
            .alloc_cached
            .ok_or_else(|| "MemAllocCached unavailable".to_string())?,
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

/// Tensor metadata reported by `AX_NPU_Get_io_info`.
#[derive(Clone, Debug)]
pub struct IoSpec {
    pub name: String,
    pub bytes: u64,
    pub shape: Vec<i32>,
}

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
pub struct KernelHandle(Arc<ModelInner>);

impl KernelHandle {
    pub fn inputs(&self) -> &[IoSpec] {
        &self.0.2
    }

    pub fn outputs(&self) -> &[IoSpec] {
        &self.0.3
    }
}

type PendingItem = (KernelHandle, Vec<AxNpuIoBuf>);

struct QueueInner<T> {
    stream: Option<AxNpuStreamId>,
    tasks: Vec<(T, u32, Arc<CompletionToken>)>,
    spin_us: u64,
    timeout_ms: u64,
}

pub(crate) struct PendingQueue<T> {
    inner: Mutex<QueueInner<T>>,
    pending: AtomicUsize,
    drain_fails: AtomicU64,
}

impl<T> PendingQueue<T> {
    pub(crate) fn new(stream: Option<AxNpuStreamId>, spin_us: u64, timeout_ms: u64) -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                stream,
                tasks: Vec::new(),
                spin_us,
                timeout_ms,
            }),
            pending: AtomicUsize::new(0),
            drain_fails: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn push(&self, item: T, tid: u32, tok: Arc<CompletionToken>) {
        let mut q = lock(&self.inner);
        q.tasks.push((item, tid, tok));
        self.pending.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn drain_failures(&self) -> u64 {
        self.drain_fails.load(Ordering::Acquire)
    }

    pub(crate) fn drain(
        &self,
        close: bool,
        cancel: impl Fn(u32),
        destroy: impl Fn(&AxNpuStreamId),
    ) -> Result<(), String> {
        if !close && self.pending.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut q = lock(&self.inner);
        let (tasks, mut first) = (std::mem::take(&mut q.tasks), None);
        for (_, tid, tok) in &tasks {
            if let Err(e) = tok.wait(q.spin_us, q.timeout_ms) {
                cancel(*tid);
                first = first.or(Some(e));
            }
        }
        self.pending.store(0, Ordering::Release);
        if close && let Some(sid) = q.stream.take() {
            destroy(&sid);
        }
        if let Some(e) = first {
            self.drain_fails.fetch_add(1, Ordering::AcqRel);
            return Err(e);
        }
        Ok(())
    }
}

struct State {
    api: &'static Api,
    allocs: Mutex<CmmMap>,
    zero: (u64, u64),
    queue: PendingQueue<PendingItem>,
    /// Cancelled tasks that still run and use memory.
    stuck: Mutex<Vec<Arc<CompletionToken>>>,
}

impl State {
    fn is_stuck(&self) -> bool {
        let mut stuck = lock(&self.stuck);
        stuck.retain(|task| task.0.load(Ordering::Acquire) == 0);
        !stuck.is_empty()
    }

    fn drain(&self, close: bool) -> Result<(), String> {
        self.queue.drain(
            close,
            |tid| {
                let _ = unsafe { (self.api.cancel_task)(tid) };
            },
            |sid| {
                let _ = unsafe { (self.api.destroy_stream)(sid) };
            },
        )
    }
}

impl Drop for State {
    fn drop(&mut self) {
        let _ = self.drain(true);
        if self.zero.0 != 0 && !self.is_stuck() {
            let _ = unsafe { (self.api.free)(self.zero.1, self.zero.0 as *mut c_void) };
        }
    }
}

fn create_task(
    api: &Api,
    k: &KernelHandle,
    bufs: &[AxNpuIoBuf],
    attr: &AxNpuTaskAttr,
) -> Result<(u32, Arc<CompletionToken>), String> {
    let tok = Arc::new(CompletionToken::new());
    let ud = Arc::into_raw(Arc::clone(&tok)) as *mut c_void;
    let done = Some(on_task_finish as _);
    let desc = AxNpuTask(bufs.as_ptr(), bufs.len() as u32, 0, done, ud);
    let mut tid = 0u32;
    let rc = unsafe { (api.create_task)(k.0.1, &desc, attr, &mut tid) };
    if rc != 0 {
        unsafe { drop(Arc::from_raw(ud.cast::<CompletionToken>())) };
        return Err(format!("Create_task: {rc:#x}"));
    }
    Ok((tid, tok))
}

fn create_stream(api: &Api) -> Result<AxNpuStreamId, String> {
    let mut sid = AxNpuStreamId::default();
    let rc = unsafe { (api.create_stream)(&[0, 0], &mut sid) };
    check(rc, "Create_stream").map(|()| sid)
}

/// A resident kernel. It has its own stream.
struct ResidentKernel {
    driver: Driver,
    kernel: KernelHandle,
    stream: AxNpuStreamId,
}

impl Drop for ResidentKernel {
    fn drop(&mut self) {
        if self.driver.0.is_stuck() {
            // The device still runs this kernel.
            std::mem::forget(self.kernel.clone());
            return;
        }
        let _ = unsafe { (self.driver.0.api.destroy_stream)(&self.stream) };
    }
}

impl Host for ResidentKernel {
    fn alloc(&self, words: usize) -> Result<(u64, u64), String> {
        let host = self.driver.alloc_cmm(words * size_of::<u32>(), false)?;
        let device = self.driver.phys_addr(host);
        let device = device.inspect_err(|_| self.driver.free_cmm(host))?;
        Ok((device, host))
    }

    fn free(&self, block: Block) {
        self.driver.free_cmm(block.host);
    }

    fn launch(&self, inputs: &[Block], outputs: &[Block]) -> Result<Box<dyn Task>, String> {
        let hosts = |blocks: &[Block]| blocks.iter().map(|b| b.host).collect::<Vec<_>>();
        let (ins, outs) = (hosts(inputs), hosts(outputs));
        let bufs = self.driver.resolve_io(&self.kernel, &ins, &outs)?;
        let attr = AxNpuTaskAttr(0, 0, self.stream, 0);
        let (id, token) = create_task(self.driver.0.api, &self.kernel, &bufs, &attr)?;
        Ok(Box::new(ResidentTask {
            driver: self.driver.clone(),
            id,
            token,
            _bufs: bufs,
        }))
    }
}

/// Time for a cancelled task to end.
const CANCEL_MS: u64 = 1000;

struct ResidentTask {
    driver: Driver,
    id: u32,
    token: Arc<CompletionToken>,
    _bufs: Vec<AxNpuIoBuf>,
}

impl Task for ResidentTask {
    fn is_done(&self) -> bool {
        self.token.0.load(Ordering::Acquire) != 0
    }

    fn wait(&mut self, limit: Duration) -> Result<(), String> {
        // 0 ms has no limit.
        let limit = u64::try_from(limit.as_millis()).unwrap_or(u64::MAX).max(1);
        let ended = self.token.wait(0, limit);
        if !self.is_done() {
            let _ = unsafe { (self.driver.0.api.cancel_task)(self.id) };
            if self.token.wait(0, CANCEL_MS).is_err() && !self.is_done() {
                lock(&self.driver.0.stuck).push(self.token.clone());
            }
        }
        ended
    }
}

/// Handle to the AX8860P async NPU runtime and CMM allocator.
#[derive(Clone)]
pub struct Driver(Arc<State>);

impl Driver {
    pub fn open(ordinal: usize) -> Result<Self, String> {
        need(ordinal == 0, "AX8860P ordinal unavailable")?;
        let api = api()?;
        let (zv, zp, _) = raw_alloc(api, 64, false)?;
        let aligned = need(zp != 0 && (zp & 0x1f) == 0, "zero block is not aligned");
        let sid = aligned.and_then(|()| create_stream(api)).inspect_err(|_| {
            let _ = unsafe { (api.free)(zp, zv as *mut c_void) };
        })?;
        unsafe { write_bytes(zv as *mut u8, 0, 64) };
        Ok(Self(Arc::new(State {
            api,
            allocs: Mutex::default(),
            zero: (zv, zp),
            queue: PendingQueue::new(Some(sid), 200, 30_000),
            stuck: Mutex::default(),
        })))
    }

    pub fn set_wait_tuning(&self, spin_us: u64, timeout_ms: u64) {
        let mut q = lock(&self.0.queue.inner);
        (q.spin_us, q.timeout_ms) = (spin_us, timeout_ms);
    }

    pub fn alloc_cmm(&self, sz: usize, cached: bool) -> Result<u64, String> {
        let (vir, phy, size) = raw_alloc(self.0.api, sz, cached)?;
        lock(&self.0.allocs).insert(vir, CmmBlock(phy, size, cached));
        Ok(vir)
    }

    pub fn free_cmm(&self, ptr: u64) {
        let _ = self.0.drain(false);
        if self.0.is_stuck() {
            return;
        }
        if let Some(CmmBlock(phy, _, _)) = lock(&self.0.allocs).remove(&ptr) {
            let _ = unsafe { (self.0.api.free)(phy, ptr as *mut c_void) };
        }
    }

    pub fn cache_op(
        &self,
        vir: u64,
        sz: usize,
        flush: bool,
        only_cached: bool,
    ) -> Result<(), String> {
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
        let f = f.ok_or_else(|| format!("{op} unavailable"))?;
        check(unsafe { f(phy, vir as *mut c_void, sz as u64) }, op)
    }

    pub fn resolve_span(&self, vir: u64, size: usize) -> Result<(u64, usize), String> {
        let CmmBlock(phy, avail, _) = resolve_cmm(&lock(&self.0.allocs), vir, size)?;
        Ok((phy, avail))
    }

    pub fn phys_addr(&self, vir: u64) -> Result<u64, String> {
        Ok(self.resolve_span(vir, 0)?.0)
    }

    pub fn load_neu(&self, neu: &[u8]) -> Result<KernelHandle, String> {
        self.load_neu_shaped(neu, None)
    }

    pub fn load_axmodel(&self, bytes: &[u8]) -> Result<KernelHandle, String> {
        need(!bytes.is_empty(), "axmodel payload empty")?;
        let s = npu_tinyc::axmodel::find_dot_neu_span(bytes)?;
        self.load_neu(&bytes[s.offset..s.offset + s.len])
    }

    fn load_module(&self, module: &npu_tinyc::asm::Module) -> Result<KernelHandle, String> {
        let c = npu_tinyc::asm::write_axmodel(module)?;
        let s = npu_tinyc::axmodel::find_dot_neu_span(&c)?;
        let mut shapes = ShapeMap::new();
        for a in module.inputs.iter().chain(&module.outputs) {
            shapes.insert(a.name.clone(), a.shape.iter().map(|&d| d as i32).collect());
        }
        self.load_neu_shaped(&c[s.offset..s.offset + s.len], Some(&shapes))
    }

    /// Compiles a `.axk` kernel with `name=value` definitions.
    pub fn compile_axk(&self, kernel: &Source, defines: &[&str]) -> Result<KernelHandle, String> {
        self.load_module(&kernel.module(defines)?)
    }

    /// Keeps a kernel with a `resident` block on the device.
    pub fn resident(
        &self,
        source: &Source,
        defines: &[&str],
        stay: Stay,
    ) -> Result<Session, String> {
        let defines = [defines, &["command_chain=1"]].concat();
        let module = source.module(&defines)?;
        self.resident_module(&module, source.commands(&defines)?, stay)
    }

    /// `module` has a `resident` block with these `commands`.
    pub fn resident_module(
        &self,
        module: &npu_tinyc::asm::Module,
        commands: Commands,
        stay: Stay,
    ) -> Result<Session, String> {
        let host = ResidentKernel {
            kernel: self.load_module(module)?,
            stream: create_stream(self.0.api)?,
            driver: self.clone(),
        };
        Session::new(Arc::new(host), commands, module.cores.len(), stay)
    }

    pub fn compile_asm(&self, source: &str) -> Result<KernelHandle, String> {
        let m = npu_tinyc::asm::parse(source)?;
        self.load_module(&m)
    }

    fn load_neu_shaped(
        &self,
        neu: &[u8],
        shapes: Option<&ShapeMap>,
    ) -> Result<KernelHandle, String> {
        need(!neu.is_empty(), "neu payload empty")?;
        let (api, mut h) = (self.0.api, 0u32);
        let len = u32::try_from(neu.len()).map_err(|_| "neu > u32".to_string())?;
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
        Ok(KernelHandle(Arc::new(model)))
    }

    pub fn resolve_io(
        &self,
        k: &KernelHandle,
        ins: &[u64],
        outs: &[u64],
    ) -> Result<Vec<AxNpuIoBuf>, String> {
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
            let req = usize::try_from(min_b).map_err(|_| "io size overflow".to_string())?;
            let vir = if is_in { ins[idx] } else { outs[idx] };
            let CmmBlock(phy, avail, _) = resolve_cmm(&allocs, vir, req)?;
            need(phy != 0 && (phy & 0x1f) == 0, "unaligned io phy addr")?;
            bufs.push(AxNpuIoBuf(phy, vir as *mut c_void, avail as u64));
        }
        Ok(bufs)
    }

    pub fn submit_batch(&self, steps: Vec<(KernelHandle, Vec<AxNpuIoBuf>)>) -> Result<(), String> {
        if steps.is_empty() {
            return Ok(());
        }
        let mut q = lock(&self.0.queue.inner);
        let attr = AxNpuTaskAttr(
            0,
            0,
            q.stream.ok_or_else(|| "stream closed".to_string())?,
            0,
        );
        for (k, bufs) in steps {
            let (tid, tok) = create_task(self.0.api, &k, &bufs, &attr)?;
            q.tasks.push(((k, bufs), tid, tok));
            self.0.queue.pending.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    pub fn enqueue(&self, k: &KernelHandle, ins: &[u64], outs: &[u64]) -> Result<(), String> {
        let bufs = self.resolve_io(k, ins, outs)?;
        self.submit_batch(vec![(k.clone(), bufs)])
    }

    pub fn drain(&self, close: bool) -> Result<(), String> {
        self.0.drain(close)
    }

    pub fn drain_failures(&self) -> u64 {
        self.0.queue.drain_failures()
    }

    pub fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), String> {
        self.host_write(ptr, b.len(), |d| unsafe {
            copy_nonoverlapping(b.as_ptr(), d, b.len())
        })
    }

    pub fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), String> {
        if !b.is_empty() {
            self.0.drain(false)?;
            self.cache_op(ptr, b.len(), false, true)?;
            unsafe { copy_nonoverlapping(ptr as *const u8, b.as_mut_ptr(), b.len()) };
        }
        Ok(())
    }

    pub fn zero(&self, ptr: u64, size: usize) -> Result<(), String> {
        self.host_write(ptr, size, |d| unsafe { write_bytes(d, 0, size) })
    }

    pub fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), String> {
        if n > 0 && dst != src {
            self.0.drain(false)?;
            self.cache_op(src, n, false, true)?;
            self.host_write(dst, n, |d| unsafe { copy(src as *const u8, d, n) })?;
        }
        Ok(())
    }

    fn host_write(&self, ptr: u64, n: usize, f: impl FnOnce(*mut u8)) -> Result<(), String> {
        if n > 0 {
            self.0.drain(false)?;
            self.resolve_span(ptr, n)?;
            f(ptr as *mut u8);
            self.cache_op(ptr, n, true, true)?;
        }
        Ok(())
    }
}
