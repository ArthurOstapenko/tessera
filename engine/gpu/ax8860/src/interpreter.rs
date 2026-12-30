//! Asynchronous AX8860P NPU stream scheduler over `libax_interpreter.so`.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::size_of;
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use tessera_gpukit::ax8860::{Context, IoSpec};

const SYS_LIBS: &[&str] = &["/opt/lib/libax_sys.so", "libax_sys.so"];
const INTERP_LIBS: &[&str] = &["/opt/lib/libax_interpreter.so", "libax_interpreter.so"];

#[repr(C)]
struct AxNpuIoMeta {
    name: *const c_char,
    size: u64,
    offset: u64,
    io_type: u32,
    mem_type: u32,
    flags: u8,
    _pad: [u8; 15],
}

#[repr(C)]
struct AxNpuIoInfo {
    io_meta: *const AxNpuIoMeta,
    io_num: u32,
    _pad0: u32,
    io_meta_copy: *const AxNpuIoMeta,
    io_num_copy: u32,
    _pad1: u32,
    io_specs: *const c_void,
    _reserved: u64,
    total_specs: u32,
    specs_off: u32,
    input_num: u32,
    input_off: u32,
    output_num: u32,
    output_off: u32,
    swap_num: u32,
    swap_off: u32,
    param_num: u32,
    param_off: u32,
    shared_num: u32,
    shared_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxNpuStreamAttr {
    priority: u8,
    stream_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AxNpuStreamId {
    id: u16,
    priority: u8,
    stream_type: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxNpuIoBuf {
    phy_addr: u64,
    vir_addr: *mut c_void,
    size: u64,
}

type AxNpuTaskFinishCb = unsafe extern "C" fn(
    handle: u32,
    task_id: u32,
    thread_idx: u32,
    status: i32,
    user_data: *mut c_void,
);

#[repr(C)]
struct AxNpuTask {
    io_bufs: *const AxNpuIoBuf,
    io_count: u32,
    _pad: u32,
    finish_cb: Option<AxNpuTaskFinishCb>,
    user_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxNpuTaskAttr {
    reserved0: u32,
    priority: u32,
    stream_id: AxNpuStreamId,
    reserved1: u32,
}

const _: () = assert!(size_of::<AxNpuIoMeta>() == 0x30);
const _: () = assert!(size_of::<AxNpuIoInfo>() == 0x60);
const _: () = assert!(size_of::<AxNpuStreamAttr>() == 0x02);
const _: () = assert!(size_of::<AxNpuStreamId>() == 0x04);
const _: () = assert!(size_of::<AxNpuIoBuf>() == 0x18);
const _: () = assert!(size_of::<AxNpuTask>() == 0x20);
const _: () = assert!(size_of::<AxNpuTaskAttr>() == 0x10);

type MemCacheFn = unsafe extern "C" fn(u64, *mut c_void, u64) -> c_int;
type NpuInitWithAttrFn = unsafe extern "C" fn(*const c_void) -> c_int;
type NpuCreateHandleFn = unsafe extern "C" fn(*mut u32, *const c_void, u32, *const c_void) -> c_int;
type NpuDestroyHandleFn = unsafe extern "C" fn(u32) -> c_int;
type NpuGetIoInfoFn = unsafe extern "C" fn(u32) -> *const AxNpuIoInfo;
type NpuCreateStreamFn = unsafe extern "C" fn(*const AxNpuStreamAttr, *mut AxNpuStreamId) -> c_int;
type NpuDestroyStreamFn = unsafe extern "C" fn(*const AxNpuStreamId) -> c_int;
type NpuCreateTaskFn =
    unsafe extern "C" fn(u32, *const AxNpuTask, *const AxNpuTaskAttr, *mut u32) -> c_int;
type NpuCancelTaskFn = unsafe extern "C" fn(u32) -> c_int;

/// Wait strategy when synchronizing on an asynchronous NPU completion token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitMode {
    /// Tight CPU spin loop for lowest wakeup latency.
    Spin,
    /// Spin for `spin_us` microseconds, then yield to the OS scheduler.
    Hybrid { spin_us: u64 },
    /// Yield immediately on each poll iteration.
    Yield,
}

impl WaitMode {
    /// Parses a wait mode string (`spin`, `yield`, or `hybrid:<us>`).
    pub(crate) fn parse(spec: &str) -> Result<Self, String> {
        if spec.eq_ignore_ascii_case("spin") {
            return Ok(Self::Spin);
        }
        if spec.eq_ignore_ascii_case("yield") {
            return Ok(Self::Yield);
        }
        if let Some(rest) = spec.strip_prefix("hybrid:") {
            let us: u64 = rest
                .parse()
                .map_err(|e| format!("invalid hybrid spin microseconds {rest:?}: {e}"))?;
            return Ok(Self::Hybrid { spin_us: us });
        }
        Err(format!(
            "invalid wait mode {spec:?} (expected spin, yield, or hybrid:<us>)"
        ))
    }
}

/// Reusable cache-line-aligned completion flag signaled by `npu_task_complete_thread`.
#[repr(C, align(64))]
pub(crate) struct CompletionToken {
    done: AtomicU32,
    status: AtomicI32,
}

impl Default for CompletionToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CompletionToken {
    pub(crate) const fn new() -> Self {
        Self {
            done: AtomicU32::new(0),
            status: AtomicI32::new(0),
        }
    }

    #[inline]
    fn reset(&self) {
        self.status.store(0, Ordering::Relaxed);
        self.done.store(0, Ordering::Release);
    }

    /// Waits until completion or timeout.
    pub(crate) fn wait(&self, mode: WaitMode, timeout_ms: u64) -> Result<(), String> {
        if self.done.load(Ordering::Acquire) != 0 {
            return self.check_status();
        }
        let start = Instant::now();
        let timeout = Duration::from_millis(timeout_ms.max(1));
        let mut iter = 0u32;
        while self.done.load(Ordering::Acquire) == 0 {
            match mode {
                WaitMode::Spin => std::hint::spin_loop(),
                WaitMode::Yield => std::thread::yield_now(),
                WaitMode::Hybrid { spin_us } => {
                    if (iter & 63) == 0 && start.elapsed().as_micros() as u64 >= spin_us {
                        std::thread::yield_now();
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }
            iter = iter.wrapping_add(1);
            if (iter & 4095) == 0 && start.elapsed() >= timeout {
                return Err(format!("AX_NPU async task timed out after {timeout_ms} ms"));
            }
        }
        self.check_status()
    }

    #[inline]
    fn check_status(&self) -> Result<(), String> {
        let st = self.status.load(Ordering::Relaxed);
        if st == 0 {
            Ok(())
        } else {
            Err(format!("AX_NPU task failed with status {st:#x}"))
        }
    }
}

unsafe extern "C" fn on_task_finish(
    _handle: u32,
    _task_id: u32,
    _thread_idx: u32,
    status: i32,
    user_data: *mut c_void,
) {
    if !user_data.is_null() {
        let tok = unsafe { &*(user_data as *const CompletionToken) };
        tok.status.store(status, Ordering::Relaxed);
        tok.done.store(1, Ordering::Release);
    }
}

/// Extracted `.neu` FlatBuffer and tensor shapes.
pub(crate) struct ExtractedNeu {
    pub(crate) neu: Vec<u8>,
    pub(crate) input_shapes: HashMap<String, Vec<i32>>,
    pub(crate) output_shapes: HashMap<String, Vec<i32>>,
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let b = buf[*pos];
        *pos += 1;
        val |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("protobuf varint overflow".to_string());
        }
    }
    Err("truncated protobuf varint".to_string())
}

type ProtoField<'a> = (u32, u8, &'a [u8]);

fn next_field<'a>(buf: &'a [u8], pos: &mut usize) -> Result<Option<ProtoField<'a>>, String> {
    if *pos >= buf.len() {
        return Ok(None);
    }
    let tag = read_varint(buf, pos)?;
    let field = (tag >> 3) as u32;
    let wire = (tag & 7) as u8;
    let start = *pos;
    match wire {
        0 => {
            let _ = read_varint(buf, pos)?;
            Ok(Some((field, wire, &buf[start..*pos])))
        }
        1 => {
            if *pos + 8 > buf.len() {
                return Err("truncated fixed64 field".to_string());
            }
            *pos += 8;
            Ok(Some((field, wire, &buf[start..*pos])))
        }
        2 => {
            let len = read_varint(buf, pos)? as usize;
            if *pos + len > buf.len() {
                return Err("truncated length-delimited field".to_string());
            }
            let slice = &buf[*pos..*pos + len];
            *pos += len;
            Ok(Some((field, wire, slice)))
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err("truncated fixed32 field".to_string());
            }
            *pos += 4;
            Ok(Some((field, wire, &buf[start..*pos])))
        }
        other => Err(format!("unsupported protobuf wire type {other}")),
    }
}

fn parse_value_info(buf: &[u8]) -> Result<Option<(String, Vec<i32>)>, String> {
    let mut name = String::new();
    let mut shape = Vec::new();
    let mut pos = 0usize;
    while let Some((f, w, data)) = next_field(buf, &mut pos)? {
        if f == 1 && w == 2 {
            name = String::from_utf8_lossy(data).into_owned();
        } else if f == 2 && w == 2 {
            let mut tpos = 0usize;
            while let Some((tf, tw, tdata)) = next_field(data, &mut tpos)? {
                if tf == 1 && tw == 2 {
                    let mut spos = 0usize;
                    while let Some((sf, sw, sdata)) = next_field(tdata, &mut spos)? {
                        if sf == 2 && sw == 2 {
                            let mut dpos = 0usize;
                            while let Some((df, dw, ddata)) = next_field(sdata, &mut dpos)? {
                                if df == 1 && dw == 2 {
                                    let mut vpos = 0usize;
                                    let mut dim_val = 0i32;
                                    while let Some((vf, vw, vdata)) = next_field(ddata, &mut vpos)?
                                    {
                                        if vf == 1 && vw == 0 {
                                            let mut vp = 0usize;
                                            dim_val = read_varint(vdata, &mut vp)? as i32;
                                        }
                                    }
                                    shape.push(dim_val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if name.is_empty() {
        Ok(None)
    } else {
        Ok(Some((name, shape)))
    }
}

/// Extracts the embedded `.neu` FlatBuffer and tensor shapes.
pub(crate) fn extract_neu(container_bytes: &[u8]) -> Result<ExtractedNeu, String> {
    let mut input_shapes = HashMap::new();
    let mut output_shapes = HashMap::new();
    let mut neu: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    while let Some((f, w, data)) = next_field(container_bytes, &mut pos)? {
        if f != 7 || w != 2 {
            continue;
        }
        let mut gpos = 0usize;
        while let Some((gf, gw, gdata)) = next_field(data, &mut gpos)? {
            if gw != 2 {
                continue;
            }
            if gf == 11 {
                if let Some((name, shape)) = parse_value_info(gdata)? {
                    input_shapes.insert(name, shape);
                }
            } else if gf == 12 {
                if let Some((name, shape)) = parse_value_info(gdata)? {
                    output_shapes.insert(name, shape);
                }
            } else if gf == 5 {
                let mut tpos = 0usize;
                let mut name = "";
                let mut raw: Option<&[u8]> = None;
                while let Some((tf, tw, tdata)) = next_field(gdata, &mut tpos)? {
                    if tf == 8 && tw == 2 {
                        name = std::str::from_utf8(tdata).unwrap_or("");
                    } else if tf == 9 && tw == 2 {
                        raw = Some(tdata);
                    }
                }
                if (name.ends_with("_dot_neu") || name.ends_with(".neu"))
                    && let Some(bytes) = raw
                {
                    neu = Some(bytes.to_vec());
                }
            }
        }
    }
    let neu = neu.ok_or_else(|| "container missing embedded .neu tensor".to_string())?;
    Ok(ExtractedNeu {
        neu,
        input_shapes,
        output_shapes,
    })
}

fn dlopen_first(names: &[&str], flags: c_int) -> Result<*mut c_void, String> {
    for &name in names {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let handle = unsafe { libc::dlopen(cname.as_ptr(), flags) };
        if !handle.is_null() {
            return Ok(handle);
        }
    }
    let err = unsafe {
        let p = libc::dlerror();
        if p.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(format!("dlopen failed for {names:?}: {err}"))
}

unsafe fn dlsym_fn<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let ptr = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

/// Process-wide handle to `libax_interpreter.so` and `libax_sys.so` cache ops.
pub(crate) struct InterpreterRuntime {
    mflush_cache: MemCacheFn,
    minvalidate_cache: MemCacheFn,
    create_handle: NpuCreateHandleFn,
    destroy_handle: NpuDestroyHandleFn,
    get_io_info: NpuGetIoInfoFn,
    create_stream: NpuCreateStreamFn,
    destroy_stream: NpuDestroyStreamFn,
    create_task: NpuCreateTaskFn,
    cancel_task: NpuCancelTaskFn,
}

unsafe impl Send for InterpreterRuntime {}
unsafe impl Sync for InterpreterRuntime {}

impl InterpreterRuntime {
    /// Initializes `libax_sys.so` and `libax_interpreter.so` once.
    pub(crate) fn global() -> Result<&'static Self, String> {
        static RT: OnceLock<Result<InterpreterRuntime, String>> = OnceLock::new();
        RT.get_or_init(Self::open).as_ref().map_err(Clone::clone)
    }

    fn open() -> Result<Self, String> {
        let sys = dlopen_first(SYS_LIBS, libc::RTLD_NOW | libc::RTLD_GLOBAL)?;
        let interp = dlopen_first(INTERP_LIBS, libc::RTLD_NOW | libc::RTLD_LOCAL)?;
        unsafe {
            let mflush_cache: MemCacheFn = dlsym_fn(sys, "AX_SYS_MflushCache")?;
            let minvalidate_cache: MemCacheFn = dlsym_fn(sys, "AX_SYS_MinvalidateCache")?;
            let init_with_attr: NpuInitWithAttrFn = dlsym_fn(interp, "AX_NPU_Init_with_attr")?;
            let create_handle: NpuCreateHandleFn = dlsym_fn(interp, "AX_NPU_Create_handle")?;
            let destroy_handle: NpuDestroyHandleFn = dlsym_fn(interp, "AX_NPU_Destroy_handle")?;
            let get_io_info: NpuGetIoInfoFn = dlsym_fn(interp, "AX_NPU_Get_io_info")?;
            let create_stream: NpuCreateStreamFn = dlsym_fn(interp, "AX_NPU_Create_stream")?;
            let destroy_stream: NpuDestroyStreamFn = dlsym_fn(interp, "AX_NPU_Destroy_stream")?;
            let create_task: NpuCreateTaskFn = dlsym_fn(interp, "AX_NPU_Create_task")?;
            let cancel_task: NpuCancelTaskFn = dlsym_fn(interp, "AX_NPU_Cancel_task")?;

            let rc = init_with_attr(std::ptr::null());
            if rc != 0 {
                return Err(format!("AX_NPU_Init_with_attr failed: {rc:#x}"));
            }
            Ok(Self {
                mflush_cache,
                minvalidate_cache,
                create_handle,
                destroy_handle,
                get_io_info,
                create_stream,
                destroy_stream,
                create_task,
                cancel_task,
            })
        }
    }

    /// Flushes dirty CPU cache lines without locking.
    #[inline]
    pub(crate) fn flush_cache_phy(&self, phy: u64, vir: u64, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.mflush_cache)(phy, vir as *mut c_void, bytes as u64) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("AX_SYS_MflushCache failed: {rc:#x}"))
        }
    }

    /// Invalidates CPU cache lines without locking.
    #[inline]
    pub(crate) fn invalidate_cache_phy(
        &self,
        phy: u64,
        vir: u64,
        bytes: usize,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = unsafe { (self.minvalidate_cache)(phy, vir as *mut c_void, bytes as u64) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("AX_SYS_MinvalidateCache failed: {rc:#x}"))
        }
    }

    /// Loads a compiled kernel container via its embedded `.neu`.
    pub(crate) fn load_compiled(
        &'static self,
        container_bytes: &[u8],
    ) -> Result<InterpModel, String> {
        let extracted = extract_neu(container_bytes)?;
        self.load_neu_parts(
            &extracted.neu,
            &extracted.input_shapes,
            &extracted.output_shapes,
        )
    }

    /// Loads a raw `.neu` FlatBuffer directly into `libax_interpreter.so`.
    pub(crate) fn load_neu(&'static self, neu: &[u8]) -> Result<InterpModel, String> {
        let empty = HashMap::new();
        self.load_neu_parts(neu, &empty, &empty)
    }

    fn load_neu_parts(
        &'static self,
        neu: &[u8],
        input_shapes: &HashMap<String, Vec<i32>>,
        output_shapes: &HashMap<String, Vec<i32>>,
    ) -> Result<InterpModel, String> {
        let neu_len =
            u32::try_from(neu.len()).map_err(|_| "embedded .neu exceeds u32 length".to_string())?;
        let mut handle = 0u32;
        let rc = unsafe {
            (self.create_handle)(&mut handle, neu.as_ptr().cast(), neu_len, std::ptr::null())
        };
        if rc != 0 {
            return Err(format!("AX_NPU_Create_handle failed: {rc:#x}"));
        }
        let info_ptr = unsafe { (self.get_io_info)(handle) };
        if info_ptr.is_null() {
            unsafe {
                let _ = (self.destroy_handle)(handle);
            }
            return Err("AX_NPU_Get_io_info returned null".to_string());
        }
        let info = unsafe { &*info_ptr };
        let io_num = info.io_num as usize;
        let metas = unsafe { std::slice::from_raw_parts(info.io_meta, io_num) };

        let mut layout = Vec::with_capacity(io_num);
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        for meta in metas {
            let name = if meta.name.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(meta.name) }
                    .to_string_lossy()
                    .into_owned()
            };
            if meta.io_type == 0 && name.ends_with("_offset") && meta.size == 4 {
                layout.push(IoBindingSlot::ZeroOffset);
            } else if meta.io_type == 0 {
                let idx = inputs.len();
                let shape = input_shapes.get(&name).cloned().unwrap_or_default();
                inputs.push(IoSpec {
                    name,
                    bytes: meta.size,
                    shape,
                });
                layout.push(IoBindingSlot::Input {
                    index: idx,
                    min_bytes: meta.size,
                });
            } else {
                let idx = outputs.len();
                let shape = output_shapes.get(&name).cloned().unwrap_or_default();
                outputs.push(IoSpec {
                    name,
                    bytes: meta.size,
                    shape,
                });
                layout.push(IoBindingSlot::Output {
                    index: idx,
                    min_bytes: meta.size,
                });
            }
        }

        Ok(InterpModel {
            rt: self,
            handle,
            inputs,
            outputs,
            layout,
        })
    }

    /// Creates an NPU execution stream with priority `0..=2`.
    pub(crate) fn create_stream(&'static self, priority: u8) -> Result<NpuStream, String> {
        if priority > 2 {
            return Err(format!(
                "invalid stream priority {priority} (must be 0..=2)"
            ));
        }
        let attr = AxNpuStreamAttr {
            priority,
            stream_type: 0,
        };
        let mut stream_id = AxNpuStreamId::default();
        let rc = unsafe { (self.create_stream)(&attr, &mut stream_id) };
        if rc != 0 {
            return Err(format!("AX_NPU_Create_stream failed: {rc:#x}"));
        }
        Ok(NpuStream {
            rt: self,
            stream_id,
            priority: u32::from(priority),
        })
    }
}

#[derive(Clone, Copy)]
enum IoBindingSlot {
    ZeroOffset,
    Input { index: usize, min_bytes: u64 },
    Output { index: usize, min_bytes: u64 },
}

/// Loaded `.neu` model handle owned by `libax_interpreter.so`.
pub(crate) struct InterpModel {
    rt: &'static InterpreterRuntime,
    handle: u32,
    inputs: Vec<IoSpec>,
    outputs: Vec<IoSpec>,
    layout: Vec<IoBindingSlot>,
}

impl Drop for InterpModel {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.rt.destroy_handle)(self.handle);
        }
    }
}

impl InterpModel {
    pub(crate) fn inputs(&self) -> &[IoSpec] {
        &self.inputs
    }

    pub(crate) fn outputs(&self) -> &[IoSpec] {
        &self.outputs
    }

    /// Pre-resolves physical CMM addresses into a reusable `PreparedTask`.
    pub(crate) fn prepare(
        &self,
        ctx: &Context,
        inputs: &[u64],
        outputs: &[u64],
        zero_offset_vir: u64,
    ) -> Result<PreparedTask, String> {
        if inputs.len() != self.inputs.len() {
            return Err(format!(
                "input count mismatch: got {}, expected {}",
                inputs.len(),
                self.inputs.len()
            ));
        }
        if outputs.len() != self.outputs.len() {
            return Err(format!(
                "output count mismatch: got {}, expected {}",
                outputs.len(),
                self.outputs.len()
            ));
        }
        let (zero_phy, zero_avail) = ctx
            .resolve_span(zero_offset_vir, 4)
            .map_err(|e| e.to_string())?;
        if zero_phy == 0 || (zero_phy & 0x1f) != 0 {
            return Err(format!("zero offset buffer invalid phy addr {zero_phy:#x}"));
        }

        let mut io_bufs = Vec::with_capacity(self.layout.len());
        let mut input_io_idx = vec![0usize; inputs.len()];

        for (raw_idx, &slot) in self.layout.iter().enumerate() {
            let buf = match slot {
                IoBindingSlot::ZeroOffset => AxNpuIoBuf {
                    phy_addr: zero_phy,
                    vir_addr: zero_offset_vir as *mut c_void,
                    size: zero_avail as u64,
                },
                IoBindingSlot::Input { index, min_bytes } => {
                    let vir = inputs[index];
                    let (phy, avail) = ctx
                        .resolve_span(vir, min_bytes as usize)
                        .map_err(|e| format!("input[{index}] resolve failed: {e}"))?;
                    if phy == 0 || (phy & 0x1f) != 0 {
                        return Err(format!("input[{index}] unaligned phy addr {phy:#x}"));
                    }
                    input_io_idx[index] = raw_idx;
                    AxNpuIoBuf {
                        phy_addr: phy,
                        vir_addr: vir as *mut c_void,
                        size: avail as u64,
                    }
                }
                IoBindingSlot::Output { index, min_bytes } => {
                    let vir = outputs[index];
                    let (phy, avail) = ctx
                        .resolve_span(vir, min_bytes as usize)
                        .map_err(|e| format!("output[{index}] resolve failed: {e}"))?;
                    if phy == 0 || (phy & 0x1f) != 0 {
                        return Err(format!("output[{index}] unaligned phy addr {phy:#x}"));
                    }
                    AxNpuIoBuf {
                        phy_addr: phy,
                        vir_addr: vir as *mut c_void,
                        size: avail as u64,
                    }
                }
            };
            io_bufs.push(buf);
        }

        Ok(PreparedTask {
            handle: self.handle,
            io_bufs,
            input_io_idx,
        })
    }
}

/// Pre-bound NPU task descriptor requiring zero per-launch allocation or lookup.
pub(crate) struct PreparedTask {
    handle: u32,
    io_bufs: Vec<AxNpuIoBuf>,
    input_io_idx: Vec<usize>,
}

impl PreparedTask {
    /// Swaps two bound logical input buffers in O(1).
    #[inline]
    pub(crate) fn swap_inputs(&mut self, idx_a: usize, idx_b: usize) {
        let raw_a = self.input_io_idx[idx_a];
        let raw_b = self.input_io_idx[idx_b];
        self.io_bufs.swap(raw_a, raw_b);
    }
}

/// Asynchronous ordered NPU execution stream.
pub(crate) struct NpuStream {
    rt: &'static InterpreterRuntime,
    stream_id: AxNpuStreamId,
    priority: u32,
}

impl Drop for NpuStream {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.rt.destroy_stream)(&self.stream_id);
        }
    }
}

impl NpuStream {
    #[inline]
    fn task_attr(&self) -> AxNpuTaskAttr {
        AxNpuTaskAttr {
            reserved0: 0,
            priority: self.priority,
            stream_id: self.stream_id,
            reserved1: 0,
        }
    }

    /// Enqueues a silent task for zero-roundtrip chaining.
    #[inline]
    pub(crate) fn enqueue_silent(&self, task: &PreparedTask) -> Result<u32, String> {
        let desc = AxNpuTask {
            io_bufs: task.io_bufs.as_ptr(),
            io_count: task.io_bufs.len() as u32,
            _pad: 0,
            finish_cb: None,
            user_data: null_mut(),
        };
        let attr = self.task_attr();
        let mut task_id = 0u32;
        let rc = unsafe { (self.rt.create_task)(task.handle, &desc, &attr, &mut task_id) };
        if rc == 0 {
            Ok(task_id)
        } else {
            Err(format!("AX_NPU_Create_task (silent) failed: {rc:#x}"))
        }
    }

    /// Enqueues a task and signals `token` on completion.
    #[inline]
    pub(crate) fn enqueue_tracked(
        &self,
        task: &PreparedTask,
        token: &CompletionToken,
    ) -> Result<u32, String> {
        token.reset();
        let desc = AxNpuTask {
            io_bufs: task.io_bufs.as_ptr(),
            io_count: task.io_bufs.len() as u32,
            _pad: 0,
            finish_cb: Some(on_task_finish),
            user_data: (token as *const CompletionToken) as *mut c_void,
        };
        let attr = self.task_attr();
        let mut task_id = 0u32;
        let rc = unsafe { (self.rt.create_task)(task.handle, &desc, &attr, &mut task_id) };
        if rc == 0 {
            Ok(task_id)
        } else {
            Err(format!("AX_NPU_Create_task (tracked) failed: {rc:#x}"))
        }
    }

    /// Submits tasks back-to-back, tracking only the final task.
    pub(crate) fn submit_chain(
        &self,
        tasks: &[&PreparedTask],
        token: &CompletionToken,
    ) -> Result<u32, String> {
        let Some((last, prefix)) = tasks.split_last() else {
            return Err("submit_chain requires at least one task".to_string());
        };
        for &t in prefix {
            let _ = self.enqueue_silent(t)?;
        }
        self.enqueue_tracked(last, token)
    }

    /// Cancels an in-flight task by ID.
    pub(crate) fn cancel_task(&self, task_id: u32) -> i32 {
        unsafe { (self.rt.cancel_task)(task_id) }
    }
}
