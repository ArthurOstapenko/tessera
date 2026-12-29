//! CUDA backend. libcuda and NVRTC load at runtime with dlopen.

mod context;
#[cfg(test)]
mod context_test;
pub mod driver;

pub use crate::launch::{KernelArgs, launch_1d};
pub use context::{Context, ContextConfig, Kernel, compile_ptx_with, nvrtc_version};

crate::device::backend_api!(Context);

use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::api::{Api, Handle, Kind, LaunchSpec, Remap};
use driver::Driver;

pub(super) fn has_stranded() -> bool {
    STRANDED_COUNT.load(Ordering::Acquire) > 0
}

static STRANDED: OnceLock<Mutex<Vec<driver::StrandedSpan>>> = OnceLock::new();
static STRANDED_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Retains spans whose shutdown teardown failed for later retry.
pub(super) fn retain_stranded(items: Vec<driver::StrandedSpan>) {
    let mut list = STRANDED
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    list.extend(items);
    STRANDED_COUNT.store(list.len(), Ordering::Release);
}

pub(super) fn retry_global_stranded(vmm: &HostNumaVmm<'_>) {
    if STRANDED_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(lock) = STRANDED.get() {
        let mut list = lock.lock().unwrap_or_else(|e| e.into_inner());
        driver::retry_stranded(vmm, &mut list);
        STRANDED_COUNT.store(list.len(), Ordering::Release);
    }
}

/// CUDA VMM adapter for host-NUMA pinned allocations.
pub(super) struct HostNumaVmm<'a> {
    pub(super) driver: &'a Driver,
    pub(super) table: &'static driver::VmmTable,
    pub(super) streams: &'a [usize],
    pub(super) can_sync: bool,
}

impl HostNumaVmm<'_> {
    fn prop(numa_id: c_int) -> driver::MemAllocationProp {
        driver::MemAllocationProp {
            kind: driver::CU_MEM_ALLOCATION_TYPE_PINNED,
            handle_types: driver::CU_MEM_HANDLE_TYPE_NONE,
            location: driver::MemLocation {
                kind: driver::CU_MEM_LOCATION_TYPE_HOST_NUMA,
                id: numa_id,
            },
            win32_metadata: std::ptr::null_mut(),
            alloc_flags: [0; 8],
        }
    }
}

impl driver::HostVmm for HostNumaVmm<'_> {
    fn granularity(&self, numa_id: c_int) -> driver::Granule {
        let mut gran = 0usize;
        let prop = Self::prop(numa_id);
        let rc = unsafe {
            (self.table.cu_mem_granularity)(
                &mut gran,
                &prop,
                driver::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        match rc {
            driver::CUDA_SUCCESS if gran > 0 => driver::Granule::Size(gran),
            driver::CUDA_ERROR_NOT_SUPPORTED | driver::CUDA_ERROR_INVALID_VALUE => {
                driver::Granule::Unsupported
            }
            _ => driver::Granule::Failed,
        }
    }

    fn create(&self, size: usize, numa_id: c_int) -> Option<u64> {
        let mut handle = 0u64;
        let prop = Self::prop(numa_id);
        let rc = unsafe { (self.table.cu_mem_create)(&mut handle, size, &prop, 0) };
        (rc == driver::CUDA_SUCCESS).then_some(handle)
    }

    fn reserve(&self, size: usize, align: usize) -> Option<u64> {
        let mut va = 0u64;
        let rc = unsafe { (self.table.cu_mem_reserve)(&mut va, size, align, 0, 0) };
        (rc == driver::CUDA_SUCCESS && va != 0).then_some(va)
    }

    fn map(&self, va: u64, size: usize, handle: u64) -> bool {
        unsafe { (self.table.cu_mem_map)(va, size, 0, handle, 0) == driver::CUDA_SUCCESS }
    }

    fn set_access(&self, va: u64, size: usize, device: c_int, numa_id: c_int) -> bool {
        let acc = [
            driver::MemAccessDesc {
                location: driver::MemLocation {
                    kind: driver::CU_MEM_LOCATION_TYPE_DEVICE,
                    id: device,
                },
                flags: driver::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            },
            driver::MemAccessDesc {
                location: driver::MemLocation {
                    kind: driver::CU_MEM_LOCATION_TYPE_HOST_NUMA,
                    id: numa_id,
                },
                flags: driver::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            },
        ];
        unsafe {
            (self.table.cu_mem_set_access)(va, size, acc.as_ptr(), acc.len())
                == driver::CUDA_SUCCESS
        }
    }

    fn can_sync(&self) -> bool {
        self.can_sync && self.driver.streams_not_capturing(self.streams)
    }

    fn record_fences(&self) -> driver::Fences {
        if !self.can_sync() {
            return driver::Fences::Unavailable;
        }
        let mut events = Vec::new();
        let all =
            std::iter::once(std::ptr::null_mut()).chain(self.streams.iter().map(|&s| s as Handle));
        for stream in all {
            if unsafe { (self.driver.cu_stream_query)(stream) } == driver::CUDA_SUCCESS {
                continue;
            }
            let mut ev: Handle = std::ptr::null_mut();
            let rc =
                unsafe { (self.driver.cu_event_create)(&mut ev, driver::CU_EVENT_DISABLE_TIMING) };
            if rc != driver::CUDA_SUCCESS || ev.is_null() {
                for e in events {
                    self.destroy_event(e);
                }
                return driver::Fences::Unavailable;
            }
            if unsafe { (self.driver.cu_event_record)(ev, stream) } != driver::CUDA_SUCCESS {
                unsafe { (self.driver.cu_event_destroy)(ev) };
                for e in events {
                    self.destroy_event(e);
                }
                return driver::Fences::Unavailable;
            }
            let done = unsafe { (self.driver.cu_event_query)(ev) } == driver::CUDA_SUCCESS
                && unsafe { (self.driver.cu_event_destroy)(ev) } == driver::CUDA_SUCCESS;
            if !done {
                events.push(ev as usize);
            }
        }
        driver::Fences::Ready(events)
    }

    fn poll_event(&self, ev: usize) -> bool {
        unsafe {
            (self.driver.cu_event_query)(ev as Handle) == driver::CUDA_SUCCESS
                && (self.driver.cu_event_destroy)(ev as Handle) == driver::CUDA_SUCCESS
        }
    }

    fn destroy_event(&self, ev: usize) {
        unsafe { (self.driver.cu_event_destroy)(ev as Handle) };
    }

    fn poll_stream(&self, stream: usize) -> bool {
        unsafe {
            (self.driver.cu_stream_query)(stream as Handle) == driver::CUDA_SUCCESS
                && (self.driver.cu_stream_destroy)(stream as Handle) == driver::CUDA_SUCCESS
        }
    }

    fn destroy_stream(&self, stream: usize) {
        unsafe { (self.driver.cu_stream_destroy)(stream as Handle) };
    }

    fn unmap(&self, va: u64, size: usize) -> bool {
        unsafe { (self.table.cu_mem_unmap)(va, size) == driver::CUDA_SUCCESS }
    }

    fn free_va(&self, va: u64, size: usize) -> bool {
        unsafe { (self.table.cu_mem_addr_free)(va, size) == driver::CUDA_SUCCESS }
    }

    fn release(&self, handle: u64) -> bool {
        unsafe { (self.table.cu_mem_release)(handle) == driver::CUDA_SUCCESS }
    }
}

#[repr(C)]
struct KernelNodeParams {
    func: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared_bytes: u32,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
}
const _: () = assert!(std::mem::size_of::<KernelNodeParams>() == 56);

type TrackedNode = (Handle, Kernel, ([u32; 3], [u32; 3], u32), KernelArgs);

/// Captured template graph and KV kernel nodes for rebinding.
pub(super) struct GraphRebind {
    api: &'static Driver,
    graph: Handle,
    spans: Vec<(u64, u64)>,
    nodes: Vec<TrackedNode>,
}
unsafe impl Send for GraphRebind {}
unsafe impl Sync for GraphRebind {}
impl Drop for GraphRebind {
    fn drop(&mut self) {
        if !self.graph.is_null() {
            self.api.destroy(Kind::Graph, self.graph);
        }
    }
}

struct CaptureTrack {
    spans: Vec<(u64, u64)>,
    nodes: Vec<TrackedNode>,
    seen: HashSet<usize>,
    ok: bool,
}
thread_local! {
    static CAPTURE_TRACK: RefCell<Option<CaptureTrack>> = const { RefCell::new(None) };
}

fn in_spans(ptr: u64, spans: &[(u64, u64)]) -> bool {
    spans.iter().any(|&(lo, hi)| ptr >= lo && ptr < hi)
}

pub(super) fn begin_track(spans: &[(u64, u64)], l2_ptr: u64) {
    let ok = l2_ptr == 0 || !in_spans(l2_ptr, spans);
    let tr = (!spans.is_empty()).then(|| CaptureTrack {
        spans: spans.to_vec(),
        nodes: vec![],
        seen: HashSet::new(),
        ok,
    });
    CAPTURE_TRACK.with(|c| *c.borrow_mut() = tr);
}

pub(super) fn record_launch(
    drv: &Driver,
    k: &Kernel,
    s: LaunchSpec,
    args: &KernelArgs,
    tma: bool,
    l2: u64,
) {
    CAPTURE_TRACK.with(|c| {
        let mut slot = c.borrow_mut();
        let Some(tr) = slot.as_mut().filter(|t| t.ok) else {
            return;
        };
        let touches = args.has_ptr_in(&tr.spans);
        if (l2 != 0 && in_spans(l2, &tr.spans)) || (touches && tma) {
            tr.ok = false;
            return;
        }
        let (mut st, mut deps, mut n) = (0, std::ptr::null(), 0);
        let (n0, n1) = (std::ptr::null_mut(), std::ptr::null_mut());
        let rc = unsafe {
            (drv.cu_stream_get_capture_info)(s.stream, &mut st, n0, n1, &mut deps, &mut n)
        };
        if rc != driver::CUDA_SUCCESS || st != 1 || n != 1 || deps.is_null() {
            tr.ok = false;
            return;
        }
        let node = unsafe { *deps };
        tr.seen.insert(node as usize);
        if touches {
            tr.nodes.push((
                node,
                k.clone(),
                (s.grid, s.block, s.shared_bytes),
                args.clone(),
            ));
        }
    });
}

pub(super) fn finish_track(api: &'static Driver, graph: Handle) -> Option<GraphRebind> {
    let tr = CAPTURE_TRACK.with(|c| c.borrow_mut().take())?;
    if !tr.ok || graph.is_null() {
        return None;
    }
    let (mut n, ok) = (0usize, driver::CUDA_SUCCESS);
    let mut ns = (unsafe { (api.cu_graph_get_nodes)(graph, std::ptr::null_mut(), &mut n) } == ok)
        .then(|| vec![std::ptr::null_mut(); n])?;
    let got = n == 0 || unsafe { (api.cu_graph_get_nodes)(graph, ns.as_mut_ptr(), &mut n) } == ok;
    let valid = got
        && ns[..n].iter().all(|&h| {
            let mut ty = -1;
            (unsafe { (api.cu_graph_node_get_type)(h, &mut ty) }) == ok
                && (matches!(ty, 0 if tr.seen.contains(&(h as usize))) || matches!(ty, 5..=7))
        });
    valid.then_some(GraphRebind {
        api,
        graph,
        spans: tr.spans,
        nodes: tr.nodes,
    })
}

impl GraphRebind {
    pub(super) fn covers(&self, spans: &[(u64, u64)]) -> bool {
        spans.iter().all(|s| self.spans.contains(s))
    }

    pub(super) fn apply(&mut self, exec: Handle, remaps: &[Remap]) -> bool {
        if !remaps
            .iter()
            .all(|&(lo, hi, _, _)| self.spans.contains(&(lo, hi)))
        {
            return false;
        }
        for (node, k, (grid, block, shared_bytes), args) in &mut self.nodes {
            if !args.remap_ptrs(remaps) {
                continue;
            }
            let mut ptrs = args.pointers();
            let p = KernelNodeParams {
                func: k.raw,
                grid: *grid,
                block: *block,
                shared_bytes: *shared_bytes,
                kernel_params: ptrs.as_mut_ptr(),
                extra: std::ptr::null_mut(),
            };
            let raw = std::ptr::from_ref(&p).cast();
            if unsafe { (self.api.cu_graph_exec_kernel_params)(exec, *node, raw) }
                != driver::CUDA_SUCCESS
            {
                return false;
            }
        }
        for s in &mut self.spans {
            if let Some(&(_, _, dst, len)) = remaps.iter().find(|&&(l, h, _, _)| (l, h) == *s) {
                *s = (dst, dst + len as u64);
            }
        }
        true
    }
}
