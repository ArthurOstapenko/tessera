//! AX8860P async NPU backend adapter over `tessera-ax8860-rt`.

use crate::backend::Backend;
use crate::device::{Caches, Device};
use crate::launch::{Bound, KernelArgs, Launch};
use crate::{Error, Limits, Platform, platform::Asked};
use std::cell::RefCell;
use std::ptr::NonNull;
use std::sync::Arc;
use tessera_ax8860_rt::driver::Driver;
pub use tessera_ax8860_rt::driver::{IoSpec, KernelHandle as Kernel};

/// Hardware limits reported for one AX8860P Neutron v7 cluster.
pub(super) const LIMITS: Limits = Limits {
    lanes: 16,
    group_bytes: 0,
    group_threads: 1,
    ..Limits::assumed()
};

type Dim = (u32, u32, u32);
type PtrPair = (Vec<u64>, Vec<u64>);

fn err(msg: impl Into<String>) -> Error {
    Error::Ax8860(msg.into())
}

struct State {
    drv: Driver,
    platform: Platform,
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

fn push_captured(k: &Kernel, ins: &[u64], outs: &[u64]) -> bool {
    CAPTURING.with(|c| {
        c.borrow_mut().as_mut().is_some_and(|v| {
            v.push((k.clone(), ins.to_vec(), outs.to_vec()));
            true
        })
    })
}

fn capture_graph<E: From<Error>>(f: impl FnOnce() -> Result<(), E>) -> Result<Graph, E> {
    if CAPTURING.with(|c| c.borrow().is_some()) {
        return Err(err("capture active").into());
    }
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
        let drv = Driver::open(ordinal).map_err(err)?;
        let platform = Platform::new(Asked {
            backend: Backend::Ax8860.name(),
            arch: "neutron-v7".into(),
            name: "AX8860P".into(),
            driver: "ax_interpreter".into(),
            limits: LIMITS,
            units: 4,
            bandwidth: 0.0,
            integrated: true,
            memory: crate::platform::host_memory(),
        });
        Ok(Self(Arc::new(State { drv, platform })))
    }

    /// Tunes sync spin microseconds and timeout.
    pub fn set_wait_tuning(&self, spin_us: u64, timeout_ms: u64) {
        self.0.drv.set_wait_tuning(spin_us, timeout_ms);
    }

    /// Allocates cacheable CMM memory for fast CPU reads.
    pub fn alloc_cached(&self, size: usize) -> Result<u64, Error> {
        self.0.drv.alloc_cmm(size, true).map_err(err)
    }

    /// Flushes dirty CPU cache lines to CMM.
    pub fn flush_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.0.drv.cache_op(vir, size, true, false).map_err(err)
    }

    /// Invalidates CPU cache lines before reading CMM.
    pub fn invalidate_cache(&self, vir: u64, size: usize) -> Result<(), Error> {
        self.0.drv.cache_op(vir, size, false, false).map_err(err)
    }

    /// Resolves a base or interior CMM span.
    pub fn resolve_span(&self, vir: u64, size: usize) -> Result<(u64, usize), Error> {
        self.0.drv.resolve_span(vir, size).map_err(err)
    }

    /// Physical address of a buffer from `Device::alloc`.
    pub fn phys_addr(&self, vir: u64) -> Result<u64, Error> {
        self.0.drv.phys_addr(vir).map_err(err)
    }

    /// Loads a raw `.neu` FlatBuffer directly.
    pub fn load_neu(&self, neu: &[u8]) -> Result<Kernel, Error> {
        self.0.drv.load_neu(neu).map_err(err)
    }

    /// Loads an `.axmodel` container by extracting `.neu`.
    pub fn load_axmodel(&self, bytes: &[u8]) -> Result<Kernel, Error> {
        self.0.drv.load_axmodel(bytes).map_err(err)
    }

    /// Asynchronously enqueues `kernel` on the default stream.
    pub fn enqueue(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        if !push_captured(k, ins, outs) {
            self.0.drv.enqueue(k, ins, outs).map_err(err)?;
        }
        Ok(())
    }

    /// Enqueues `kernel` and waits until completion.
    pub fn run_sync(&self, k: &Kernel, ins: &[u64], outs: &[u64]) -> Result<(), Error> {
        self.enqueue(k, ins, outs)?;
        if !self.capturing() {
            self.0.drv.drain(false).map_err(err)?;
        }
        Ok(())
    }
}

/// The process-wide context, opened on first use.
pub fn cached_context() -> Result<&'static Context, Error> {
    crate::device::cached_context()
}

fn split_launch_ptrs(a: &KernelArgs, ni: usize, no: usize) -> Result<PtrPair, Error> {
    let mut ptrs = Vec::with_capacity(ni + no);
    for arg in a.bound() {
        if let Bound::Pointer(p) = arg {
            ptrs.push(p);
        }
    }
    if ptrs.len() != ni + no {
        return Err(err("launch pointer count mismatch"));
    }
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
        self.0.drv.alloc_cmm(size, false).map_err(err)
    }

    fn free(&self, ptr: u64) {
        self.0.drv.free_cmm(ptr);
    }

    fn mapped(&self, ptr: u64, size: usize) -> Option<NonNull<u8>> {
        self.resolve_span(ptr, size).ok()?;
        NonNull::new(ptr as *mut u8)
    }

    fn upload(&self, ptr: u64, b: &[u8]) -> Result<(), Error> {
        self.0.drv.upload(ptr, b).map_err(err)
    }

    fn download(&self, ptr: u64, b: &mut [u8]) -> Result<(), Error> {
        self.0.drv.download(ptr, b).map_err(err)
    }

    fn zero(&self, ptr: u64, size: usize) -> Result<(), Error> {
        self.0.drv.zero(ptr, size).map_err(err)
    }

    fn copy_d2d(&self, dst: u64, src: u64, n: usize) -> Result<(), Error> {
        self.0.drv.copy_d2d(dst, src, n).map_err(err)
    }

    fn compile(&self, source: &str, _entry: &str) -> Result<Self::Kernel, Error> {
        self.0.drv.compile_asm(source).map_err(err)
    }

    fn finish(&self) -> Result<Option<f64>, Error> {
        self.0.drv.drain(false).map(|()| None).map_err(err)
    }

    fn drain_failures(&self) -> u64 {
        self.0.drv.drain_failures()
    }

    fn close(&self) -> Result<(), Error> {
        self.0.drv.drain(true).map_err(err)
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
            let bufs = self.0.drv.resolve_io(k, ins, outs).map_err(err)?;
            steps.push((k.clone(), bufs));
        }
        self.0.drv.submit_batch(steps).map_err(err)
    }
}
