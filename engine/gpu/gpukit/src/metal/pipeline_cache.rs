//! Compiled pipelines, shared in the process and kept on disk.

use crate::Error;
use crate::cache::{self, CacheKey};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLCompileOptions, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLFunction, MTLLanguageVersion, MTLLibrary, MTLMathMode,
    MTLPipelineOption,
};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Device = ProtocolObject<dyn MTLDevice>;

/// Every pipeline and library compiled so far, shared process-wide.
#[derive(Default)]
pub(crate) struct Pipelines {
    /// Keyed by label. The label must encode the full specialization.
    compiled: Mutex<HashMap<String, Pipeline>>,
    /// Compiled Metal libraries keyed by expanded source text.
    libraries: Mutex<HashMap<String, Library>>,
}

// SAFETY: pipelines and libraries are immutable, and maps are locked.
unsafe impl Send for Pipelines {}
unsafe impl Sync for Pipelines {}

static GLOBAL: OnceLock<Arc<Pipelines>> = OnceLock::new();

impl Pipelines {
    /// The process-wide set.
    pub(crate) fn shared() -> Arc<Self> {
        Arc::clone(GLOBAL.get_or_init(Default::default))
    }

    pub(crate) fn get(&self, label: &str) -> Option<Pipeline> {
        self.compiled
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(label)
            .cloned()
    }

    pub(crate) fn get_library(&self, source: &str) -> Option<Library> {
        self.libraries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(source)
            .cloned()
    }

    pub(crate) fn insert_library(&self, source: String, library: Library) {
        self.libraries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(source, library);
    }

    pub(crate) fn compile_compute(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        function: &ProtocolObject<dyn MTLFunction>,
        label: &str,
    ) -> Result<Pipeline, Error> {
        let mut compiled = self.compiled.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pipeline) = compiled.get(label) {
            return Ok(pipeline.clone());
        }
        let desc = MTLComputePipelineDescriptor::new();
        desc.setComputeFunction(Some(function));
        desc.setLabel(Some(&NSString::from_str(label)));
        let pipeline = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &desc,
                MTLPipelineOption::empty(),
                None,
            )
            .map_err(|_| Error::Gpu("Metal pipeline compile failed"))?;
        compiled.insert(label.to_string(), pipeline.clone());
        Ok(pipeline)
    }
}

unsafe extern "C" {
    fn sysctlbyname(
        name: *const c_char,
        old: *mut c_void,
        old_len: *mut usize,
        new: *mut c_void,
        new_len: usize,
    ) -> c_int;
}

/// The text of sysctl `name`, empty if it has none.
fn sysctl_text(name: &CStr) -> String {
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    let null = std::ptr::null_mut();
    let out = buf.as_mut_ptr().cast();
    let code = unsafe { sysctlbyname(name.as_ptr(), out, &mut len, null, 0) };
    match code {
        0 => String::from_utf8_lossy(&buf[..len])
            .trim_end_matches('\0')
            .into(),
        _ => String::new(),
    }
}

/// The OS build, as `24G84`. It names the Metal compiler.
fn os_build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| sysctl_text(c"kern.osversion"))
}

/// The macOS product version, as `27.2.1`.
pub(super) fn os_version() -> String {
    sysctl_text(c"kern.osproductversion")
}

/// The first macOS whose tensor ops reach matrix units.
const TENSOR_OS: (u32, u32) = (26, 2);

/// The tensor-op probe, if `arch` and the OS allow them.
pub(super) fn tensor_probe(arch: &str) -> Option<&'static str> {
    let tail = arch.strip_prefix("applegpu_g")?;
    let digits = tail.chars().take_while(char::is_ascii_digit).count();
    let family = tail[..digits].parse::<u32>().ok()?;
    // Family 17 has them, phone (`p`) GPUs from 18.
    let first = if tail[digits..].starts_with('p') {
        18
    } else {
        17
    };
    let version = sysctl_text(c"kern.osproductversion");
    let mut parts = version.split('.').map(str::parse::<u32>);
    let os = match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => (major, minor),
        (Some(Ok(major)), None) => (major, 0),
        _ => return None,
    };
    (family >= first && os >= TENSOR_OS).then_some(TENSOR_PROBE)
}

/// Kernel `p`, which needs MSL 3.1 bfloat tiles.
pub(super) const BFLOAT_PROBE: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void p(device bfloat *a [[buffer(0)]]) {
    simdgroup_bfloat8x8 t;
    simdgroup_load(t, a, 8);
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_multiply_accumulate(c, t, t, c);
}
";

/// Kernel `p`, the tensor-op kernels' `matmul2d`, group memory and options.
pub(super) const TENSOR_PROBE: &str = "\
// tessera:safe_math
// tessera:metal4
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using Dev = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using Group = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
kernel void p(device half *a [[buffer(0)]], device const half *w [[buffer(1)]],
              device float *c [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half b[128 * 72];
    threadgroup float o[16 * 128];
    threadgroup uint r[64];
    for (uint i = tid; i < 128 * 72; i += 128) b[i] = w[i];
    if (tid < 64) r[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(
        64, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<Dev, Group, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    Dev ta(a, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
    Group tb(b, dextents<int32_t, 2>(64, 128), array<int32_t, 2>({1, 72}));
    op.run(ta, tb, acc);
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto at = acc.get_multidimensional_index(i);
            if (at[1] < 16) o[at[1] * 128 + at[0]] = acc[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 128; i += 128) c[r[i / 128] * 128 + i % 128] = o[i];
}
";

/// Compile options the text's markers ask for.
pub(super) fn options(expanded: &str) -> Option<Retained<MTLCompileOptions>> {
    let safe = expanded.contains("tessera:safe_math");
    // Marked sources compile as MSL 4.0 for tensor ops.
    let metal4 = expanded.contains("tessera:metal4");
    (safe || metal4).then(|| {
        let o = MTLCompileOptions::new();
        if safe {
            o.setMathMode(MTLMathMode::Safe);
        }
        if metal4 {
            o.setLanguageVersion(MTLLanguageVersion::Version4_0);
        }
        o
    })
}

/// Whether kernel `p` of `library` builds a pipeline on `device`.
pub(super) fn builds(device: &Device, library: &ProtocolObject<dyn MTLLibrary>) -> bool {
    let Some(func) = library.newFunctionWithName(&NSString::from_str("p")) else {
        return false;
    };
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&func));
    device
        .newComputePipelineStateWithDescriptor_options_reflection_error(
            &desc,
            MTLPipelineOption::empty(),
            None,
        )
        .is_ok()
}

fn file_url(path: &Path) -> Option<Retained<NSURL>> {
    let path = path.to_str()?;
    Some(NSURL::fileURLWithPath(&NSString::from_str(path)))
}

pub(super) fn key<'a>(arch: &'a str, expanded: &'a str, entry: &'a str) -> CacheKey<'a> {
    CacheKey {
        backend: "metal",
        compiler: os_build(),
        arch,
        unit: entry,
        base: &[],
        source: expanded,
    }
}

const UNCHECKED: u8 = 0;
const LOADABLE: u8 = 1;
const UNLOADABLE: u8 = 2;

static ARCHIVE_LOAD: AtomicU8 = AtomicU8::new(UNCHECKED);

fn be_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let raw: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(raw))
}

fn be_u64(bytes: &[u8], at: usize) -> Option<u64> {
    let raw: [u8; 8] = bytes.get(at..at + 8)?.try_into().ok()?;
    Some(u64::from_be_bytes(raw))
}

/// The `MTLB` slice inside a serialized archive.
fn mtlb_slice(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.starts_with(b"MTLB") {
        return Some(bytes);
    }
    let magic = be_u32(bytes, 0)?;
    let count = usize::try_from(be_u32(bytes, 4)?).ok()?;
    let (stride, wide) = match magic {
        0xcbfe_babe => (20, false),
        0xcbfe_babf => (32, true),
        _ => return None,
    };
    let table_end = 8usize.checked_add(count.checked_mul(stride)?)?;
    if table_end > bytes.len() {
        return None;
    }
    for i in 0..count {
        let base = 8 + i * stride;
        let (off, len) = match wide {
            false => (
                be_u32(bytes, base + 8)? as usize,
                be_u32(bytes, base + 12)? as usize,
            ),
            true => (
                usize::try_from(be_u64(bytes, base + 8)?).ok()?,
                usize::try_from(be_u64(bytes, base + 16)?).ok()?,
            ),
        };
        let end = off.checked_add(len)?;
        if let Some(slice) = bytes.get(off..end)
            && slice.starts_with(b"MTLB")
        {
            return Some(slice);
        }
    }
    None
}

/// A library read from a stored cache file.
pub(super) fn load(device: &Device, path: &Path) -> Option<Library> {
    std::fs::metadata(path).ok().filter(|m| m.len() > 0)?;
    let url = file_url(path)?;
    device.newLibraryWithURL_error(&url).ok()
}

/// Saves `entry` as a loadable Metal library.
pub(super) fn store(
    device: &Device,
    library: &ProtocolObject<dyn MTLLibrary>,
    entry: &str,
    path: &Path,
) {
    if ARCHIVE_LOAD.load(Ordering::Relaxed) == UNLOADABLE {
        return;
    }
    let Some(function) = library.newFunctionWithName(&NSString::from_str(entry)) else {
        return;
    };
    let desc = MTLComputePipelineDescriptor::new();
    desc.setComputeFunction(Some(&function));
    let empty = MTLBinaryArchiveDescriptor::new();
    let Ok(archive) = device.newBinaryArchiveWithDescriptor_error(&empty) else {
        return;
    };
    if archive
        .addComputePipelineFunctionsWithDescriptor_error(&desc)
        .is_err()
    {
        return;
    }
    let _ = cache::write_atomic_with(path, |tmp| {
        let url = file_url(tmp).ok_or_else(|| std::io::Error::other("path not UTF-8"))?;
        archive
            .serializeToURL_error(&url)
            .map_err(|e| std::io::Error::other(e.localizedDescription().to_string()))?;
        let raw = std::fs::read(tmp)?;
        let mtlb = mtlb_slice(&raw);
        if let Some(slice) = mtlb
            && slice.len() < raw.len()
        {
            std::fs::write(tmp, slice)?;
        }
        let state = ARCHIVE_LOAD.load(Ordering::Relaxed);
        if state == LOADABLE && mtlb.is_some() {
            return Ok(());
        }
        if load(device, tmp).is_some() {
            ARCHIVE_LOAD.store(LOADABLE, Ordering::Relaxed);
            return Ok(());
        }
        if state == UNCHECKED {
            ARCHIVE_LOAD.store(UNLOADABLE, Ordering::Relaxed);
        }
        Err(std::io::Error::other("stored archive is not loadable"))
    });
}
