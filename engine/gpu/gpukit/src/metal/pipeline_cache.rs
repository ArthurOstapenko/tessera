//! Compiled pipelines, shared in the process and kept on disk.

use crate::Error;
use crate::cache::{self, CacheKey};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDevice, MTLFunction, MTLLibrary, MTLPipelineOption,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::path::Path;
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

/// The OS build, as `24G84`. It names the Metal compiler.
fn os_build() -> &'static str {
    static BUILD: OnceLock<String> = OnceLock::new();
    BUILD.get_or_init(|| {
        let name = c"kern.osversion";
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
    })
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

/// A library read from a stored binary archive.
pub(super) fn load(device: &Device, path: &Path) -> Option<Library> {
    std::fs::metadata(path).ok().filter(|m| m.len() > 0)?;
    let url = file_url(path)?;
    device.newLibraryWithURL_error(&url).ok()
}

/// Saves `entry` in an archive. Metal loads archives as libraries.
pub(super) fn store(
    device: &Device,
    library: &ProtocolObject<dyn MTLLibrary>,
    entry: &str,
    path: &Path,
) {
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
            .map_err(|e| std::io::Error::other(e.localizedDescription().to_string()))
    });
}
