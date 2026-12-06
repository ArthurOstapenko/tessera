//! Each GPU toolkit compiles every kernel small models plan.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform, backend_of, rows};
use tessera_lower::form::{BF16_FORM, FP8_FORM, named};
use tessera_lower::{Device, Pins, lower};
use tessera_models_core::shared::Swiglu;
use tessera_models_dense::decoder::{Config, Moe, stepper};
use tessera_models_moe::mla;
use tessera_rules as _;
use tessera_run::kernel_text;
use tessera_run_device::testing::host;
use tessera_testkit::{run, scratch, toolkit};
use tessera_trace::DimName::{Context, Rows, Seqs};
use tessera_trace::Norm;

/// Compiler target `target` of `backend` with `lanes`, as a platform.
fn platform(backend: Backend, target: &str, lanes: usize) -> Platform {
    if let Some(p) = Platform::preset(backend.name(), target) {
        return p;
    }
    Platform::new(Asked {
        backend: backend.name(),
        arch: target.into(),
        name: target.into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits {
            lanes,
            ..tessera_gpukit::Limits::assumed()
        },
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

/// Each table row's compiler targets on `backend`, as platforms.
fn platforms(backend: Backend) -> Vec<Platform> {
    let name = backend.name();
    let lanes = tessera_gpukit::Limits::assumed().lanes;
    let mut out = Vec::new();
    for row in rows().iter().filter(|r| backend_of(r) == name) {
        for target in &row.check {
            out.push(platform(backend, target, lanes));
        }
    }
    out
}

/// A 64-lane compiler target, where `backend` has one.
fn wide(backend: Backend) -> Option<Platform> {
    (backend.name() == "rocm").then(|| platform(backend, "gfx942", 64))
}

/// Each kernel text small models plan for matching targets.
fn planned(backend: Backend, keep: impl Fn(&str) -> bool) -> BTreeMap<String, BTreeSet<String>> {
    let graphs = [
        stepper::<Norm, Swiglu>(&Config::qwen3_small()),
        stepper::<Norm, Moe>(&Config::qwen3_moe_small()),
        mla::stepper::<mla::RotatedMoe>(&mla::Config::glm53_small()),
    ];
    // MXFP8 weights and FP8 KV cover the e4m3 kernels.
    let mxfp8 = Pins::all(named("mxfp8").unwrap())
        .pin("embed", BF16_FORM)
        .pin("head", BF16_FORM)
        .pin("*.norm", BF16_FORM)
        .pin("*.q_norm", BF16_FORM)
        .pin("*.kv_norm", BF16_FORM)
        .pin("*.k_norm", BF16_FORM)
        .pin("*.k_bias", BF16_FORM)
        .pin("*.mlp_norm.*", BF16_FORM)
        .pin("norm", BF16_FORM)
        .pin("*.router", BF16_FORM)
        .pin("*.router_bias", BF16_FORM)
        .pin("*.weights", BF16_FORM);
    let pins = [
        Pins::default(),
        Pins::all(BF16_FORM).activations(BF16_FORM),
        mxfp8,
        Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM),
    ];
    // bf16 and 8-bit forms need sm_80. Older arches use F32.
    let arch_pins = |arch: &str| {
        // 75 means sm_7.5: the number is major plus minor digits.
        let num = arch.trim_start_matches("sm_").parse::<u32>().unwrap_or(0);
        if num >= 80 {
            pins.to_vec()
        } else {
            vec![Pins::default()]
        }
    };
    let active: Vec<Platform> = platforms(backend)
        .into_iter()
        .chain(wide(backend))
        .filter(|p| keep(&p.arch))
        .collect();
    let mut texts: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for platform in &active {
        let pins = arch_pins(&platform.arch);
        for (g, pins) in graphs.iter().flat_map(|g| pins.iter().map(move |p| (g, p))) {
            let device = Device::guess(&host())
                .on(platform.clone())
                .pinned(pins.clone());
            for rows in [1, 64] {
                let sizes = [(Seqs, 4), (Rows, rows), (Context, 64)];
                // Some tables cannot cover every form. Nothing to compile.
                let Ok(plan) = lower(g, 0, &sizes, &device) else {
                    println!("{} rows={rows}: does not lower, skipped", platform.arch);
                    continue;
                };
                for step in &plan.steps {
                    let text = kernel_text(step, backend);
                    texts.entry(text).or_default().insert(platform.arch.clone());
                }
            }
        }
    }
    let check_targets: Vec<String> = platforms(backend)
        .into_iter()
        .map(|p| p.arch)
        .filter(|a| keep(a))
        .collect();
    for m in tessera_lower::module::MODULES.iter() {
        if m.backend().map(|b| b.name()) != Some(backend.name()) {
            continue;
        }
        // Each knob end must compile for each target.
        for (_, text) in m.ends() {
            let targets = texts.entry(text.into()).or_default();
            targets.extend(check_targets.iter().cloned());
        }
    }
    texts
}

const HIPRTC_H: &str = include_str!("hiprtc.h");
const CUDA_FLAGS: &str = "nvcc --std=c++17 --diag-suppress=177 -cubin -o /dev/null";
const CUDA_SUFFIX_MIN: u32 = 12;
const ROCM_FLAGS: &str = "clang++ -x hip -std=c++17 --cuda-device-only -nogpulib -nogpuinc \
    -D__HIPCC_RTC__ -include __clang_hip_runtime_wrapper.h -include hiprtc.h -O3 -S -o /dev/null";
const METAL_FLAGS: &str = "xcrun -sdk macosx metal -c -o /dev/null";
const JOB_ENV_VARS: [&str; 3] = [
    "TESSERA_COMPILE_JOBS",
    "CARGO_BUILD_JOBS",
    "NEXTEST_TEST_THREADS",
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming FIPS 180-4 SHA-256 hasher.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    len: usize,
    bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0; 64],
            len: 0,
            bits: 0,
        }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.bits = self.bits.wrapping_add((bytes.len() as u64) * 8);
        if self.len > 0 {
            let take = (64 - self.len).min(bytes.len());
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            bytes = &bytes[take..];
            if self.len == 64 {
                let block = self.buf;
                self.len = 0;
                self.compress(&block);
            }
        }
        while bytes.len() >= 64 {
            let (head, tail) = bytes.split_at(64);
            self.compress(head.try_into().unwrap());
            bytes = tail;
        }
        if !bytes.is_empty() {
            self.buf[..bytes.len()].copy_from_slice(bytes);
            self.len = bytes.len();
        }
    }

    fn part(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (k, word) in SHA256_K.into_iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn finish_hex(mut self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let bits = self.bits;
        self.buf[self.len] = 0x80;
        self.len += 1;
        if self.len > 56 {
            self.buf[self.len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.len = 0;
        }
        self.buf[self.len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                out.push(HEX[(byte >> 4) as usize] as char);
                out.push(HEX[(byte & 0x0f) as usize] as char);
            }
        }
        out
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finish_hex()
}

fn sha256_parts(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for part in parts {
        h.part(part);
    }
    h.finish_hex()
}

/// Digests compiler version, flags, and optional header.
fn compiler_id(version: &str, flags: &str, header: Option<&str>) -> String {
    let mut h = Sha256::new();
    h.part(b"compiler-v1");
    h.part(version.as_bytes());
    h.part(flags.as_bytes());
    if let Some(text) = header {
        h.part(text.as_bytes());
    }
    h.finish_hex()
}

/// Digests compiler id, target architecture, and kernel source.
fn job_digest(compiler: &str, target: &str, text: &str) -> String {
    sha256_parts(&[
        b"kernel-v1",
        compiler.as_bytes(),
        target.as_bytes(),
        text.as_bytes(),
    ])
}

type CacheEntries = BTreeMap<String, BTreeSet<String>>;

struct CacheConfig {
    path: PathBuf,
    write: bool,
}

fn parse_cache_config(path: Option<&str>, write: Option<&str>) -> Option<CacheConfig> {
    let raw = path?.trim();
    if raw.is_empty() {
        return None;
    }
    let write = match write.map(str::trim) {
        None | Some("" | "0" | "false") => false,
        Some("1" | "true") => true,
        Some(other) => panic!("TESSERA_KERNEL_COMPILE_CACHE_WRITE={other}: expected 1 or 0"),
    };
    Some(CacheConfig {
        path: PathBuf::from(raw),
        write,
    })
}

#[allow(
    clippy::disallowed_methods,
    reason = "test harness reads CI cache and job settings"
)]
fn env_var(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

fn cache_config() -> Option<CacheConfig> {
    let path = env_var("TESSERA_KERNEL_COMPILE_CACHE");
    let write = env_var("TESSERA_KERNEL_COMPILE_CACHE_WRITE");
    parse_cache_config(path.as_deref(), write.as_deref())
}

fn is_digest(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Parses `<tag> <digest>` lines from cache text.
fn parse_cache(text: &str) -> CacheEntries {
    let mut out: CacheEntries = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(tag), Some(digest), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if is_digest(digest) {
            out.entry(tag.into()).or_default().insert(digest.into());
        }
    }
    out
}

/// Reads cache entries, returning empty when file is absent.
fn read_cache(path: &Path) -> CacheEntries {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_cache(&text),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(err) => panic!("read {}: {err}", path.display()),
    }
}

fn known_digests(entries: &CacheEntries) -> HashSet<String> {
    let mut out = HashSet::new();
    for digests in entries.values() {
        for digest in digests {
            out.insert(digest.clone());
        }
    }
    out
}

fn sibling_path(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Updates `tag` entries in `path` under a file lock.
fn save_cache(path: &Path, tag: &str, digests: BTreeSet<String>, replace: bool) {
    static LOCK: Mutex<()> = Mutex::new(());
    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let _guard = LOCK.lock().unwrap();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("create {}: {e}", parent.display()));
    }
    let lock_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(sibling_path(path, ".lock"))
        .unwrap_or_else(|e| panic!("open lock for {}: {e}", path.display()));
    lock_file
        .lock()
        .unwrap_or_else(|e| panic!("lock {}: {e}", path.display()));
    let mut entries = read_cache(path);
    if replace {
        if digests.is_empty() {
            entries.remove(tag);
        } else {
            entries.insert(tag.into(), digests);
        }
    } else if !digests.is_empty() {
        entries.entry(tag.into()).or_default().extend(digests);
    }
    let mut out = String::new();
    for (entry_tag, set) in &entries {
        for digest in set {
            out.push_str(entry_tag);
            out.push(' ');
            out.push_str(digest);
            out.push('\n');
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = sibling_path(path, &format!(".tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, out).unwrap_or_else(|e| panic!("write {}: {e}", tmp.display()));
    std::fs::rename(&tmp, path).unwrap_or_else(|e| {
        let _ = std::fs::remove_file(&tmp);
        panic!("rename {} -> {}: {e}", tmp.display(), path.display());
    });
    drop(lock_file);
}

/// Resolves worker count from job env vars or `fallback`.
fn resolve_jobs(mut get: impl FnMut(&str) -> Option<String>, fallback: usize) -> usize {
    for key in JOB_ENV_VARS {
        if let Some(raw) = get(key)
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            return n;
        }
    }
    fallback.max(1)
}

/// Worker thread count for parallel kernel compiles.
fn compile_jobs() -> usize {
    let fallback = std::thread::available_parallelism()
        .expect("available parallelism")
        .get();
    resolve_jobs(env_var, fallback)
}

/// Captures compiler version output for cache keying.
fn tool_version(program: &str, args: &[&str]) -> String {
    let (ok, out) = run(program, args, Path::new("."));
    assert!(ok, "{program} {} failed:\n{out}", args.join(" "));
    out
}

#[derive(Clone)]
struct CompileJob {
    text: String,
    target: String,
}

struct RunStats {
    compiled: usize,
    cached: usize,
    failed: Vec<String>,
}

/// Executes `jobs` in parallel with optional digest cache.
fn run_jobs(
    jobs: &[CompileJob],
    (tag, ext): (&str, &str),
    compiler: Option<&str>,
    cache: Option<&CacheConfig>,
    width: usize,
    compile: impl Fn(usize, &CompileJob) -> (bool, String) + Sync,
) -> RunStats {
    let known = match cache {
        Some(cfg) => known_digests(&read_cache(&cfg.path)),
        None => HashSet::new(),
    };
    let compiled = AtomicUsize::new(0);
    let cached = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    let active = Mutex::new(BTreeSet::new());
    // Threads take the next job, so slow ones spread out.
    let next = AtomicUsize::new(0);
    let threads = width.max(1).min(jobs.len());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(idx) else {
                        break;
                    };
                    let digest = compiler.map(|id| job_digest(id, &job.target, &job.text));
                    if let Some(ref d) = digest
                        && known.contains(d)
                    {
                        cached.fetch_add(1, Ordering::Relaxed);
                        active.lock().unwrap().insert(d.clone());
                        continue;
                    }
                    let (ok, log) = compile(idx, job);
                    if ok {
                        compiled.fetch_add(1, Ordering::Relaxed);
                        if let Some(d) = digest {
                            // A timed-out run keeps its finished compiles.
                            if let Some(cfg) = cache
                                && cfg.write
                            {
                                save_cache(&cfg.path, tag, BTreeSet::from([d.clone()]), false);
                            }
                            active.lock().unwrap().insert(d);
                        }
                    } else {
                        failed
                            .lock()
                            .unwrap()
                            .push(format!("k{idx}.{ext} {}:\n{log}", job.target));
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    let active = active.into_inner().unwrap();
    if let Some(cfg) = cache
        && cfg.write
    {
        save_cache(&cfg.path, tag, active, failed.is_empty());
    }
    RunStats {
        compiled: compiled.into_inner(),
        cached: cached.into_inner(),
        failed,
    }
}

struct BackendSpec<'a> {
    backend: Backend,
    tag: &'a str,
    ext: &'a str,
    each: bool,
    version_cmd: (&'a str, &'a [&'a str]),
    flags: String,
    header: Option<&'a str>,
}

/// Compiles planned texts in parallel, per target when `each`.
fn compile_all(
    spec: BackendSpec<'_>,
    keep: impl Fn(&str) -> bool,
    command: impl Fn(&str, &str) -> Vec<String> + Sync,
) {
    let dir = scratch(&format!("compiles-{}", spec.tag));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hiprtc.h"), HIPRTC_H).unwrap();
    let mut jobs = Vec::new();
    for (text, targets) in planned(spec.backend, keep) {
        for target in targets
            .into_iter()
            .take(if spec.each { usize::MAX } else { 1 })
        {
            jobs.push(CompileJob {
                text: text.clone(),
                target,
            });
        }
    }
    let cache = cache_config();
    let compiler = cache.as_ref().map(|_| {
        let ver = tool_version(spec.version_cmd.0, spec.version_cmd.1);
        compiler_id(&ver, &spec.flags, spec.header)
    });
    let stats = run_jobs(
        &jobs,
        (spec.tag, spec.ext),
        compiler.as_deref(),
        cache.as_ref(),
        compile_jobs(),
        |idx, job| {
            let file = format!("k{idx}.{}", spec.ext);
            std::fs::write(dir.join(&file), &job.text).unwrap();
            let args = command(&file, &job.target);
            let rest: Vec<&str> = args[1..].iter().map(String::as_str).collect();
            run(&args[0], &rest, &dir)
        },
    );
    println!(
        "{}: {} compiled, {} cached, {} failed",
        spec.ext,
        stats.compiled,
        stats.cached,
        stats.failed.len()
    );
    assert!(stats.failed.is_empty(), "{}", stats.failed.join("\n"));
}

/// Words as owned arguments.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(String::from).collect()
}

/// nvcc compiles each planned kernel for matching CUDA targets.
fn compile_cuda(tag: &str, keep: impl Fn(&str) -> bool) {
    if !toolkit("cuda") {
        return;
    }
    let (_, listed) = run("nvcc", &["--list-gpu-arch"], Path::new("."));
    let known = |version: &str| {
        listed
            .lines()
            .any(|l| l.trim() == format!("compute_{version}"))
    };
    for platform in platforms(Backend::Cuda) {
        if keep(&platform.arch) && !known(platform.arch.trim_start_matches("sm_")) {
            println!("cuda {}: nvcc does not list it, skipped", platform.arch);
        }
    }
    let spec = BackendSpec {
        backend: Backend::Cuda,
        tag,
        ext: "cu",
        each: true,
        version_cmd: ("nvcc", &["--version"]),
        flags: format!("{CUDA_FLAGS} --gpu-architecture=sm_{{v}}{{a>={CUDA_SUFFIX_MIN}}}"),
        header: None,
    };
    compile_all(
        spec,
        |a| keep(a) && known(a.trim_start_matches("sm_")),
        |file, target| {
            let version = target.trim_start_matches("sm_");
            // Compile to CUBIN so ptxas validates target instructions.
            let major: u32 = version[..version.len() - 1].parse().unwrap();
            let suffix = if major >= CUDA_SUFFIX_MIN { "a" } else { "" };
            let mut args = words(CUDA_FLAGS);
            args.extend([
                format!("--gpu-architecture=sm_{version}{suffix}"),
                file.into(),
            ]);
            args
        },
    );
}

fn sm_num(arch: &str) -> u32 {
    arch.trim_start_matches("sm_").parse().unwrap_or(0)
}

/// nvcc compiles pre-Hopper CUDA targets.
#[test]
fn cuda_sm8_kernels_compile() {
    compile_cuda("cu-sm8", |a| sm_num(a) < 90);
}

/// nvcc compiles Hopper and Blackwell CUDA targets.
#[test]
fn cuda_sm9_kernels_compile() {
    compile_cuda("cu-sm9", |a| sm_num(a) >= 90);
}

/// clang compiles each planned kernel as hiprtc would.
#[test]
fn rocm_kernels_compile() {
    if !toolkit("rocm") {
        return;
    }
    let spec = BackendSpec {
        backend: Backend::Rocm,
        tag: "hip",
        ext: "hip",
        each: true,
        version_cmd: ("clang++", &["--version"]),
        flags: format!("{ROCM_FLAGS} --offload-arch={{target}}"),
        header: Some(HIPRTC_H),
    };
    compile_all(
        spec,
        |_| true,
        |file, target| {
            let mut args = words(ROCM_FLAGS);
            args.extend([format!("--offload-arch={target}"), file.into()]);
            args
        },
    );
}

/// The Metal compiler builds each planned kernel.
#[test]
fn metal_kernels_compile() {
    if !toolkit("metal") {
        return;
    }
    let spec = BackendSpec {
        backend: Backend::Metal,
        tag: "metal",
        ext: "metal",
        each: false,
        version_cmd: ("xcrun", &["-sdk", "macosx", "metal", "--version"]),
        flags: METAL_FLAGS.into(),
        header: None,
    };
    compile_all(
        spec,
        |_| true,
        |file, _| {
            let mut args = words(METAL_FLAGS);
            args.push(file.into());
            args
        },
    );
}

#[test]
fn kernel_files_agree() {
    let rules = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rules");
    let none = Vec::<String>::new();
    assert_eq!(tessera_lower::module::faults(), none);
    assert_eq!(tessera_lower::knob_faults(), none);
    let split = ["cuda-kernels", "rocm-kernels", "metal-kernels"];
    assert_eq!(tessera_lower::module::orphans(&rules, &split), none);
    // Kernel texts go in backend crates. CUDA conv must move.
    let family = ["kernels", "linear", "attention"];
    let stray = tessera_lower::module::orphans(&rules, &family);
    assert_eq!(stray, ["attention/src/cuda_conv.cu"]);
}

fn make_job(target: &str, text: &str) -> CompileJob {
    CompileJob {
        text: text.into(),
        target: target.into(),
    }
}

fn jobs_for(pairs: &[(&str, &str)], fallback: usize) -> usize {
    resolve_jobs(
        |k| {
            pairs
                .iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| (*v).into())
        },
        fallback,
    )
}

#[test]
fn digest_tracks_inputs() {
    let vectors = [
        (
            &b""[..],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for (input, want) in vectors {
        assert_eq!(sha256_hex(input), want);
    }
    let mut streamed = Sha256::new();
    for chunk in vectors[2].0.chunks(7) {
        streamed.update(chunk);
    }
    assert_eq!(streamed.finish_hex(), vectors[2].1);
    assert_ne!(sha256_parts(&[b"ab", b"c"]), sha256_parts(&[b"a", b"bc"]));

    let id = compiler_id("nvcc 13.0", CUDA_FLAGS, Some(HIPRTC_H));
    let header_plus = format!("{HIPRTC_H} ");
    for other in [
        compiler_id("nvcc 13.1", CUDA_FLAGS, Some(HIPRTC_H)),
        compiler_id("nvcc 13.0", METAL_FLAGS, Some(HIPRTC_H)),
        compiler_id("nvcc 13.0", CUDA_FLAGS, None),
        compiler_id("nvcc 13.0", CUDA_FLAGS, Some(&header_plus)),
    ] {
        assert_ne!(id, other);
    }
    let d = job_digest(&id, "sm_80", "__global__ void k() {}");
    assert_eq!(d, job_digest(&id, "sm_80", "__global__ void k() {}"));
    assert_ne!(d, job_digest(&id, "sm_90", "__global__ void k() {}"));
    assert_ne!(d, job_digest(&id, "sm_80", "__global__ void k() { }"));
}

#[test]
fn cache_round_trip() {
    let dir = scratch(&format!("cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let path = dir.join("nested").join("ok-digests.txt");
    let ro = CacheConfig {
        path: path.clone(),
        write: false,
    };
    let rw = CacheConfig {
        path: path.clone(),
        write: true,
    };
    let v1 = compiler_id("v1", CUDA_FLAGS, None);
    let jobs = vec![make_job("sm_80", "kernel a"), make_job("sm_86", "kernel b")];
    let step = |list: &[CompileJob], tag: &str, id: &str, cfg: &CacheConfig, ok: bool| {
        let calls = AtomicUsize::new(0);
        let res = run_jobs(list, (tag, "cu"), Some(id), Some(cfg), 2, |_, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            (ok, if ok { String::new() } else { "err".into() })
        });
        (
            res.compiled,
            res.cached,
            res.failed.len(),
            calls.into_inner(),
        )
    };
    assert_eq!(step(&jobs, "cu-sm8", &v1, &rw, true), (2, 0, 0, 2));
    assert_eq!(step(&jobs, "cu-sm8", &v1, &ro, true), (0, 2, 0, 0));

    let before = std::fs::read_to_string(&path).unwrap();
    let mut edited = jobs.clone();
    edited[1].text.push('!');
    assert_eq!(step(&edited, "cu-sm8", &v1, &ro, true), (1, 1, 0, 1));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), before);

    let bad = vec![make_job("sm_80", "bad kernel")];
    assert_eq!(step(&bad, "cu-sm8", &v1, &rw, false), (0, 0, 1, 1));
    assert!(!known_digests(&read_cache(&path)).contains(&job_digest(&v1, "sm_80", "bad kernel")));

    let v2 = compiler_id("v2", CUDA_FLAGS, None);
    assert_eq!(step(&jobs[..1], "cu-sm8", &v2, &rw, true), (1, 0, 0, 1));
    assert_eq!(
        read_cache(&path)["cu-sm8"],
        BTreeSet::from([job_digest(&v2, "sm_80", "kernel a")])
    );

    std::thread::scope(|s| {
        for (tag, target) in [("cu-sm9", "sm_90"), ("hip", "gfx942"), ("metal", "m1")] {
            let (rw, id) = (&rw, &v2);
            s.spawn(move || {
                let batch = vec![make_job(target, &format!("kernel {tag}"))];
                let res = run_jobs(&batch, (tag, tag), Some(id), Some(rw), 1, |_, _| {
                    (true, String::new())
                });
                assert_eq!((res.compiled, res.cached, res.failed.len()), (1, 0, 0));
            });
        }
    });
    let entries = read_cache(&path);
    for tag in ["cu-sm8", "cu-sm9", "hip", "metal"] {
        assert_eq!(entries.get(tag).map(BTreeSet::len), Some(1));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compile_jobs_order() {
    let all = [
        ("TESSERA_COMPILE_JOBS", "2"),
        ("CARGO_BUILD_JOBS", "4"),
        ("NEXTEST_TEST_THREADS", "8"),
    ];
    assert_eq!(jobs_for(&all, 16), 2);
    assert_eq!(jobs_for(&[("CARGO_BUILD_JOBS", " 4 "), all[2]], 16), 4);
    assert_eq!(jobs_for(&[("NEXTEST_TEST_THREADS", "3")], 16), 3);
    assert_eq!(
        jobs_for(
            &[
                ("TESSERA_COMPILE_JOBS", "0"),
                ("CARGO_BUILD_JOBS", ""),
                ("NEXTEST_TEST_THREADS", "num-cpus"),
            ],
            16
        ),
        16
    );
    assert_eq!(jobs_for(&[], 0), 1);
    assert!(parse_cache_config(None, Some("1")).is_none());
    assert!(parse_cache_config(Some("  "), Some("1")).is_none());
    assert!(!parse_cache_config(Some("a.txt"), None).unwrap().write);
    assert!(!parse_cache_config(Some("a.txt"), Some("0")).unwrap().write);
    assert!(parse_cache_config(Some("a.txt"), Some("1")).unwrap().write);
    assert!(
        parse_cache_config(Some("a.txt"), Some("true"))
            .unwrap()
            .write
    );
}
