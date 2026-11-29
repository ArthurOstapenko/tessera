//! Best-effort Linux CPU pinning for the RDMA proxy.

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::{c_int, c_ulong};
    use std::fs;
    use std::path::Path;

    const BITS: usize = c_ulong::BITS as usize;

    unsafe extern "C" {
        fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_ulong) -> c_int;
        fn sched_setaffinity(pid: c_int, size: usize, mask: *const c_ulong) -> c_int;
    }

    fn read_mask(tid: c_int) -> Option<Vec<c_ulong>> {
        let mut words = 16usize;
        while words <= 64 {
            let mut mask = vec![0 as c_ulong; words];
            let bytes = words * size_of::<c_ulong>();
            if unsafe { sched_getaffinity(tid, bytes, mask.as_mut_ptr()) } == 0 {
                return Some(mask);
            }
            words *= 2;
        }
        None
    }

    fn write_mask(tid: c_int, mask: &[c_ulong]) -> bool {
        let bytes = std::mem::size_of_val(mask);
        unsafe { sched_setaffinity(tid, bytes, mask.as_ptr()) == 0 }
    }

    fn mask_cpus(mask: &[c_ulong]) -> Vec<usize> {
        let mut out = Vec::new();
        for (word_idx, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                out.push(word_idx * BITS + tz);
                bits &= bits - 1;
            }
        }
        out
    }

    fn max_freq_khz(cpu: usize) -> u64 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    }

    fn current_tid() -> Option<c_int> {
        let target = fs::read_link("/proc/thread-self").ok()?;
        let name = target.file_name()?.to_str()?;
        name.parse::<c_int>().ok()
    }

    /// Pins this thread to one fast core and isolates it.
    pub(super) fn isolate_current_thread() -> Option<usize> {
        let mask = read_mask(0)?;
        let allowed = mask_cpus(&mask);
        let cpu = super::pick_proxy_cpu(&allowed, max_freq_khz)?;
        let word = cpu / BITS;
        if word >= mask.len() {
            return None;
        }
        let mut only = vec![0 as c_ulong; mask.len()];
        only[word] = (1 as c_ulong) << (cpu % BITS);
        if !write_mask(0, &only) {
            return None;
        }
        let self_tid = current_tid();
        if let Ok(entries) = fs::read_dir(Path::new("/proc/self/task")) {
            for entry in entries.flatten() {
                let Some(tid) = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.parse::<c_int>().ok())
                else {
                    continue;
                };
                if self_tid == Some(tid) {
                    continue;
                }
                let Some(mut cur) = read_mask(tid) else {
                    continue;
                };
                let bit = (1 as c_ulong) << (cpu % BITS);
                if word < cur.len() && (cur[word] & bit) != 0 {
                    cur[word] &= !bit;
                    if cur.iter().any(|&w| w != 0) {
                        let _ = write_mask(tid, &cur);
                    }
                }
            }
        }
        Some(cpu)
    }
}

/// Picks the highest-frequency CPU, preferring higher IDs on ties.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn pick_proxy_cpu(allowed: &[usize], freq: impl Fn(usize) -> u64) -> Option<usize> {
    if allowed.len() < 2 {
        return None;
    }
    let mut best = allowed[0];
    let mut best_freq = freq(best);
    for &cpu in &allowed[1..] {
        let f = freq(cpu);
        if f >= best_freq {
            best = cpu;
            best_freq = f;
        }
    }
    Some(best)
}

/// Pins the current thread to an isolated fast core.
pub(crate) fn isolate_current_thread() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        linux::isolate_current_thread()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
