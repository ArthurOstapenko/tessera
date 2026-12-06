//! Best-effort Linux NUMA discovery, CPU affinity and memory policy.

#[cfg(target_os = "linux")]
use std::ffi::{c_int, c_ulong};
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::ffi::{c_long, c_void};

/// Highest CPU or NUMA node index accepted from sysfs lists.
const MAX_LIST_ID: usize = 65_536;

/// Normalizes a driver PCI bus id to sysfs BDF.
pub(crate) fn pci_bdf(raw: &str) -> Option<String> {
    let mut parts = raw.trim().split(':');
    let dom = u32::from_str_radix(parts.next()?, 16).ok()?;
    let bus = u8::from_str_radix(parts.next()?, 16).ok()?;
    let mut dev_fn = parts.next()?.split('.');
    if parts.next().is_some() {
        return None;
    }
    let dev = u8::from_str_radix(dev_fn.next()?, 16).ok()?;
    let func = u8::from_str_radix(dev_fn.next()?, 16).ok()?;
    if dev_fn.next().is_some() {
        return None;
    }
    Some(format!("{dom:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Parses a sysfs `numa_node` file. Negative values return `None`.
pub(crate) fn parse_node(text: &str) -> Option<u32> {
    let value: i32 = text.trim().parse().ok()?;
    u32::try_from(value).ok()
}

/// Parses a Linux sysfs range list such as `0-15,64-79`.
pub(crate) fn parse_list(text: &str) -> Vec<usize> {
    let mut ids = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((a, b)) => {
                let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) else {
                    continue;
                };
                if lo <= hi && hi < MAX_LIST_ID {
                    ids.extend(lo..=hi);
                }
            }
            None => {
                if let Ok(id) = part.parse::<usize>()
                    && id < MAX_LIST_ID
                {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Narrows `current` to `node_cpus`, respecting disjoint or tighter masks.
pub(crate) fn intersect_cpus(current: &[usize], node_cpus: &[usize]) -> Option<Vec<usize>> {
    let kept: Vec<usize> = current
        .iter()
        .copied()
        .filter(|cpu| node_cpus.binary_search(cpu).is_ok())
        .collect();
    if kept.is_empty() || kept.len() == current.len() {
        return None;
    }
    Some(kept)
}

/// Returns the GPU's NUMA node on multi-node Linux hosts.
pub(crate) fn device_node(pci_bus_id: &str) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let online = std::fs::read_to_string("/sys/devices/system/node/online").ok()?;
        if parse_list(&online).len() <= 1 {
            return None;
        }
        let bdf = pci_bdf(pci_bus_id)?;
        let path = format!("/sys/bus/pci/devices/{bdf}/numa_node");
        parse_node(&std::fs::read_to_string(path).ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pci_bus_id;
        None
    }
}

/// Narrows this thread's CPU affinity to `node`, best effort.
pub(crate) fn bind_cpu(node: u32) {
    #[cfg(target_os = "linux")]
    linux_cpu::bind(node);
    #[cfg(not(target_os = "linux"))]
    let _ = node;
}

/// Restores default thread NUMA memory policy on drop.
pub(crate) struct PolicyGuard {
    restore: bool,
}

impl Drop for PolicyGuard {
    fn drop(&mut self) {
        if self.restore {
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            linux_mem::reset();
        }
    }
}

/// Prefers allocations on `node` when policy is default.
pub(crate) fn prefer(node: Option<u32>) -> PolicyGuard {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if let Some(node) = node {
        return PolicyGuard {
            restore: linux_mem::prefer(node),
        };
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = node;
    PolicyGuard { restore: false }
}

#[cfg(target_os = "linux")]
mod linux_cpu {
    use super::{c_int, c_ulong, intersect_cpus, parse_list};

    const BITS: usize = c_ulong::BITS as usize;

    unsafe extern "C" {
        fn sched_getaffinity(pid: c_int, size: usize, mask: *mut c_ulong) -> c_int;
        fn sched_setaffinity(pid: c_int, size: usize, mask: *const c_ulong) -> c_int;
    }

    fn read_affinity() -> Option<Vec<c_ulong>> {
        let mut words = 16usize;
        while words <= 64 {
            let mut mask = vec![0 as c_ulong; words];
            let bytes = words * size_of::<c_ulong>();
            if unsafe { sched_getaffinity(0, bytes, mask.as_mut_ptr()) } == 0 {
                return Some(mask);
            }
            words *= 2;
        }
        None
    }

    pub(super) fn bind(node: u32) {
        let path = format!("/sys/devices/system/node/node{node}/cpulist");
        let Ok(text) = std::fs::read_to_string(path) else {
            return;
        };
        let node_cpus = parse_list(&text);
        if node_cpus.is_empty() {
            return;
        }
        let Some(mask) = read_affinity() else {
            return;
        };
        let mut current = Vec::new();
        for (word_idx, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                current.push(word_idx * BITS + tz);
                bits &= bits - 1;
            }
        }
        let Some(kept) = intersect_cpus(&current, &node_cpus) else {
            return;
        };
        let mut next = vec![0 as c_ulong; mask.len()];
        for cpu in kept {
            let word = cpu / BITS;
            if word < next.len() {
                next[word] |= (1 as c_ulong) << (cpu % BITS);
            }
        }
        let bytes = next.len() * size_of::<c_ulong>();
        let _ = unsafe { sched_setaffinity(0, bytes, next.as_ptr()) };
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_mem {
    use super::{c_int, c_long, c_ulong, c_void};

    const MPOL_DEFAULT: c_int = 0;
    const MPOL_PREFERRED: c_int = 1;
    const MASK_WORDS: usize = 16;
    const BITS: usize = c_ulong::BITS as usize;
    const MAX_NODES: usize = MASK_WORDS * BITS;

    #[cfg(target_arch = "x86_64")]
    const SYS_SET_MEMPOLICY: c_long = 238;
    #[cfg(target_arch = "x86_64")]
    const SYS_GET_MEMPOLICY: c_long = 239;

    #[cfg(target_arch = "aarch64")]
    const SYS_GET_MEMPOLICY: c_long = 236;
    #[cfg(target_arch = "aarch64")]
    const SYS_SET_MEMPOLICY: c_long = 237;

    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    pub(super) fn prefer(node: u32) -> bool {
        let node = node as usize;
        if node + 1 >= MAX_NODES {
            return false;
        }
        let mut mode: c_int = 0;
        let got = unsafe {
            syscall(
                SYS_GET_MEMPOLICY,
                &mut mode as *mut c_int,
                std::ptr::null_mut::<c_ulong>(),
                0 as c_ulong,
                std::ptr::null_mut::<c_void>(),
                0 as c_ulong,
            )
        };
        if got != 0 || mode != MPOL_DEFAULT {
            return false;
        }
        let mut mask = [0 as c_ulong; MASK_WORDS];
        mask[node / BITS] = (1 as c_ulong) << (node % BITS);
        let set = unsafe {
            syscall(
                SYS_SET_MEMPOLICY,
                MPOL_PREFERRED,
                mask.as_ptr(),
                MAX_NODES as c_ulong,
            )
        };
        set == 0
    }

    pub(super) fn reset() {
        let _ = unsafe {
            syscall(
                SYS_SET_MEMPOLICY,
                MPOL_DEFAULT,
                std::ptr::null::<c_ulong>(),
                0 as c_ulong,
            )
        };
    }
}

#[cfg(feature = "cuda")]
pub(crate) mod host_vmm {
    use std::collections::HashMap;
    use std::ffi::c_int;

    /// Outcome of probing host-NUMA allocation granularity.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Granule {
        Size(usize),
        Unsupported,
        Failed,
    }

    /// Outcome of recording completion fences on active streams.
    #[derive(PartialEq, Eq)]
    pub(crate) enum Fences {
        /// Non-blocking events covering every busy stream (empty when idle).
        Ready(Vec<usize>),
        /// Fences unavailable during capture or driver error.
        Unavailable,
    }

    /// Virtual memory operations backing host-NUMA pinned buffers.
    pub(crate) trait HostVmm {
        fn granularity(&self, numa_id: c_int) -> Granule;
        fn create(&self, size: usize, numa_id: c_int) -> Option<u64>;
        fn reserve(&self, size: usize, align: usize) -> Option<u64>;
        fn map(&self, va: u64, size: usize, handle: u64) -> bool;
        fn set_access(&self, va: u64, size: usize, device: c_int, numa_id: c_int) -> bool;
        fn can_sync(&self) -> bool;
        fn record_fences(&self) -> Fences;
        fn poll_event(&self, ev: usize) -> bool;
        fn destroy_event(&self, ev: usize);
        fn poll_stream(&self, stream: usize) -> bool;
        fn destroy_stream(&self, stream: usize);
        fn unmap(&self, va: u64, size: usize) -> bool;
        fn free_va(&self, va: u64, size: usize) -> bool;
        fn release(&self, handle: u64) -> bool;
    }

    #[derive(Default)]
    struct HostSpan {
        aligned: usize,
        handle: u64,
        unmapped: bool,
        released: bool,
        retired: bool,
        safe_to_unmap: bool,
        events: Vec<usize>,
        apart_wait: u64,
    }

    impl HostSpan {
        fn new(aligned: usize, handle: u64, unmapped: bool, safe_to_unmap: bool) -> Self {
            Self {
                aligned,
                handle,
                unmapped,
                retired: safe_to_unmap,
                safe_to_unmap,
                ..Default::default()
            }
        }
    }

    /// Preserves partial teardown state for recoverable spans on shutdown.
    #[derive(Default)]
    pub(crate) struct StrandedSpan {
        pub(crate) va: u64,
        pub(crate) aligned: usize,
        pub(crate) handle: u64,
        pub(crate) unmapped: bool,
        pub(crate) released: bool,
    }

    /// Retries unmap, handle release, and VA free on recoverable spans.
    pub(crate) fn retry_stranded<V: HostVmm>(vmm: &V, items: &mut Vec<StrandedSpan>) {
        items.retain_mut(|s| {
            if !s.unmapped {
                if !vmm.unmap(s.va, s.aligned) {
                    return true;
                }
                s.unmapped = true;
            }
            if !s.released && vmm.release(s.handle) {
                s.released = true;
            }
            if s.va != 0 && vmm.free_va(s.va, s.aligned) {
                s.va = 0;
            }
            !s.released || s.va != 0
        });
    }

    /// Unmaps, releases handle, and frees VA when possible.
    fn reclaim_span<V: HostVmm>(
        vmm: &V,
        va: u64,
        span: &mut HostSpan,
        orphans: &mut Vec<u64>,
    ) -> bool {
        if !span.unmapped {
            if !vmm.unmap(va, span.aligned) {
                return false;
            }
            span.unmapped = true;
        }
        if !span.released && vmm.release(span.handle) {
            span.released = true;
        }
        if !vmm.free_va(va, span.aligned) {
            return false;
        }
        if !span.released {
            orphans.push(span.handle);
        }
        true
    }

    /// Tracks live host-NUMA VMM spans for one CUDA context.
    #[derive(Default)]
    pub(crate) struct HostNuma {
        enabled: bool,
        numa_id: c_int,
        gran: Option<Option<usize>>,
        spans: HashMap<u64, HostSpan>,
        ready_vas: Vec<u64>,
        fenced_vas: Vec<u64>,
        unfenced_vas: Vec<u64>,
        apart_events: Vec<(u64, usize)>,
        apart_streams: Vec<(u64, usize)>,
        apart_untracked: Vec<u64>,
        apart_seq: u64,
        orphans: Vec<u64>,
        retired_hosts: Vec<u64>,
    }

    impl HostNuma {
        pub(crate) fn new(enabled: bool, numa_id: c_int) -> Self {
            Self {
                enabled,
                numa_id,
                ..Default::default()
            }
        }

        pub(crate) fn can_use(&self) -> bool {
            self.enabled && self.gran != Some(None)
        }
        pub(crate) fn tracked(&self) -> usize {
            self.spans.len() + self.orphans.len()
        }
        pub(crate) fn retired_count(&self) -> usize {
            self.ready_vas.len()
                + self.fenced_vas.len()
                + self.unfenced_vas.len()
                + self.orphans.len()
                + self.retired_hosts.len()
        }
        pub(crate) fn apart_count(&self) -> usize {
            self.apart_events.len() + self.apart_streams.len() + self.apart_untracked.len()
        }
        pub(crate) fn retire_host(&mut self, host: u64) {
            self.retired_hosts.push(host);
        }
        pub(crate) fn take_retired_hosts(&mut self) -> Vec<u64> {
            std::mem::take(&mut self.retired_hosts)
        }
        pub(crate) fn track_apart(&mut self, ev: usize) {
            self.apart_seq = self.apart_seq.saturating_add(1);
            self.apart_events.push((self.apart_seq, ev));
        }
        pub(crate) fn mark_apart_untracked(&mut self) -> u64 {
            self.apart_seq = self.apart_seq.saturating_add(1);
            self.apart_untracked.push(self.apart_seq);
            self.apart_seq
        }
        pub(crate) fn defer_apart_stream(&mut self, id: u64, stream: usize) {
            self.apart_streams.push((id, stream));
        }
        pub(crate) fn clear_apart_untracked(&mut self, id: u64) {
            self.apart_untracked.retain(|&x| x != id);
        }

        fn apart_pending(&self, wait: u64) -> bool {
            self.apart_untracked.iter().any(|&id| id <= wait)
                || self.apart_events.iter().any(|&(id, _)| id <= wait)
        }

        /// Reclaims completed fenced spans and fences unfenced spans.
        pub(crate) fn poll_retired<V: HostVmm>(&mut self, vmm: &V) {
            self.apart_events.retain(|&(_, ev)| !vmm.poll_event(ev));
            let untracked = &mut self.apart_untracked;
            self.apart_streams.retain(|&(id, s)| {
                let done = vmm.poll_stream(s);
                if done {
                    untracked.retain(|&x| x != id);
                }
                !done
            });
            self.orphans.retain(|&h| !vmm.release(h));
            let (spans, orphans) = (&mut self.spans, &mut self.orphans);
            self.ready_vas.retain(|&va| {
                let Some(span) = spans.get_mut(&va) else {
                    return false;
                };
                if reclaim_span(vmm, va, span, orphans) {
                    spans.remove(&va);
                    return false;
                }
                true
            });
            let fenced = std::mem::take(&mut self.fenced_vas);
            for va in fenced {
                let Some(span) = self.spans.get_mut(&va) else {
                    continue;
                };
                span.events.retain(|&ev| !vmm.poll_event(ev));
                let wait = span.apart_wait;
                if !span.events.is_empty() || self.apart_pending(wait) {
                    self.fenced_vas.push(va);
                    continue;
                }
                let span = self.spans.get_mut(&va).expect("span exists");
                span.safe_to_unmap = true;
                if reclaim_span(vmm, va, span, &mut self.orphans) {
                    self.spans.remove(&va);
                } else {
                    self.ready_vas.push(va);
                }
            }
            if !self.unfenced_vas.is_empty() && vmm.can_sync() {
                let unfenced = std::mem::take(&mut self.unfenced_vas);
                for va in unfenced {
                    if self.spans.contains_key(&va) && !self.attach_or_reclaim(vmm, va) {
                        self.unfenced_vas.push(va);
                    }
                }
            }
        }

        fn probe_gran<V: HostVmm>(&mut self, vmm: &V) -> Option<usize> {
            if let Some(cached) = self.gran {
                return cached;
            }
            match vmm.granularity(self.numa_id) {
                Granule::Size(g) if g > 0 => {
                    self.gran = Some(Some(g));
                    Some(g)
                }
                Granule::Unsupported => {
                    self.gran = Some(None);
                    None
                }
                Granule::Size(_) | Granule::Failed => None,
            }
        }

        fn attach_or_reclaim<V: HostVmm>(&mut self, vmm: &V, va: u64) -> bool {
            let Fences::Ready(events) = vmm.record_fences() else {
                return false;
            };
            let apart_wait = if self.apart_count() > 0 {
                self.apart_seq
            } else {
                0
            };
            let idle = events.is_empty() && apart_wait == 0;
            let Some(span) = self.spans.get_mut(&va) else {
                for ev in events {
                    vmm.destroy_event(ev);
                }
                return true;
            };
            if idle {
                span.safe_to_unmap = true;
                if reclaim_span(vmm, va, span, &mut self.orphans) {
                    self.spans.remove(&va);
                } else {
                    self.ready_vas.push(va);
                }
            } else {
                span.events = events;
                span.apart_wait = apart_wait;
                self.fenced_vas.push(va);
            }
            true
        }

        fn rollback<V: HostVmm>(&mut self, vmm: &V, va: u64, mut span: HostSpan) {
            if !reclaim_span(vmm, va, &mut span, &mut self.orphans) {
                span.retired = true;
                span.safe_to_unmap = true;
                self.spans.insert(va, span);
                self.ready_vas.push(va);
            }
        }

        /// Allocates a host-NUMA VMM span when eligible.
        pub(crate) fn alloc<V: HostVmm>(
            &mut self,
            vmm: &V,
            device: c_int,
            size: usize,
        ) -> Option<u64> {
            if !vmm.can_sync() {
                return None;
            }
            self.poll_retired(vmm);
            if !self.enabled || size == 0 || self.apart_count() > 0 {
                return None;
            }
            let gran = self.probe_gran(vmm).filter(|&g| size >= g)?;
            let aligned = size.checked_next_multiple_of(gran)?;
            let handle = vmm.create(aligned, self.numa_id)?;
            let Some(va) = vmm.reserve(aligned, gran) else {
                if !vmm.release(handle) {
                    self.orphans.push(handle);
                }
                return None;
            };
            if !vmm.map(va, aligned, handle) {
                self.rollback(vmm, va, HostSpan::new(aligned, handle, true, true));
                return None;
            }
            if !vmm.set_access(va, aligned, device, self.numa_id) {
                self.rollback(vmm, va, HostSpan::new(aligned, handle, false, true));
                return None;
            }
            let prev = self
                .spans
                .insert(va, HostSpan::new(aligned, handle, false, false));
            debug_assert!(prev.is_none());
            Some(va)
        }

        /// Marks `va` retired without issuing driver calls.
        pub(crate) fn retire(&mut self, va: u64) -> bool {
            match self.spans.get_mut(&va) {
                Some(span) => {
                    if !span.retired {
                        span.retired = true;
                        self.unfenced_vas.push(va);
                    }
                    true
                }
                None => false,
            }
        }

        /// Retires `va` and reclaims immediately or attaches stream fences.
        pub(crate) fn free<V: HostVmm>(&mut self, vmm: &V, va: u64) -> bool {
            if !vmm.can_sync() {
                return self.retire(va);
            }
            self.poll_retired(vmm);
            let Some(span) = self.spans.get_mut(&va) else {
                return false;
            };
            if span.retired {
                return true;
            }
            span.retired = true;
            if !self.attach_or_reclaim(vmm, va) {
                self.unfenced_vas.push(va);
            }
            true
        }

        /// Destroys all tracked fence and apart resources while context lives.
        pub(crate) fn destroy_events<V: HostVmm>(&mut self, vmm: &V) {
            for span in self.spans.values_mut() {
                span.events.drain(..).for_each(|ev| vmm.destroy_event(ev));
            }
            self.apart_events
                .drain(..)
                .for_each(|(_, ev)| vmm.destroy_event(ev));
            self.apart_streams
                .drain(..)
                .for_each(|(_, s)| vmm.destroy_stream(s));
        }

        fn clear_events(&mut self) {
            self.spans.values_mut().for_each(|s| s.events.clear());
            self.apart_events.clear();
            self.apart_streams.clear();
        }

        /// Releases orphans and safe spans without unsafe unmaps.
        pub(crate) fn release_safe<V: HostVmm>(&mut self, vmm: &V) {
            self.orphans.retain(|&h| !vmm.release(h));
            let (spans, orphans) = (&mut self.spans, &mut self.orphans);
            self.ready_vas.retain(|&va| {
                let Some(span) = spans.get_mut(&va) else {
                    return false;
                };
                if (span.unmapped || span.safe_to_unmap) && reclaim_span(vmm, va, span, orphans) {
                    spans.remove(&va);
                    return false;
                }
                true
            });
            self.orphans.retain(|&h| !vmm.release(h));
        }

        fn clear_queues(&mut self) {
            self.ready_vas.clear();
            self.fenced_vas.clear();
            self.unfenced_vas.clear();
        }

        /// Drains remaining spans into recoverable items and unrecoverable count.
        pub(crate) fn take_stranded(&mut self, ctx_safe: bool) -> (Vec<StrandedSpan>, usize) {
            self.clear_queues();
            let (mut out, mut pinned) = (Vec::new(), 0usize);
            for (va, s) in self.spans.drain() {
                if ctx_safe || s.safe_to_unmap || s.unmapped {
                    let s = StrandedSpan {
                        va,
                        aligned: s.aligned,
                        handle: s.handle,
                        unmapped: s.unmapped,
                        released: s.released,
                    };
                    out.push(s);
                } else {
                    pinned += 1;
                }
            }
            let orp = self.orphans.drain(..).map(|handle| StrandedSpan {
                handle,
                unmapped: true,
                ..Default::default()
            });
            out.extend(orp);
            (out, pinned)
        }

        /// Releases every remaining span once context work is finished.
        pub(crate) fn release_all<V: HostVmm>(&mut self, vmm: &V, destroy_evs: bool) {
            match destroy_evs {
                true => self.destroy_events(vmm),
                false => self.clear_events(),
            }
            self.clear_queues();
            for (&va, span) in &mut self.spans {
                span.retired = true;
                span.safe_to_unmap = true;
                span.events.clear();
                self.ready_vas.push(va);
            }
            self.poll_retired(vmm);
        }
    }
}
