//! Builds a plan's missing kernels on all cores.

use super::tally::Tally;
use crate::marks;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_gpukit::device::{Device, cached_prefixed, cached_source};
use tessera_run::Error;
use tessera_run::kernels::Pending;

/// Builds one kernel. Module loads take the context lock.
fn one<D: Device>(ctx: &D, job: &Pending) -> Result<D::Kernel, Error> {
    let kernel = match job {
        Pending::Fixed { text, entry } => match text.contains("TS_MARK") {
            true => cached_prefixed::<D>(marks::OFF, text, entry),
            false => cached_source::<D>(text, entry),
        },
        Pending::Made { text, entry, .. } => ctx.compile(text, entry),
    };
    Ok(kernel?)
}

/// Builds `jobs` in parallel. The first error stops the rest.
pub(super) fn all<D: Device>(
    ctx: &D,
    jobs: &[Pending],
    tally: &Tally,
) -> Result<Vec<D::Kernel>, Error> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let workers = cores.min(jobs.len());
    let next = AtomicUsize::new(0);
    let done: Mutex<Vec<Option<D::Kernel>>> = Mutex::new((0..jobs.len()).map(|_| None).collect());
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    let work = || {
        loop {
            if failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                return;
            }
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(at) else {
                return;
            };
            let token = tally.begin(job.entry());
            let built = one(ctx, job);
            tally.end(token);
            match built {
                Ok(kernel) => done.lock().unwrap_or_else(|e| e.into_inner())[at] = Some(kernel),
                Err(e) => {
                    failed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert(e);
                }
            }
        }
    };
    if workers <= 1 {
        work();
    } else {
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(work);
            }
        });
    }
    if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }
    let done = done.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok(done.into_iter().flatten().collect())
}
