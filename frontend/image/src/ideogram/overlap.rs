//! Host work beside device work, one item apart.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use tessera_tasks::Error;

/// Runs `make` here and `finish` on a worker, in order.
pub(super) fn pipelined<I, T: Send, U: Send>(
    items: impl IntoIterator<Item = I>,
    mut make: impl FnMut(I) -> Result<T, Error>,
    finish: impl Fn(T) -> Result<U, Error> + Sync,
) -> Result<Vec<U>, Error> {
    let failed = AtomicBool::new(false);
    std::thread::scope(|s| {
        let (tx, rx) = sync_channel::<T>(1);
        let worker = s.spawn(|| {
            let mut done = Vec::new();
            for made in rx {
                match finish(made) {
                    Ok(u) => done.push(u),
                    Err(e) => {
                        failed.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
            Ok(done)
        });
        let mut made = Ok(());
        for item in items {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let sent = match make(item) {
                Ok(t) => tx.send(t).is_ok(),
                Err(e) => {
                    made = Err(e);
                    false
                }
            };
            if !sent {
                break;
            }
        }
        drop(tx);
        let done = match worker.join() {
            Ok(done) => done,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        // A `finish` error wins: it belongs to an earlier item.
        let done = done?;
        made.map(|()| done)
    })
}
