//! A model on its own thread. Its runner cannot move.

use crate::Error;
use crate::api::Tokens;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};
use tessera_engine::metrics::{QueuedGuard, enter_request};
use tessera_tokenize::hf::Hf;

type Work<T> = Box<dyn FnOnce(&mut T) + Send>;

/// A lost worker channel, distinct from a failed request.
#[derive(Debug)]
pub struct Stopped(pub &'static str);

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Stopped {}

/// `f`, run in this thread's check and sizing scopes.
pub(crate) fn scoped<R>(f: impl FnOnce() -> R + Send) -> impl FnOnce() -> R + Send {
    let scopes = tessera_engine::sizer::Scopes::current();
    move || scopes.run(f)
}

/// Runs `open` on thread `name`, then `serve` with its state.
pub(crate) fn spawn_ready<S, M: Send + 'static, E: Into<Error> + Send + 'static>(
    name: &str,
    open: impl FnOnce() -> Result<(S, M), E> + Send + 'static,
    serve: impl FnOnce(S) + Send + 'static,
) -> Result<M, Error> {
    let (ready_tx, ready_rx) = mpsc::channel::<Result<M, E>>();
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || match open() {
            Ok((state, meta)) => {
                let _ = ready_tx.send(Ok(meta));
                serve(state);
            }
            Err(e) => drop(ready_tx.send(Err(e))),
        })?;
    let ready = ready_rx.recv();
    let meta = ready.map_err(|_| format!("{name} worker exited before loading"))?;
    meta.map_err(Into::into)
}

/// Runs calls on `T` one at a time.
pub struct Worker<T> {
    work: Mutex<mpsc::Sender<Work<T>>>,
    stopped: AtomicBool,
}

impl<T: 'static> Worker<T> {
    /// Calls `open` on a new thread, and waits for it.
    pub fn spawn(open: impl FnOnce() -> Result<T, Error> + Send + 'static) -> Result<Self, Error> {
        let (work, queue) = mpsc::channel::<Work<T>>();
        let open = scoped(move || open().map(|model| (model, ())));
        spawn_ready("tessera-model", open, move |mut model: T| {
            queue.iter().for_each(|w| w(&mut model));
        })?;
        Ok(Self {
            work: Mutex::new(work),
            stopped: AtomicBool::new(false),
        })
    }

    /// False after a lost request or reply channel.
    pub fn alive(&self) -> bool {
        !self.stopped.load(Ordering::Acquire)
    }

    fn stopped(&self) -> Stopped {
        self.stopped.store(true, Ordering::Release);
        Stopped("the model worker stopped")
    }

    /// Runs `f` on the thread and waits for it.
    pub fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, Error> {
        let (task, response) = Self::task(f);
        self.send(task)?;
        Ok(response.recv().map_err(|_| self.stopped())?)
    }

    /// Waits for the worker before handing over the input.
    pub fn run_while<R: Send + 'static>(
        &self,
        check: impl Fn() -> Result<(), Error>,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, Error> {
        check()?;
        let (invite, receive) = mpsc::sync_channel(0);
        let queued = QueuedGuard::enter();
        self.send(Box::new(move |model| {
            drop(queued);
            let (send, input) = mpsc::channel::<Work<T>>();
            if invite.send(send).is_ok()
                && let Ok(work) = input.recv()
            {
                work(model);
            }
        }))?;
        let poll = std::time::Duration::from_millis(50);
        let send = loop {
            match receive.recv_timeout(poll) {
                Ok(send) => break send,
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(self.stopped().into()),
                Err(mpsc::RecvTimeoutError::Timeout) => check()?,
            }
        };
        check()?;
        let (task, response) = Self::task(f);
        send.send(task).map_err(|_| self.stopped())?;
        Ok(response.recv().map_err(|_| self.stopped())?)
    }

    fn send(&self, task: Work<T>) -> Result<(), Error> {
        let worker = self.work.lock().map_err(|_| self.stopped())?;
        Ok(worker.send(task).map_err(|_| self.stopped())?)
    }

    fn task<R: Send + 'static>(
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> (Work<T>, mpsc::Receiver<R>) {
        let (answer, answered) = mpsc::channel();
        let scope = tessera_engine::check::current_scope();
        let queued = QueuedGuard::enter();
        let task: Work<T> = Box::new(move |m| {
            drop(queued);
            let _running = enter_request(0, true);
            let out = match scope {
                Some(scope) => scope.run(|| f(m)),
                None => f(m),
            };
            drop(_running);
            drop(answer.send(out));
        });
        (task, answered)
    }
}

/// A model that holds its own tokenizer.
pub trait Words: 'static {
    fn words(&self) -> &Hf;
}

impl<T: Words> Tokens for Worker<T> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.run(move |p| p.words().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.run(move |p| p.words().decode(&ids))
            .unwrap_or_default()
    }
}
