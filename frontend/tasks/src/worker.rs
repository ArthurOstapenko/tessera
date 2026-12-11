//! A model on its own thread. Its runner cannot move.

use crate::Error;
use std::sync::{Mutex, mpsc};

type Work<T> = Box<dyn FnOnce(&mut T) + Send>;

/// `f`, run in this thread's check and sizing scopes.
pub(crate) fn scoped<R>(f: impl FnOnce() -> R + Send) -> impl FnOnce() -> R + Send {
    let check = tessera_engine::check::current_scope();
    let sizer = tessera_engine::sizer::current_scope();
    move || {
        let f = || match sizer {
            Some(scope) => scope.run(f),
            None => f(),
        };
        match check {
            Some(scope) => scope.run(f),
            None => f(),
        }
    }
}

/// Runs calls on `T` one at a time.
pub struct Worker<T> {
    work: Mutex<mpsc::Sender<Work<T>>>,
}

impl<T: 'static> Worker<T> {
    /// Calls `open` on a new thread, and waits for it.
    pub fn spawn(open: impl FnOnce() -> Result<T, Error> + Send + 'static) -> Result<Self, Error> {
        let (work, queue) = mpsc::channel::<Work<T>>();
        let (ready, opened) = mpsc::channel();
        let open = scoped(open);
        std::thread::spawn(move || match open() {
            Ok(mut model) => {
                let _ = ready.send(Ok(()));
                queue.iter().for_each(|w| w(&mut model));
            }
            Err(e) => drop(ready.send(Err(e))),
        });
        opened.recv().map_err(|_| "the model thread stopped")??;
        Ok(Self {
            work: Mutex::new(work),
        })
    }

    /// Runs `f` on the thread and waits for it.
    pub fn run<R: Send + 'static>(
        &self,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, Error> {
        let (task, response) = Self::task(f);
        self.send(task)?;
        Ok(response.recv().map_err(|_| "the model stopped")?)
    }

    /// Waits for the worker before handing over the input.
    pub fn run_while<R: Send + 'static>(
        &self,
        check: impl Fn() -> Result<(), Error>,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Result<R, Error> {
        check()?;
        let (invite, receive) = mpsc::sync_channel(0);
        self.send(Box::new(move |model| {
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
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err("the model stopped".into()),
                Err(mpsc::RecvTimeoutError::Timeout) => check()?,
            }
        };
        check()?;
        let (task, response) = Self::task(f);
        send.send(task).map_err(|_| "the model stopped")?;
        Ok(response.recv().map_err(|_| "the model stopped")?)
    }

    fn send(&self, task: Work<T>) -> Result<(), Error> {
        let worker = self.work.lock().map_err(|_| "the model stopped")?;
        worker
            .send(task)
            .map_err(|_| Error::from("the model stopped"))
    }

    fn task<R: Send + 'static>(
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> (Work<T>, mpsc::Receiver<R>) {
        let (answer, answered) = mpsc::channel();
        let scope = tessera_engine::check::current_scope();
        let task: Work<T> = Box::new(move |m| {
            let out = match scope {
                Some(scope) => scope.run(|| f(m)),
                None => f(m),
            };
            drop(answer.send(out));
        });
        (task, answered)
    }
}
