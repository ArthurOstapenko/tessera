//! The UI loop: the session on the main thread.

use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use tern_sdk::{Error, Font, Options, Session, Surface, SurfaceOptions};

use crate::state::State;
use crate::{Msg, SHARED, Shared};

/// A connected session, before the command runs.
pub struct Ui {
    session: Session<Msg>,
    shared: Arc<Shared>,
}

/// How the command ended.
pub enum Ended<T> {
    Done(T),
    /// The person stopped the command.
    Stopped,
}

/// Handshakes on this thread. `None` without TSP.
pub fn connect() -> Option<Ui> {
    let options = Options::new().app("tesserax");
    let options = options.version(env!("CARGO_PKG_VERSION"));
    let session = Session::<Msg>::connect(options).ok()??;
    let waker = session.waker()?;
    let shared = Arc::new(Shared {
        state: Mutex::new(State::default()),
        changed: Condvar::new(),
        waker,
        start: Instant::now(),
    });
    assert!(
        SHARED.set(shared.clone()).is_ok(),
        "one connect for each process"
    );
    Some(Ui { session, shared })
}

/// Closes the views and restores the terminal.
pub fn leave() {
    let Some(shared) = SHARED.get().cloned() else {
        return;
    };
    shared.change(|s, _| s.leave = true);
    let _ = shared.wait(|_| None::<()>);
}

/// Joins the worker. Panics again if it did.
fn join<T>(handle: JoinHandle<thread::Result<T>>) -> T {
    match handle.join().expect("the command thread catches panics") {
        Ok(value) => value,
        Err(payload) => panic::resume_unwind(payload),
    }
}

/// Opens the flow surface once the first block exists.
fn open_flow(session: &mut Session<Msg>) -> Result<Surface, Error> {
    session.open(SurfaceOptions::flow().title("tesserax").font(Font::Sans))
}

/// Reads an image and sends it as a blob.
fn read_and_blob(session: &mut Session<Msg>, path: &Path, mime: &str) -> Result<String, ()> {
    let bytes = std::fs::read(path).map_err(|_| ())?;
    session.blob(bytes, Some(mime)).map_err(|_| ())
}

/// One loop pass: input, surfaces, previews, render.
fn body(
    session: &mut Session<Msg>,
    shared: &Arc<Shared>,
    sf: &mut Option<Surface>,
) -> Result<(), Error> {
    let input = session.next(None)?;
    if let Some(input) = input {
        shared.lock().input(input);
        shared.changed.notify_all();
    }
    if sf.is_none() && !shared.lock().is_empty() {
        *sf = Some(open_flow(session)?);
    }
    let previews = shared.lock().previews();
    for (index, path, mime) in previews {
        let blob = read_and_blob(session, &path, mime);
        shared.lock().preview(index, blob);
    }
    if let Some(surface) = *sf {
        let view = shared.lock().view(shared.now());
        session.render(surface, view)?;
    }
    Ok(())
}

impl Ui {
    /// Runs `work` on a thread and draws here.
    pub fn run<T: Send + 'static>(self, work: impl FnOnce() -> T + Send + 'static) -> Ended<T> {
        let Ui {
            mut session,
            shared,
        } = self;
        let ended = shared.clone();
        let handle = thread::Builder::new()
            .name("command".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let out = panic::catch_unwind(AssertUnwindSafe(work));
                ended.change(|s, now| s.finish(now));
                out
            })
            .expect("spawn the command thread");
        let mut sf = None;
        loop {
            let (done, quit, leave) = {
                let state = shared.lock();
                (state.done, state.quit, state.leave)
            };
            if quit {
                let _ = session.close();
                return Ended::Stopped;
            }
            if done {
                if let Some(surface) = sf {
                    let _ = session.render(surface, shared.lock().view(shared.now()));
                }
                let _ = session.close();
                return Ended::Done(join(handle));
            }
            if leave {
                let _ = session.close();
                shared.change(|s, _| s.closed = true);
                return Ended::Done(join(handle));
            }
            if body(&mut session, &shared, &mut sf).is_err() {
                drop(session);
                shared.change(|s, _| s.dead = true);
                let value = join(handle);
                println!("{}", shared.lock().view(shared.now()).plain(80));
                return Ended::Done(value);
            }
        }
    }
}
