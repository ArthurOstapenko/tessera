//! Resumable Hub file streams through `.part` files, and request errors.

use crate::hub::{Get, TRIES, get_from};
use crate::{Error, io};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tessera_engine::note;
use tessera_engine::progress::Step;

/// How often a download checks its speed.
const WINDOW: Duration = Duration::from_secs(20);

/// Bytes a connection must bring in each `WINDOW`.
const FLOOR: u64 = 8 << 20;

pub(crate) fn part_of(path: &Path) -> PathBuf {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    PathBuf::from(part)
}

/// Streams `url` to `path` through a `.part` file.
pub(crate) fn pull(url: &str, path: &Path, get: Get, file: &Step) -> Result<(), Error> {
    let part = part_of(path);
    file.set(held(&part));
    // Tries since the file last grew.
    let mut tries = 1;
    loop {
        let before = held(&part);
        let Err(e) = resume(url, &part, get, file) else {
            break;
        };
        if matches!(e, Error::Refused(..)) {
            return Err(e);
        }
        if held(&part) > before {
            tries = 0;
        } else if tries == TRIES {
            return Err(e);
        }
        note!(get.progress, "tesserax: {e}: resuming");
        std::thread::sleep(Duration::from_secs(tries.into()));
        tries += 1;
    }
    std::fs::rename(&part, path).map_err(io(path))
}

pub(crate) fn held(part: &Path) -> u64 {
    std::fs::metadata(part).map_or(0, |m| m.len())
}

/// Adds the rest of `url` to `part`, counting into `file`.
fn resume(url: &str, part: &Path, get: Get, file: &Step) -> Result<(), Error> {
    let have = held(part);
    let response = match get_from(url, get.token, have) {
        Err(e) if matches!(*e, ureq::Error::Status(416, _)) => return Ok(()),
        other => other.map_err(|e| refusal(url)(*e))?,
    };
    let mut out = match response.status() {
        206 => std::fs::OpenOptions::new().append(true).open(part),
        _ => std::fs::File::create(part),
    }
    .map_err(io(part))?;
    if response.status() != 206 {
        file.set(0);
    }
    let mut reader = response.into_reader();
    let mut buf = vec![0; 1 << 16];
    let (mut since, mut brought) = (Instant::now(), 0);
    loop {
        let n = reader.read(&mut buf).map_err(io(part))?;
        if n == 0 {
            return Ok(());
        }
        out.write_all(&buf[..n]).map_err(io(part))?;
        file.add(n as u64);
        if let Some(whole) = get.whole {
            whole.add(n as u64);
        }
        brought += n as u64;
        if since.elapsed() >= WINDOW {
            if brought < FLOOR {
                return Err(Error::Http(url.into(), "slow connection".into()));
            }
            (since, brought) = (Instant::now(), 0);
        }
    }
}

pub(crate) fn http(url: &str) -> impl FnOnce(ureq::Error) -> Error + '_ {
    move |e| Error::Http(url.into(), e.to_string())
}

/// Like `http`, but final for statuses more tries cannot fix.
pub(crate) fn refusal(url: &str) -> impl FnOnce(ureq::Error) -> Error + '_ {
    move |e| {
        let page = url.split("/resolve/").next().unwrap_or(url);
        let why = match e {
            ureq::Error::Status(401, _) => {
                format!("gated or private: set HF_TOKEN, {}", terms(page))
            }
            ureq::Error::Status(403, _) => format!("access denied: {}", terms(page)),
            ureq::Error::Status(404, _) => "not found".into(),
            other => return http(url)(other),
        };
        Error::Refused(url.into(), why)
    }
}

/// The access a gated repository at `page` needs from HF_TOKEN.
pub(crate) fn terms(page: &str) -> String {
    format!("accept the model's terms on {page} with the account HF_TOKEN belongs to")
}
