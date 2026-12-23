//! A recipe's place: a directory, or one git commit.

use crate::{Error, io, pinned, safe_path};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, PartialEq)]
pub enum Source {
    Dir(PathBuf),
    /// A clone URL, a full commit hash and a folder.
    Git {
        url: String,
        commit: String,
        folder: Option<String>,
    },
}

impl Source {
    /// `git+<url>#<commit>[:<folder>]`, else a local directory.
    pub fn parse(text: &str) -> Result<Self, Error> {
        let refuse = |why| Err(Error::Source(text.into(), why));
        let Some(rest) = text.strip_prefix("git+") else {
            if text.contains("://") {
                return refuse("a remote recipe starts with git+");
            }
            return Ok(Source::Dir(text.into()));
        };
        let Some((url, commit, folder)) = split(rest) else {
            return refuse("a git recipe ends with #<commit>[:<folder>]");
        };
        if !pinned(commit) {
            return refuse("pin a full 40-digit commit");
        }
        if folder.is_some_and(|f| !safe_path(f)) {
            return refuse("name a folder inside the repository, as in :models/tiny");
        }
        let (url, commit) = (url.into(), commit.to_ascii_lowercase());
        let folder = folder.map(String::from);
        Ok(Source::Git {
            url,
            commit,
            folder,
        })
    }

    /// The local directory, cloned into `cache` first when needed.
    pub fn resolve(&self, cache: Option<&Path>) -> Result<PathBuf, Error> {
        match self {
            Source::Dir(dir) => Ok(dir.clone()),
            Source::Git {
                url,
                commit,
                folder,
            } => {
                let root = cache.ok_or(Error::NoCache)?.join("git");
                let dir = root.join(commit);
                if !dir.exists() {
                    let _lock = crate::hub::lock_dir(&root)?;
                    if !dir.exists() {
                        clone(url, commit, &dir)?;
                    }
                }
                let Some(folder) = folder else {
                    return Ok(dir);
                };
                let inside = dir.join(folder);
                // A symlink in the repository must not leave the clone.
                let real = dir.canonicalize().map_err(io(&dir))?;
                if !inside.is_dir() || !inside.canonicalize().is_ok_and(|p| p.starts_with(&real)) {
                    let at = format!("git+{url}#{commit}:{folder}");
                    return Err(Error::Source(at, "this commit has no such folder"));
                }
                Ok(inside)
            }
        }
    }
}

/// `<url>#<ref>[:<folder>]` in parts. Git refs cannot contain colons.
fn split(rest: &str) -> Option<(&str, &str, Option<&str>)> {
    let (url, at) = rest.split_once('#')?;
    Some(match at.split_once(':') {
        Some((name, folder)) => (url, name, Some(folder)),
        None => (url, at, None),
    })
}

/// Pins the tag or branch of a `git+` address.
pub fn pin(text: &str) -> Result<String, Error> {
    let parts = text.strip_prefix("git+").and_then(split);
    let Some((url, name, folder)) = parts.filter(|p| !p.1.is_empty() && !pinned(p.1)) else {
        return Ok(text.into());
    };
    // An annotated tag's `^{}` line holds the commit it names.
    let wanted = [
        format!("refs/tags/{name}^{{}}"),
        format!("refs/tags/{name}"),
        format!("refs/heads/{name}"),
    ];
    let [peeled, tag, branch] = wanted.each_ref().map(String::as_str);
    let args = ["ls-remote", "-q", "--", url, peeled, tag, branch];
    let listed = run(Path::new("."), &args)?;
    // Git matches each pattern against the tail of a ref.
    let commit_of = |want: &String| {
        let mut refs = listed.lines().filter_map(|line| line.split_once('\t'));
        refs.find(|(_, found)| found == want).map(|(c, _)| c)
    };
    let Some(commit) = wanted.iter().find_map(commit_of) else {
        let why = "no such tag or branch: a commit needs all 40 digits";
        return Err(Error::Source(text.into(), why));
    };
    let tail = folder.map(|f| format!(":{f}")).unwrap_or_default();
    Ok(format!("git+{url}#{commit}{tail}"))
}

/// Fetches one commit beside `dir`, then renames the fetched folder.
fn clone(url: &str, commit: &str, dir: &Path) -> Result<(), Error> {
    let part = dir.with_extension("part");
    let _ = std::fs::remove_dir_all(&part);
    std::fs::create_dir_all(&part).map_err(io(&part))?;
    let steps: [&[&str]; 3] = [
        &["init", "-q"],
        &["fetch", "-q", "--depth", "1", "--", url, commit],
        &["checkout", "-q", "--detach", "FETCH_HEAD"],
    ];
    for args in steps {
        run(&part, args)?;
    }
    std::fs::rename(&part, dir).map_err(io(dir))
}

/// Runs git in `dir`, keeping its error text on failure.
fn run(dir: &Path, args: &[&str]) -> Result<String, Error> {
    let fail = |said| Error::Command(format!("git {}", args.join(" ")), said);
    let out = Command::new("git").arg("-C").arg(dir).args(args).output();
    let out = out.map_err(|e| fail(e.to_string()))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    Err(fail(String::from_utf8_lossy(&out.stderr).trim().into()))
}
