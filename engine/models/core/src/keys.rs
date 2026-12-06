//! Pairs a model's config keys with the values files offer.

use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tessera_trace::hf::{Key, Named, Object, TEXT_CONFIG};

/// One source of config values, by name.
pub struct Offered {
    pub name: String,
    pub root: Value,
}

impl Offered {
    /// The JSON text `json`, named `name`.
    pub fn parse(name: &str, json: &str) -> Result<Self, String> {
        let root = serde_json::from_str(json).map_err(|e| format!("{name}: {e}"))?;
        Ok(Self::value(name, root))
    }

    /// The JSON value `root`, named `name`.
    pub fn value(name: &str, root: Value) -> Self {
        let name = name.into();
        Self { name, root }
    }
}

/// Optional context, expected names and notes on a failure.
#[derive(Debug, Default, PartialEq)]
struct Detail {
    context: Option<String>,
    expected: BTreeMap<String, String>,
    notes: Vec<String>,
}

/// Why read paths and offered sources do not pair off.
#[derive(Debug, PartialEq)]
pub struct Unresolved {
    /// The kind of source, such as "file" or "slice".
    pub source: &'static str,
    /// Paths absent from every source.
    pub missing: Vec<String>,
    /// Paths more than one candidate fits, with the candidates.
    pub ambiguous: Vec<(String, Vec<String>)>,
    /// Paths whose value the model cannot take, and why.
    pub misfit: Vec<(String, String)>,
    detail: Option<Box<Detail>>,
}

impl Unresolved {
    pub fn new(source: &'static str) -> Self {
        Self {
            source,
            missing: Vec::new(),
            ambiguous: Vec::new(),
            misfit: Vec::new(),
            detail: None,
        }
    }

    fn detail(&mut self) -> &mut Detail {
        self.detail.get_or_insert_with(Default::default)
    }

    /// Component and source label attached to this failure.
    pub fn context(&self) -> Option<&str> {
        self.detail.as_deref()?.context.as_deref()
    }

    /// Sets the component and source label on this failure.
    pub fn set_context(&mut self, context: impl Into<String>) {
        self.detail().context = Some(context.into());
    }

    /// Appends one note or recovery hint.
    pub fn push_note(&mut self, note: impl Into<String>) {
        self.detail().notes.push(note.into());
    }

    /// Appends notes on missing sources or recovery.
    pub fn extend_notes(&mut self, notes: impl IntoIterator<Item = String>) {
        let mut iter = notes.into_iter().peekable();
        if iter.peek().is_some() {
            self.detail().notes.extend(iter);
        }
    }

    /// Records a missing `path` and the `expected` name.
    pub fn missing_as(&mut self, path: String, expected: String) {
        self.detail().expected.insert(path.clone(), expected);
        self.missing.push(path);
    }

    pub fn is_empty(&self) -> bool {
        self.missing.is_empty() && self.ambiguous.is_empty() && self.misfit.is_empty()
    }
}

impl fmt::Display for Unresolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        let ctx = self.context();
        let indent = if ctx.is_some() { "  " } else { "" };
        if let Some(ctx) = ctx {
            write!(f, "{ctx}:")?;
            first = false;
        }
        let mut line = |args: fmt::Arguments<'_>| -> fmt::Result {
            if !first {
                writeln!(f)?;
            }
            first = false;
            write!(f, "{indent}{args}")
        };
        let expected = self.detail.as_deref().map(|d| &d.expected);
        for path in &self.missing {
            match expected.and_then(|e| e.get(path)) {
                Some(want) => line(format_args!(
                    "{path} (expected {want}): in no {}",
                    self.source
                ))?,
                None => line(format_args!("{path}: in no {}", self.source))?,
            }
        }
        for (path, held) in &self.ambiguous {
            line(format_args!("{path}: ambiguous across {}", held.join(", ")))?;
        }
        for (path, why) in &self.misfit {
            line(format_args!("{path}: {why}"))?;
        }
        if let Some(detail) = &self.detail {
            for note in &detail.notes {
                line(format_args!("{note}"))?;
            }
        }
        Ok(())
    }
}

impl std::error::Error for Unresolved {}

/// The keys a model reads. Earlier offers win.
pub struct Keys<'a> {
    offers: &'a [Offered],
    /// Paths read, by offer.
    read: BTreeSet<(usize, String)>,
    unresolved: Unresolved,
}

impl<'a> Keys<'a> {
    pub fn new(offers: &'a [Offered]) -> Self {
        Self {
            offers,
            read: BTreeSet::new(),
            unresolved: Unresolved::new("file"),
        }
    }

    /// The first of `paths` an offer holds, which must exist.
    pub fn need<T: DeserializeOwned + Default>(&mut self, paths: &[impl AsRef<str>]) -> T {
        match self.find(paths) {
            Some(Some(value)) => value,
            Some(None) => T::default(),
            None => {
                self.unresolved.missing.push(paths[0].as_ref().into());
                T::default()
            }
        }
    }

    /// The first of `paths` an offer holds, else `default`.
    pub fn or<T: DeserializeOwned>(&mut self, paths: &[impl AsRef<str>], default: T) -> T {
        self.find(paths).flatten().unwrap_or(default)
    }

    /// First matching path in the winning offer, else `default`.
    pub fn prefer<T: DeserializeOwned>(&mut self, paths: &[impl AsRef<str>], default: T) -> T {
        for (i, offer) in self.offers.iter().enumerate() {
            let mut chosen = None;
            for path in paths {
                let path = path.as_ref();
                if let Some(value) = lookup(&offer.root, path) {
                    self.read.insert((i, path.to_string()));
                    chosen.get_or_insert((path, value));
                }
            }
            if let Some((first, value)) = chosen {
                return match T::deserialize(value) {
                    Ok(value) => value,
                    Err(e) => {
                        self.misfit(first, format!("{}: {e}", offer.name));
                        default
                    }
                };
            }
        }
        default
    }

    /// All `names` under `at`, else `None`. Partial is a misfit.
    pub fn group<T: DeserializeOwned, const N: usize>(
        &mut self,
        at: &str,
        names: [&str; N],
    ) -> Option<[T; N]> {
        let mut held = Vec::with_capacity(N);
        for name in names {
            if let Some(value) = self.or::<Option<T>>(&[join(at, name)], None) {
                held.push(value);
            }
        }
        if held.is_empty() {
            return None;
        }
        let all = held.try_into().ok();
        if all.is_none() {
            self.misfit(at, format!("needs all of {}", names.join(", ")));
        }
        all
    }

    /// `key` from the first object in `at` holding it. Required.
    pub fn read<T: DeserializeOwned + Default>(&mut self, at: &At, key: impl Named<T>) -> T {
        self.need(&at.paths(key.name()))
    }

    /// As `read`, else `default` if `key` is absent.
    pub fn read_or<T: DeserializeOwned>(&mut self, at: &At, key: impl Named<T>, default: T) -> T {
        self.or(&at.paths(key.name()), default)
    }

    /// Checks `name` in each object of `at`, as `fixed` does.
    pub fn fix(&mut self, at: &At, name: &str, want: Value) {
        for path in at.paths(name) {
            self.fixed(&path, want.clone());
        }
    }

    /// Checks a value the graph fixes, if offered.
    pub fn fixed(&mut self, path: &str, want: Value) {
        if let Some(Some(held)) = self.find::<Value>(&[path])
            && held != want
        {
            self.misfit(path, format!("the graph fixes {want}, not {held}"));
        }
    }

    /// Records a value the caller found the model refuses.
    pub fn misfit(&mut self, path: &str, why: impl Into<String>) {
        self.unresolved.misfit.push((path.into(), why.into()));
    }

    /// Values beside read ones that nothing read, else the failures.
    pub fn finish(mut self) -> Result<Vec<String>, Unresolved> {
        if !self.unresolved.is_empty() {
            if !self.offers.is_empty() {
                let names: Vec<&str> = self.offers.iter().map(|o| o.name.as_str()).collect();
                self.unresolved
                    .set_context(format!("in {}", names.join(", ")));
            }
            return Err(self.unresolved);
        }
        let mut unread = Vec::new();
        for (i, offer) in self.offers.iter().enumerate() {
            let read: Vec<&str> = (self.read.iter())
                .filter(|(at, _)| *at == i)
                .map(|(_, path)| path.as_str())
                .collect();
            let parents: BTreeSet<&str> = read.iter().map(|p| parent(p)).collect();
            for at in parents {
                let Some(Value::Object(map)) = lookup(&offer.root, at) else {
                    continue;
                };
                for key in map.keys() {
                    let path = join(at, key);
                    let under = format!("{path}.");
                    if !read.iter().any(|r| *r == path || r.starts_with(&under)) {
                        unread.push(format!("{}: {path}", offer.name));
                    }
                }
            }
        }
        Ok(unread)
    }

    /// `None` when absent. `Some(None)` on a misfit.
    fn find<T: DeserializeOwned>(&mut self, paths: &[impl AsRef<str>]) -> Option<Option<T>> {
        let offers = self.offers;
        for (i, offer) in offers.iter().enumerate() {
            let mut held = Vec::new();
            for path in paths {
                let path = path.as_ref();
                if let Some(value) = lookup(&offer.root, path) {
                    held.push((path, value));
                }
            }
            let Some(&(first, value)) = held.first() else {
                continue;
            };
            for (path, _) in &held {
                self.read.insert((i, path.to_string()));
            }
            if held.iter().any(|(_, v)| *v != value) {
                let names = held.iter().map(|(p, _)| format!("{}: {p}", offer.name));
                self.unresolved
                    .ambiguous
                    .push((first.into(), names.collect()));
            }
            return Some(match T::deserialize(value) {
                Ok(value) => Some(value),
                Err(e) => {
                    self.misfit(first, format!("{}: {e}", offer.name));
                    None
                }
            });
        }
        None
    }
}

/// Objects that may hold a key, earlier first. Root is `""`.
#[derive(Clone, Debug)]
pub struct At(Vec<String>);

impl At {
    pub fn top() -> Self {
        Self(vec![String::new()])
    }

    /// Under `text_config` only.
    pub fn text() -> Self {
        Self::top().under(TEXT_CONFIG)
    }

    /// Under `text_config`, else at the root.
    pub fn text_or_top() -> Self {
        Self::text().or(Self::top())
    }

    /// At the root, else under `text_config`.
    pub fn top_or_text() -> Self {
        Self::top().or(Self::text())
    }

    /// These objects, then `then`'s.
    pub fn or(mut self, then: At) -> Self {
        self.0.extend(then.0);
        self
    }

    /// Each object's child `key`.
    pub fn under(&self, key: Key<Object>) -> Self {
        self.child(key.name)
    }

    /// Each object's named child object.
    pub fn child(&self, name: &str) -> Self {
        let mut out = Vec::new();
        for at in &self.0 {
            out.push(join(at, name));
        }
        Self(out)
    }

    /// `name` in each object.
    pub fn paths(&self, name: &str) -> Vec<String> {
        let mut out = Vec::new();
        for at in &self.0 {
            out.push(join(at, name));
        }
        out
    }

    /// `name` in the first object.
    pub fn path(&self, name: &str) -> String {
        join(&self.0[0], name)
    }
}

/// The value at dotted `path`, the root at `""`.
fn lookup<'v>(root: &'v Value, path: &str) -> Option<&'v Value> {
    if path.is_empty() {
        return Some(root);
    }
    let mut at = root;
    for key in path.split('.') {
        at = at.as_object()?.get(key)?;
    }
    Some(at)
}

fn parent(path: &str) -> &str {
    path.rsplit_once('.').map_or("", |(p, _)| p)
}

fn join(parent: &str, key: &str) -> String {
    match parent {
        "" => key.into(),
        _ => format!("{parent}.{key}"),
    }
}
