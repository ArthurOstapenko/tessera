//! Include lines of a text whose backend has no flattener.

use super::E4M3_TABLE;

/// Texts an include line names in angle brackets.
const SHARED: &[(&str, &str)] = &[
    ("tessera/1/e4m3", E4M3_TABLE),
    ("tessera/1/num", include_str!("num.metal")),
];

/// The operand of an include line, with its brackets.
fn operand(line: &str) -> Option<&str> {
    line.trim().strip_prefix("#include").map(str::trim)
}

/// The file name inside a quoted operand.
fn file(op: &str) -> Option<&str> {
    op.strip_prefix('"')?.strip_suffix('"')
}

/// The files that include lines of `text` name in quotes.
pub(super) fn quoted(text: &str) -> impl Iterator<Item = &str> {
    text.lines().filter_map(|l| file(operand(l)?))
}

/// Gives the text of a same-crate file.
type Local<'a> = &'a dyn Fn(&str) -> Option<&'static str>;

/// The text one include operand names. Other operands stay.
fn named(op: &str, local: Local, open: &mut Vec<String>) -> Result<Option<String>, String> {
    if let Some(name) = file(op) {
        if open.iter().any(|o| o == name) {
            return Err(format!("{name:?} includes itself"));
        }
        let text = local(name).ok_or_else(|| format!("no registered file {name:?}"))?;
        open.push(name.into());
        let inner = resolve(text, local, open)?;
        open.pop();
        return Ok(Some(inner.unwrap_or_else(|| text.into())));
    }
    let Some(name) = op.strip_prefix('<').filter(|o| o.starts_with("tessera/")) else {
        return Ok(None);
    };
    let name = name.trim_end_matches('>');
    let hit = SHARED.iter().find(|s| s.0 == name);
    let hit = hit.ok_or_else(|| format!("no shared text <{name}>"))?;
    Ok(Some(hit.1.into()))
}

/// `text` with each included text in place, or `None` unchanged.
pub(super) fn resolve(
    text: &str,
    local: Local,
    open: &mut Vec<String>,
) -> Result<Option<String>, String> {
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for line in text.lines() {
        let found = match operand(line) {
            Some(op) => named(op, local, open)?,
            None => None,
        };
        changed |= found.is_some();
        out.push_str(found.as_deref().unwrap_or(line).trim_end_matches('\n'));
        out.push('\n');
    }
    Ok(changed.then_some(out))
}
