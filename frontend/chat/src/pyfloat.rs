//! Floats in the layout of Python `repr`.

use minijinja::value::ValueKind;
use minijinja::{Error, Output, State, Value};

/// Formats finite floats as Python `repr` for template output.
pub(crate) fn format_value(
    out: &mut Output,
    state: &mut State,
    value: &Value,
) -> Result<(), Error> {
    if value.kind() == ValueKind::Number
        && !value.is_integer()
        && let Ok(f) = f64::try_from(value.clone())
        && f.is_finite()
        && let Ok(raw) = serde_json::to_string(&f)
    {
        return out.write_str(&repr(&raw)).map_err(Into::into);
    }
    minijinja::escape_formatter(out, state, value)
}

/// A finite `f64`'s JSON text, laid out as Python `repr`.
pub(crate) fn repr(text: &str) -> String {
    let (mantissa, exp) = match text.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i32>().expect("a JSON exponent is an integer")),
        None => (text, 0),
    };
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{int}{frac}");
    let digits = all.trim_start_matches('0');
    // The value is `0.digits` times ten to the `point`.
    let point = int.len() as i32 - (all.len() - digits.len()) as i32 + exp;
    let digits = digits.trim_end_matches('0');
    if digits.is_empty() {
        return format!("{sign}0.0");
    }
    if !(-3..=16).contains(&point) {
        let (head, tail) = digits.split_at(1);
        let dot = if tail.is_empty() { "" } else { "." };
        return format!("{sign}{head}{dot}{tail}e{:+03}", point - 1);
    }
    let len = digits.len() as i32;
    if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat(-point as usize))
    } else if point >= len {
        format!("{sign}{digits}{}.0", "0".repeat((point - len) as usize))
    } else {
        let (whole, part) = digits.split_at(point as usize);
        format!("{sign}{whole}.{part}")
    }
}
