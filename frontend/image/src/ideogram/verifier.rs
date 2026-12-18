//! Strict Ideogram 4.6 JSON caption verifier (preserving JSON key order).

use serde_json::{Map, Value};

const TOP_LEVEL_KEYS: &[&str] = &[
    "high_level_description",
    "style_description",
    "compositional_deconstruction",
];

const STYLE_ORDER_PHOTO: &[&str] = &["aesthetics", "lighting", "photo", "medium", "color_palette"];
const STYLE_ORDER_NON_PHOTO: &[&str] = &[
    "aesthetics",
    "lighting",
    "medium",
    "art_style",
    "color_palette",
];
const STYLE_KNOWN: &[&str] = &[
    "aesthetics",
    "lighting",
    "photo",
    "art_style",
    "medium",
    "color_palette",
];
const COMP_ORDER: &[&str] = &["background", "elements"];
const ELEM_ORDER_OBJ: &[&str] = &["type", "bbox", "desc", "color_palette"];
const ELEM_ORDER_TEXT: &[&str] = &["type", "bbox", "text", "desc", "color_palette"];
const ELEM_KNOWN: &[&str] = &["type", "bbox", "text", "desc", "color_palette"];
const INSTR_ORDER: &[&str] = &[
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
];
const INSTR_ENTRY_ORDER: &[&str] = &["type", "desc"];
pub(crate) const STYLE_PALETTE_MAX: usize = 16;
pub(crate) const ELEM_PALETTE_MAX: usize = 5;

fn reorder(obj: &mut Map<String, Value>, order: &[&str]) {
    let mut sorted = Map::new();
    for &key in order {
        if let Some(value) = obj.shift_remove(key) {
            sorted.insert(key.to_owned(), value);
        }
    }
    sorted.append(obj);
    *obj = sorted;
}

pub(super) fn order_element(obj: &mut Map<String, Value>) {
    reorder(obj, ELEM_ORDER_TEXT);
}

/// Reorder a provider response, preserving unknown keys for validation.
pub(super) fn order_caption(val: &mut Value) {
    if let Some(style) = val
        .get_mut("style_description")
        .and_then(Value::as_object_mut)
    {
        let keys = if style.contains_key("photo") {
            STYLE_ORDER_PHOTO
        } else {
            STYLE_ORDER_NON_PHOTO
        };
        reorder(style, keys);
    }
    if let Some(comp) = val
        .get_mut("compositional_deconstruction")
        .and_then(Value::as_object_mut)
    {
        reorder(comp, COMP_ORDER);
        if let Some(elements) = comp.get_mut("elements").and_then(Value::as_array_mut) {
            for elem in elements.iter_mut().filter_map(Value::as_object_mut) {
                order_element(elem);
            }
        }
    }
}

/// Verifies T2I and I2I captions against the Ideogram 4.6 schema.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CaptionVerifier;

impl CaptionVerifier {
    /// Verifies a raw JSON string, including non-ASCII `\uXXXX` escape checks.
    pub fn verify_raw(&self, raw_text: &str) -> Vec<String> {
        let mut warnings = check_ensure_ascii_false(raw_text);
        match serde_json::from_str::<Value>(raw_text) {
            Ok(val) => warnings.extend(self.verify(&val)),
            Err(e) => warnings.push(format!("invalid JSON: {e}")),
        }
        warnings
    }

    /// Verifies a parsed JSON value (assuming `serde_json/preserve_order`).
    pub fn verify(&self, caption: &Value) -> Vec<String> {
        let mut warnings = Vec::new();
        let Some(obj) = caption.as_object() else {
            warnings.push("root: expected a JSON object".into());
            return warnings;
        };
        if let Some(ic) = obj.get("instruction_caption") {
            check_unknown(obj, &["instruction_caption"], "root", &mut warnings);
            verify_instruction_caption(ic, &mut warnings);
            return warnings;
        }
        check_unknown(obj, TOP_LEVEL_KEYS, "root", &mut warnings);
        if let Some(hld) = obj.get("high_level_description")
            && !hld.is_string()
        {
            warnings.push("high_level_description: expected a string".into());
        }
        if let Some(sd) = obj.get("style_description") {
            verify_style_description(sd, &mut warnings);
        }
        if let Some(cd) = obj.get("compositional_deconstruction") {
            verify_comp(cd, &mut warnings);
        } else {
            warnings.push("root: 'compositional_deconstruction' must exist".into());
        }
        warnings
    }
}

/// Warns when `\uXXXX` escapes represent non-ASCII without literal non-ASCII UTF-8.
fn check_ensure_ascii_false(raw: &str) -> Vec<String> {
    let bytes = raw.as_bytes();
    let mut found = Vec::new();
    let mut i = 0usize;
    while i + 6 <= bytes.len() {
        // Deliberate deviation: the reference also flags `\u` after `\\`.
        if bytes[i..].starts_with(br"\\") {
            i += 2;
            continue;
        }
        if bytes[i] == b'\\'
            && bytes[i + 1] == b'u'
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6])
            && let Ok(code) = u16::from_str_radix(hex, 16)
            && code >= 0x0080
        {
            found.push(&raw[i..i + 6]);
            i += 6;
            continue;
        }
        i += 1;
    }
    if found.is_empty() || raw.chars().any(|c| (c as u32) > 0x7F) {
        return Vec::new();
    }
    let mut uniq: Vec<&str> = found.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let show = uniq.iter().take(3).copied().collect::<Vec<_>>().join(", ");
    let extra = if uniq.len() > 3 { ", ..." } else { "" };
    vec![format!(
        "raw text: found {} non-ASCII unicode escape(s) (e.g. {show}{extra}) and no literal UTF-8; serialize with ensure_ascii=False",
        found.len()
    )]
}

fn check_unknown(obj: &Map<String, Value>, known: &[&str], path: &str, out: &mut Vec<String>) {
    let bad: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !known.contains(k))
        .collect();
    if !bad.is_empty() {
        out.push(format!("{path}: unknown keys {bad:?} (not in schema)"));
    }
}

fn check_order(obj: &Map<String, Value>, expected: &[&str], path: &str, out: &mut Vec<String>) {
    let present: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| expected.contains(k))
        .collect();
    if present.as_slice() != expected {
        out.push(format!(
            "{path}: key order is {present:?}, expected {expected:?}"
        ));
    }
    let extra: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !expected.contains(k))
        .collect();
    if !extra.is_empty() {
        out.push(format!(
            "{path}: keys {extra:?} are not allowed in this context"
        ));
    }
}

fn verify_instruction_caption(ic: &Value, out: &mut Vec<String>) {
    let Some(obj) = ic.as_object() else {
        out.push("instruction_caption: expected an object".into());
        return;
    };
    let missing: Vec<&str> = INSTR_ORDER
        .iter()
        .copied()
        .filter(|k| !obj.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        out.push(format!("instruction_caption: keys {missing:?} must exist"));
        return;
    }
    check_order(obj, INSTR_ORDER, "instruction_caption", out);
    if !obj["high_level_instruction"].is_string() {
        out.push("instruction_caption.high_level_instruction: expected a string".into());
    }
    for &key in &INSTR_ORDER[1..] {
        let Some(entries) = obj[key].as_array() else {
            out.push(format!("instruction_caption.{key}: expected a list"));
            continue;
        };
        for (i, entry) in entries.iter().enumerate() {
            let path = format!("instruction_caption.{key}[{i}]");
            let Some(eobj) = entry.as_object() else {
                out.push(format!("{path}: expected an object"));
                continue;
            };
            let miss: Vec<&str> = INSTR_ENTRY_ORDER
                .iter()
                .copied()
                .filter(|k| !eobj.contains_key(*k))
                .collect();
            if !miss.is_empty() {
                out.push(format!("{path}: keys {miss:?} must exist"));
                continue;
            }
            check_order(eobj, INSTR_ENTRY_ORDER, &path, out);
            for &field in INSTR_ENTRY_ORDER {
                if !eobj[field].is_string() {
                    out.push(format!("{path}.{field}: expected a string"));
                }
            }
        }
    }
}

fn verify_style_description(sd: &Value, out: &mut Vec<String>) {
    let Some(obj) = sd.as_object() else {
        out.push("style_description: expected an object".into());
        return;
    };
    check_unknown(obj, STYLE_KNOWN, "style_description", out);
    let has_photo = obj.contains_key("photo");
    let has_art = obj.contains_key("art_style");
    if has_photo && has_art {
        out.push("style_description: contains both 'photo' and 'art_style'".into());
        return;
    }
    if !has_photo && !has_art {
        out.push("style_description: expected one of 'photo' or 'art_style'".into());
        return;
    }
    let base = if has_photo {
        STYLE_ORDER_PHOTO
    } else {
        STYLE_ORDER_NON_PHOTO
    };
    let expected: Vec<&str> = base
        .iter()
        .copied()
        .filter(|&k| k != "color_palette" || obj.contains_key("color_palette"))
        .collect();
    check_order(obj, &expected, "style_description", out);
    if let Some(pal) = obj.get("color_palette") {
        verify_palette(
            pal,
            "style_description.color_palette",
            STYLE_PALETTE_MAX,
            out,
        );
    }
}

fn verify_comp(cd: &Value, out: &mut Vec<String>) {
    let Some(obj) = cd.as_object() else {
        out.push("compositional_deconstruction: expected an object".into());
        return;
    };
    let Some(bg) = obj.get("background") else {
        out.push("compositional_deconstruction: 'background' must exist".into());
        return;
    };
    if !bg.is_string() {
        out.push("compositional_deconstruction.background: expected a string".into());
        return;
    }
    let Some(elems) = obj.get("elements") else {
        out.push("compositional_deconstruction: 'elements' must exist".into());
        return;
    };
    check_order(obj, COMP_ORDER, "compositional_deconstruction", out);
    let Some(list) = elems.as_array() else {
        out.push("compositional_deconstruction.elements: expected a list".into());
        return;
    };
    for (i, elem) in list.iter().enumerate() {
        verify_element(i, elem, out);
    }
}

fn verify_element(i: usize, elem: &Value, out: &mut Vec<String>) {
    let path = format!("elements[{i}]");
    let Some(obj) = elem.as_object() else {
        out.push(format!("{path}: expected an object"));
        return;
    };
    check_unknown(obj, ELEM_KNOWN, &path, out);
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        out.push(format!("{path}: 'type' must exist and be 'obj' or 'text'"));
        return;
    };
    let base = match kind {
        "obj" => ELEM_ORDER_OBJ,
        "text" => ELEM_ORDER_TEXT,
        _ => {
            out.push(format!("{path}: 'type' must be 'obj' or 'text'"));
            return;
        }
    };
    let expected: Vec<&str> = base
        .iter()
        .copied()
        .filter(|&k| !matches!(k, "bbox" | "color_palette") || obj.contains_key(k))
        .collect();
    check_order(obj, &expected, &path, out);
    if let Some(bbox) = obj.get("bbox") {
        verify_bbox(i, bbox, out);
    }
    if let Some(pal) = obj.get("color_palette") {
        verify_palette(pal, &format!("{path}.color_palette"), ELEM_PALETTE_MAX, out);
    }
}

fn verify_palette(pal: &Value, path: &str, max_colors: usize, out: &mut Vec<String>) {
    let Some(arr) = pal.as_array() else {
        out.push(format!("{path}: expected a list"));
        return;
    };
    if arr.len() > max_colors {
        out.push(format!(
            "{path}: too many colors ({}), max {max_colors}",
            arr.len()
        ));
        return;
    }
    for (i, item) in arr.iter().enumerate() {
        let valid = item.as_str().is_some_and(|s| {
            let b = s.as_bytes();
            b.len() == 7
                && b[0] == b'#'
                && b[1..]
                    .iter()
                    .all(|c| matches!(c, b'0'..=b'9' | b'A'..=b'F'))
        });
        if !valid {
            out.push(format!(
                "{path}[{i}]: {item} is not a valid #RRGGBB hex color"
            ));
        }
    }
}

fn verify_bbox(i: usize, bbox: &Value, out: &mut Vec<String>) {
    let Some(arr) = bbox.as_array() else {
        out.push(format!(
            "elements[{i}].bbox: expected [ymin, xmin, ymax, xmax]"
        ));
        return;
    };
    if arr.len() != 4 {
        out.push(format!(
            "elements[{i}].bbox: expected [ymin, xmin, ymax, xmax]"
        ));
        return;
    }
    // Like the reference: Python's `bool` is an `int`.
    let int = |v: &Value| v.as_i64().or_else(|| v.as_bool().map(i64::from));
    let Some(vals) = arr.iter().map(int).collect::<Option<Vec<_>>>() else {
        out.push(format!("elements[{i}].bbox: all values must be int"));
        return;
    };
    if !vals.iter().all(|&v| (0..=1000).contains(&v)) {
        out.push(format!(
            "elements[{i}].bbox: values must be in [0, 1000], got {vals:?}"
        ));
    }
    if vals[0] > vals[2] {
        out.push(format!(
            "elements[{i}].bbox: ymin ({}) > ymax ({})",
            vals[0], vals[2]
        ));
    }
    if vals[1] > vals[3] {
        out.push(format!(
            "elements[{i}].bbox: xmin ({}) > xmax ({})",
            vals[1], vals[3]
        ));
    }
}
