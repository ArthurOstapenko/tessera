//! `multipart/form-data` bodies.

fn parse_param<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    for line in header.lines() {
        let Some((hdr, val)) = line.split_once(':') else {
            continue;
        };
        if !hdr.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for part in val.split(';') {
            let Some((k, v)) = part.split_once('=') else {
                continue;
            };
            if k.trim().eq_ignore_ascii_case(key) {
                return Some(v.trim().trim_matches('"'));
            }
        }
    }
    None
}

/// One named field from a multipart form body.
pub struct FormPart<'a> {
    pub name: &'a str,
    pub filename: Option<&'a str>,
    pub data: &'a [u8],
}

/// Splits a `multipart/form-data` body into named parts.
pub fn multipart_parts<'a>(
    content_type: &str,
    body: &'a [u8],
) -> Result<Vec<FormPart<'a>>, &'static str> {
    let boundary = content_type
        .split(';')
        .find_map(|p| {
            let (k, v) = p.split_once('=')?;
            k.trim().eq_ignore_ascii_case("boundary").then_some(v)
        })
        .map(|v| v.trim().trim_matches('"'))
        .filter(|v| !v.is_empty())
        .ok_or("missing multipart boundary")?;
    let delim = format!("--{boundary}").into_bytes();
    let mut parts = Vec::new();
    let mut start = None;
    let mut offset = 0;
    for line in body.split_inclusive(|&b| b == b'\n') {
        let end = offset;
        offset += line.len();
        let Some(suffix) = line.strip_prefix(delim.as_slice()) else {
            continue;
        };
        let last = match suffix.trim_ascii_end() {
            b"" => false,
            b"--" => true,
            _ => continue,
        };
        if let Some(prev) = start.replace(offset)
            && let Some(field) = form_field(&body[prev..end])
        {
            parts.push(field);
        }
        if last {
            return Ok(parts);
        }
    }
    Err("missing closing multipart boundary")
}

fn form_field(part: &[u8]) -> Option<FormPart<'_>> {
    let part = part
        .strip_suffix(b"\r\n")
        .or_else(|| part.strip_suffix(b"\n"))
        .unwrap_or(part);
    let mut end = 0;
    let blank = part.split_inclusive(|&b| b == b'\n').find(|line| {
        if matches!(*line, b"\n" | b"\r\n") {
            return true;
        }
        end += line.len();
        false
    })?;
    let hdr = std::str::from_utf8(&part[..end]).ok()?;
    let data = &part[end + blank.len()..];
    Some(FormPart {
        name: parse_param(hdr, "name")?,
        filename: parse_param(hdr, "filename"),
        data,
    })
}

/// Trimmed non-empty UTF-8 form field value.
pub fn trim_field(data: &[u8]) -> Option<String> {
    let s = String::from_utf8_lossy(data).trim().to_string();
    (!s.is_empty()).then_some(s)
}
