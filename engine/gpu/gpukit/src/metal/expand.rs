//! Splices `#include "x.metal"` headers in. Metal compiles one string.

use std::fmt::Write;

const NEEDLE: &str = "#include \"";

/// `#include "name.metal"` gives `Some(name)`. System includes pass.
fn parse_local_include(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix(NEEDLE)?;
    let name = &rest[..rest.find('"')?];
    name.ends_with(".metal").then_some(name)
}

/// Finds the next local include via single-byte `#` search.
fn find_needle(haystack: &str) -> Option<usize> {
    let mut at = 0;
    while let Some(rel) = haystack[at..].find('#') {
        let hit = at + rel;
        if haystack[hit..].starts_with(NEEDLE) {
            return Some(hit);
        }
        at = hit + 1;
    }
    None
}

fn write_header(out: &mut String, prefix: &str, label: &str) {
    out.push_str("#line 1 \"");
    out.push_str(prefix);
    out.push_str(label);
    out.push_str("\"\n");
}

fn write_resume(out: &mut String, line_num: u32, prefix: &str, label: &str) {
    let _ = writeln!(out, "#line {line_num} \"{prefix}{label}\"");
}

/// Expand quoted includes, with `#line` so errors name files.
pub(crate) fn expand(source: &str, includes: &[(&str, &str)]) -> String {
    let Some(first) = find_needle(source) else {
        let mut out = String::with_capacity(source.len() + 32);
        write_header(&mut out, "", "kernel.metal");
        out.push_str(source);
        return out;
    };
    let mut out = String::with_capacity(source.len() * 2 + 64);
    expand_from("", "kernel.metal", source, first, includes, &mut out);
    out
}

fn expand_into(
    prefix: &str,
    label: &str,
    source: &str,
    includes: &[(&str, &str)],
    out: &mut String,
) {
    out.reserve(source.len() + prefix.len() + label.len() + 16);
    if let Some(first) = find_needle(source) {
        expand_from(prefix, label, source, first, includes, out);
    } else {
        write_header(out, prefix, label);
        out.push_str(source);
    }
}

fn expand_from(
    prefix: &str,
    label: &str,
    source: &str,
    first: usize,
    includes: &[(&str, &str)],
    out: &mut String,
) {
    write_header(out, prefix, label);
    let (mut chunk_start, mut counted) = (0usize, 0usize);
    let mut line_num = 1_u32;
    let mut hit = first;
    loop {
        let line_start = source[..hit].rfind('\n').map_or(0, |i| i + 1);
        let line_end = source[hit..]
            .find('\n')
            .map_or(source.len(), |i| hit + i + 1);
        if let Some(name) = parse_local_include(&source[line_start..line_end]) {
            line_num += source[counted..line_start]
                .bytes()
                .filter(|&b| b == b'\n')
                .count() as u32;
            out.push_str(&source[chunk_start..line_start]);
            let content = includes
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, s)| *s)
                // A missing header is a build defect, so panic.
                .unwrap_or_else(|| {
                    panic!("expand: unknown include {name:?} (missing from the include table)")
                });
            let resume = line_num + 1;
            expand_into("include/", name, content, includes, out);
            write_resume(out, resume, prefix, label);
            chunk_start = line_end;
            counted = line_end;
            line_num = resume;
        }
        let Some(rel) = find_needle(&source[line_end..]) else {
            break;
        };
        hit = line_end + rel;
    }
    out.push_str(&source[chunk_start..]);
}
