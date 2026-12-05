//! Streams a tool-call block as call events, chunk by chunk.

use super::ResponseEvent;
use super::call::{json_wrapper_keys, parse_tool, transform_meta};
use super::closer::{
    cap_tag_emit, find_closers, find_closers_for, pick_tag_hit, safe_value_emit, tail_hold,
};
use super::json::{
    HeaderScan, RelaxedState, could_be_json_prefix, encode_tag_value, finish_relaxed,
    is_json_start, json_escape_inner, json_str, scan_json_header, step_relaxed,
};
use super::pattern::TagDelims;
use super::spec::{BlockSpec, Body, Opener, StringArgs};

/// Incremental parser state while inside `Mode::ToolCall`.
#[derive(Default)]
pub(super) enum ToolState {
    #[default]
    Start,
    /// Falls back to whole-block parsing on close.
    Buffer,
    /// Streams raw JSON body until the close tag.
    RawJson,
    /// Streams relaxed JSON with custom string delimiters or bare keys.
    RelaxedJson(RelaxedState),
    /// Streams tag-based key/value pairs as a JSON object.
    Tags(TagState),
    /// Streams the `arguments` JSON object from a literal-opened wrapper.
    JsonArgs {
        depth: usize,
        in_str: bool,
        escaped: bool,
        started: bool,
    },
    /// Consumes trailing wrapper bytes up to the block close tag.
    DrainClose,
}

pub(super) struct TagState {
    tool: String,
    phase: TagPhase,
}

pub(super) enum TagPhase {
    SeekKey {
        first: bool,
    },
    ReadKey {
        first: bool,
    },
    WaitValLead {
        first: bool,
        key: String,
    },
    DetectVal {
        first: bool,
        key: String,
        held: String,
    },
    StreamString,
}

/// Progress result of one tool-call streaming step.
pub(super) enum StepOutcome {
    Wait,
    Continue,
    Done,
}

impl ToolState {
    /// Whether `ToolCallStart` has already been emitted for this block.
    pub(super) fn started(&self) -> bool {
        !matches!(self, Self::Start | Self::Buffer)
    }

    /// Advances the active tool-call block using `buf`.
    pub(super) fn step(
        &mut self,
        spec: &BlockSpec,
        string_args: &StringArgs,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        match self {
            Self::Start => self.step_start(spec, buf, out, eof),
            Self::Buffer => step_buffer(spec, string_args, buf, out, eof),
            Self::RawJson => step_raw_json(spec, buf, out, eof),
            Self::RelaxedJson(state) => step_relaxed(spec, state, buf, out, eof),
            Self::Tags(_) => self.step_tags(spec, string_args, buf, out, eof),
            Self::JsonArgs { .. } => self.step_json_args(spec, buf, out, eof),
            Self::DrainClose => step_drain_close(spec, buf, eof),
        }
    }

    /// Flushes a truncated tool call when generation finishes.
    pub(super) fn finish(
        &mut self,
        spec: &BlockSpec,
        string_args: &StringArgs,
        rest: &str,
        out: &mut Vec<ResponseEvent>,
    ) {
        match self {
            Self::Start | Self::Buffer => {
                if let Some(calls) = parse_tool(spec, rest, rest.len(), string_args) {
                    out.extend(calls.into_iter().map(ResponseEvent::ToolCall));
                } else {
                    out.push(ResponseEvent::Content(rest.to_string()));
                }
            }
            Self::RawJson => {
                let tail = rest.trim_end();
                if !tail.is_empty() {
                    out.push(ResponseEvent::ToolCallArgs(tail.to_string()));
                }
                out.push(ResponseEvent::ToolCallEnd);
            }
            Self::RelaxedJson(state) => finish_relaxed(state, rest, out),
            Self::Tags(tags) => {
                finish_tags(tags, spec, string_args, rest, out);
                out.push(ResponseEvent::ToolCallEnd);
            }
            Self::JsonArgs { .. } => {
                if !rest.is_empty() {
                    out.push(ResponseEvent::ToolCallArgs(rest.to_string()));
                }
                out.push(ResponseEvent::ToolCallEnd);
            }
            Self::DrainClose => {}
        }
        *self = Self::Start;
    }

    fn step_start(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        if spec.close.needs_buffer() {
            *self = Self::Buffer;
            return StepOutcome::Continue;
        }
        match (&spec.open, &spec.body) {
            (
                Opener::Pattern { .. },
                Body::Tags {
                    delims: Some(_), ..
                },
            ) => self.start_pattern(spec, buf, out, false, eof),
            (Opener::Pattern { .. }, Body::Json(_)) => {
                self.start_pattern(spec, buf, out, true, eof)
            }
            (Opener::Literal(_), Body::Json(args))
                if args.string_delims.is_empty() && !args.unquoted_keys =>
            {
                match json_wrapper_keys(spec.transform.as_ref()) {
                    Some((nk, ak)) => self.start_json_wrapper(spec, buf, out, nk, ak, eof),
                    None => {
                        *self = Self::Buffer;
                        StepOutcome::Continue
                    }
                }
            }
            _ => {
                *self = Self::Buffer;
                StepOutcome::Continue
            }
        }
    }

    fn start_pattern(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        expect_json: bool,
        eof: bool,
    ) -> StepOutcome {
        let Some((caps, rest)) = spec.open.strip(buf) else {
            let from = spec.open.min_close_offset(buf);
            return match spec.close.find_from_for(buf, from, eof) {
                Some(_) => {
                    *self = Self::Buffer;
                    StepOutcome::Continue
                }
                None => StepOutcome::Wait,
            };
        };
        if rest.is_empty() {
            return StepOutcome::Wait;
        }
        let cut = buf.len() - rest.len();
        if expect_json {
            let trimmed = rest.trim_start();
            let valid_start = trimmed
                .as_bytes()
                .first()
                .is_some_and(|b| is_json_start(*b));
            if !valid_start {
                if spec.close.find_from_for(buf, cut, eof).is_some() {
                    *self = Self::Buffer;
                    return StepOutcome::Continue;
                }
                return StepOutcome::Wait;
            }
        }
        let Some(tmpl) = &spec.transform else {
            *self = Self::Buffer;
            return StepOutcome::Continue;
        };
        let Some((id, kind, name)) = transform_meta(tmpl, &caps) else {
            if let Body::Json(args) = &spec.body
                && args.string_delims.is_empty()
                && !args.unquoted_keys
                && let Some((nk, ak)) = json_wrapper_keys(Some(tmpl))
            {
                return self.start_json_wrapper(spec, buf, out, nk, ak, eof);
            }
            *self = Self::Buffer;
            return StepOutcome::Continue;
        };
        buf.drain(..cut);
        out.push(ResponseEvent::ToolCallStart {
            id,
            kind,
            name: name.clone(),
        });
        match &spec.body {
            Body::Tags { .. } => {
                out.push(ResponseEvent::ToolCallArgs("{".into()));
                *self = Self::Tags(TagState {
                    tool: name,
                    phase: TagPhase::SeekKey { first: true },
                });
            }
            Body::Json(args) if args.string_delims.is_empty() && !args.unquoted_keys => {
                let trim = buf.len() - buf.trim_start().len();
                buf.drain(..trim);
                *self = Self::RawJson;
            }
            Body::Json(_) => {
                *self = Self::RelaxedJson(RelaxedState::default());
            }
            Body::Text => unreachable!(),
        }
        StepOutcome::Continue
    }

    fn start_json_wrapper(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        name_key: &str,
        args_key: &str,
        eof: bool,
    ) -> StepOutcome {
        let Some((_, rest)) = spec.open.strip(buf) else {
            *self = Self::Buffer;
            return StepOutcome::Continue;
        };
        let open_len = buf.len() - rest.len();
        match scan_json_header(rest, name_key, args_key) {
            HeaderScan::Wait => match spec.close.find_from_for(buf, open_len, eof) {
                Some(_) => {
                    *self = Self::Buffer;
                    StepOutcome::Continue
                }
                None => StepOutcome::Wait,
            },
            HeaderScan::Fallback => {
                *self = Self::Buffer;
                StepOutcome::Continue
            }
            HeaderScan::Ready {
                id,
                kind,
                name,
                args_offset,
            } => {
                buf.drain(..open_len + args_offset);
                out.push(ResponseEvent::ToolCallStart { id, kind, name });
                *self = Self::JsonArgs {
                    depth: 0,
                    in_str: false,
                    escaped: false,
                    started: false,
                };
                StepOutcome::Continue
            }
        }
    }

    fn step_tags(
        &mut self,
        spec: &BlockSpec,
        string_args: &StringArgs,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        let Body::Tags {
            delims: Some(delims),
            ..
        } = &spec.body
        else {
            unreachable!()
        };
        let Self::Tags(TagState { tool, phase }) = self else {
            unreachable!()
        };
        let safe_end = if eof {
            buf.len()
        } else {
            buf.len() - spec.close.tail_hold(buf)
        };
        match phase {
            TagPhase::SeekKey { first } => {
                let first = *first;
                let key_at = buf.find(delims.key_open.as_str());
                let close = spec.close.find_for(buf, eof);
                match (key_at, close) {
                    (Some(at), c)
                        if c.is_none_or(|(end, _)| at + delims.key_open.len() <= end)
                            && (eof || c.is_some() || at + delims.key_open.len() <= safe_end) =>
                    {
                        buf.drain(..at);
                        *phase = TagPhase::ReadKey { first };
                        StepOutcome::Continue
                    }
                    (_, Some((at, len))) => close_tags(buf, out, at + len),
                    _ => {
                        let mut keep = tail_hold(buf, &[delims.key_open.as_str()])
                            .max(spec.close.tail_hold(buf));
                        if let Some(at) = key_at {
                            keep = keep.max(buf.len() - at);
                        }
                        buf.drain(..buf.len() - keep);
                        StepOutcome::Wait
                    }
                }
            }
            TagPhase::ReadKey { first } => {
                let first = *first;
                let start = delims.key_open.len();
                let tail = &buf[start..];
                let close = spec.close.find_for(buf, eof);
                let key_hit = find_key_end(tail, delims);
                if let Some(nl) = delims.key_forbid_nl.then(|| tail.find('\n')).flatten()
                    && key_hit.is_none_or(|(k, _)| nl < k)
                {
                    if let Some((c_at, c_len)) = close
                        && c_at <= start + nl
                    {
                        return close_tags(buf, out, c_at + c_len);
                    }
                    if eof || close.is_some() || start + nl < safe_end {
                        return reject_key(buf, phase, first);
                    }
                    return StepOutcome::Wait;
                }
                if let Some((k, end)) = key_hit
                    && close.is_none_or(|(c_at, _)| start + end <= c_at)
                    && (eof || close.is_some() || start + end <= safe_end)
                {
                    if delims.key_nonempty && k == 0 {
                        return reject_key(buf, phase, first);
                    }
                    let key = tail[..k].to_string();
                    buf.drain(..start + end);
                    *phase = next_after_val_open(delims, first, key);
                    return StepOutcome::Continue;
                }
                if let Some((at, len)) = close {
                    return close_tags(buf, out, at + len);
                }
                StepOutcome::Wait
            }
            TagPhase::WaitValLead { first, key } => {
                if buf.is_empty() {
                    return StepOutcome::Wait;
                }
                if buf.starts_with('\n') {
                    buf.drain(..1);
                }
                let first = *first;
                let key = std::mem::take(key);
                *phase = TagPhase::DetectVal {
                    first,
                    key,
                    held: String::new(),
                };
                StepOutcome::Continue
            }
            TagPhase::DetectVal { first, key, held } => {
                let val_needles = delims.val_needles();
                let val_hit = find_closers_for(buf, &delims.val_close, eof);
                let blk_hit = spec.close.find_for(buf, eof);
                let val_safe = buf.len() - usize::from(!eof) * tail_hold(buf, &val_needles);
                if let Some(hit) = pick_tag_hit(val_hit, blk_hit, safe_end, val_safe, eof) {
                    held.push_str(&buf[..hit.at]);
                    buf.drain(..hit.drain);
                    if hit.trim && delims.trim_trail_nl && held.ends_with('\n') {
                        held.pop();
                    }
                    let prefix = if *first { "" } else { "," };
                    let suffix = if hit.done { "}" } else { "" };
                    let encoded = encode_value(string_args, tool, key, held);
                    out.push(ResponseEvent::ToolCallArgs(format!(
                        "{prefix}{}:{encoded}{suffix}",
                        json_str(key)
                    )));
                    if hit.done {
                        out.push(ResponseEvent::ToolCallEnd);
                        return StepOutcome::Done;
                    }
                    *phase = TagPhase::SeekKey { first: false };
                    return StepOutcome::Continue;
                }
                let raw = safe_value_emit(buf, &val_needles, &spec.close, delims.trim_trail_nl);
                let emit = cap_tag_emit(buf, raw, val_hit, blk_hit, delims.trim_trail_nl);
                if emit > 0 {
                    held.push_str(&buf[..emit]);
                    buf.drain(..emit);
                }
                if !held.is_empty()
                    && (keep_str(string_args, tool, key) || !could_be_json_prefix(held))
                {
                    let prefix = if *first { "" } else { "," };
                    let body = json_escape_inner(held);
                    out.push(ResponseEvent::ToolCallArgs(format!(
                        "{prefix}{}:\"{body}",
                        json_str(key)
                    )));
                    *phase = TagPhase::StreamString;
                    return StepOutcome::Continue;
                }
                StepOutcome::Wait
            }
            TagPhase::StreamString => {
                let val_needles = delims.val_needles();
                let val_hit = find_closers_for(buf, &delims.val_close, eof);
                let blk_hit = spec.close.find_for(buf, eof);
                let val_safe = buf.len() - usize::from(!eof) * tail_hold(buf, &val_needles);
                if let Some(hit) = pick_tag_hit(val_hit, blk_hit, safe_end, val_safe, eof) {
                    let mut chunk = &buf[..hit.at];
                    if hit.trim && delims.trim_trail_nl {
                        chunk = chunk.strip_suffix('\n').unwrap_or(chunk);
                    }
                    let escaped = json_escape_inner(chunk);
                    let suffix = if hit.done { "\"}" } else { "\"" };
                    buf.drain(..hit.drain);
                    out.push(ResponseEvent::ToolCallArgs(format!("{escaped}{suffix}")));
                    if hit.done {
                        out.push(ResponseEvent::ToolCallEnd);
                        return StepOutcome::Done;
                    }
                    *phase = TagPhase::SeekKey { first: false };
                    return StepOutcome::Continue;
                }
                let raw = safe_value_emit(buf, &val_needles, &spec.close, delims.trim_trail_nl);
                let emit = cap_tag_emit(buf, raw, val_hit, blk_hit, delims.trim_trail_nl);
                if emit > 0 {
                    let escaped = json_escape_inner(&buf[..emit]);
                    buf.drain(..emit);
                    out.push(ResponseEvent::ToolCallArgs(escaped));
                }
                StepOutcome::Wait
            }
        }
    }

    fn step_json_args(
        &mut self,
        spec: &BlockSpec,
        buf: &mut String,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> StepOutcome {
        let Self::JsonArgs {
            depth,
            in_str,
            escaped,
            started,
        } = self
        else {
            unreachable!()
        };
        let close = spec.close.find_for(buf, eof);
        let limit = match close {
            Some((at, _)) => at,
            None => buf.len() - spec.close.tail_hold(buf),
        };
        let bytes = buf.as_bytes();
        let mut end = None;
        for (i, &b) in bytes[..limit].iter().enumerate() {
            if *in_str {
                if *escaped {
                    *escaped = false;
                } else if b == b'\\' {
                    *escaped = true;
                } else if b == b'"' {
                    *in_str = false;
                }
                continue;
            }
            match b {
                b'"' => *in_str = true,
                b'{' => {
                    *depth += 1;
                    *started = true;
                }
                b'}' => {
                    *depth = depth.saturating_sub(1);
                    if *started && *depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(cut) = end {
            out.push(ResponseEvent::ToolCallArgs(buf[..cut].to_string()));
            out.push(ResponseEvent::ToolCallEnd);
            buf.drain(..cut);
            *self = Self::DrainClose;
            return StepOutcome::Continue;
        }
        if limit > 0 {
            out.push(ResponseEvent::ToolCallArgs(buf[..limit].to_string()));
            buf.drain(..limit);
        }
        if let Some((at, len)) = spec.close.find_for(buf, eof) {
            buf.drain(..at + len);
            out.push(ResponseEvent::ToolCallEnd);
            return StepOutcome::Done;
        }
        StepOutcome::Wait
    }
}

fn step_buffer(
    spec: &BlockSpec,
    string_args: &StringArgs,
    buf: &mut String,
    out: &mut Vec<ResponseEvent>,
    eof: bool,
) -> StepOutcome {
    let from = match spec.open.strip(buf) {
        Some((_, rest)) => buf.len() - rest.len(),
        None => spec.open.min_close_offset(buf),
    };
    let Some((at, len)) = spec.close.find_from_for(buf, from, eof) else {
        return StepOutcome::Wait;
    };
    let is_tags = matches!(spec.body, Body::Tags { .. });
    if !eof && is_tags {
        return StepOutcome::Wait;
    }
    let raw_end = at + len;
    let context_end = if is_tags { buf.len() } else { raw_end };
    match parse_tool(spec, &buf[..context_end], at, string_args) {
        Some(calls) => out.extend(calls.into_iter().map(ResponseEvent::ToolCall)),
        None => out.push(ResponseEvent::Content(buf[..raw_end].to_string())),
    }
    buf.drain(..raw_end);
    StepOutcome::Done
}

fn step_raw_json(
    spec: &BlockSpec,
    buf: &mut String,
    out: &mut Vec<ResponseEvent>,
    eof: bool,
) -> StepOutcome {
    if let Some((at, len)) = spec.close.find_for(buf, eof) {
        let tail = buf[..at].trim_end();
        if !tail.is_empty() {
            out.push(ResponseEvent::ToolCallArgs(tail.to_string()));
        }
        buf.drain(..at + len);
        out.push(ResponseEvent::ToolCallEnd);
        return StepOutcome::Done;
    }
    let keep = spec.close.tail_hold(buf);
    let emit = buf.len() - keep;
    if emit > 0 {
        out.push(ResponseEvent::ToolCallArgs(buf[..emit].to_string()));
        buf.drain(..emit);
    }
    StepOutcome::Wait
}

fn step_drain_close(spec: &BlockSpec, buf: &mut String, eof: bool) -> StepOutcome {
    if let Some((at, len)) = spec.close.find_for(buf, eof) {
        buf.drain(..at + len);
        return StepOutcome::Done;
    }
    let keep = spec.close.tail_hold(buf);
    buf.drain(..buf.len() - keep);
    StepOutcome::Wait
}

fn keep_str(string_args: &StringArgs, tool: &str, key: &str) -> bool {
    string_args.get(tool).is_some_and(|keys| keys.contains(key))
}

fn encode_value(string_args: &StringArgs, tool: &str, key: &str, raw: &str) -> String {
    if keep_str(string_args, tool, key) {
        json_str(raw)
    } else {
        encode_tag_value(raw)
    }
}

fn finish_tags(
    tags: &mut TagState,
    spec: &BlockSpec,
    string_args: &StringArgs,
    rest: &str,
    out: &mut Vec<ResponseEvent>,
) {
    let Body::Tags {
        delims: Some(delims),
        ..
    } = &spec.body
    else {
        return;
    };
    match &mut tags.phase {
        TagPhase::StreamString => {
            let mut chunk = rest;
            if let Some((at, _)) = find_closers(chunk, &delims.val_close) {
                chunk = &chunk[..at];
            }
            if delims.trim_trail_nl {
                chunk = chunk.strip_suffix('\n').unwrap_or(chunk);
            }
            if !chunk.is_empty() {
                out.push(ResponseEvent::ToolCallArgs(json_escape_inner(chunk)));
            }
        }
        TagPhase::DetectVal { first, key, held } => {
            held.push_str(rest);
            if !held.is_empty() {
                let prefix = if *first { "" } else { "," };
                let encoded = encode_value(string_args, &tags.tool, key, held);
                out.push(ResponseEvent::ToolCallArgs(format!(
                    "{prefix}{}:{encoded}",
                    json_str(key)
                )));
            }
        }
        _ => {}
    }
}

fn next_after_val_open(delims: &TagDelims, first: bool, key: String) -> TagPhase {
    if delims.trim_lead_nl {
        TagPhase::WaitValLead { first, key }
    } else {
        TagPhase::DetectVal {
            first,
            key,
            held: String::new(),
        }
    }
}

fn close_tags(buf: &mut String, out: &mut Vec<ResponseEvent>, drain: usize) -> StepOutcome {
    buf.drain(..drain);
    out.push(ResponseEvent::ToolCallArgs("}".into()));
    out.push(ResponseEvent::ToolCallEnd);
    StepOutcome::Done
}

fn reject_key(buf: &mut String, phase: &mut TagPhase, first: bool) -> StepOutcome {
    buf.drain(..buf.chars().next().map_or(1, char::len_utf8));
    *phase = TagPhase::SeekKey { first };
    StepOutcome::Continue
}

fn find_key_end(tail: &str, delims: &TagDelims) -> Option<(usize, usize)> {
    if delims.val_open.is_empty() {
        let k = tail.find(delims.key_close.as_str())?;
        return Some((k, k + delims.key_close.len()));
    }
    let mut pos = 0;
    while let Some(rel) = tail[pos..].find(delims.key_close.as_str()) {
        let k = pos + rel;
        let after_kc = k + delims.key_close.len();
        let ws_end = after_kc
            + tail[after_kc..]
                .find(|c: char| !c.is_whitespace())
                .unwrap_or(tail.len() - after_kc);
        if tail[ws_end..].starts_with(delims.val_open.as_str()) {
            return Some((k, ws_end + delims.val_open.len()));
        }
        pos = k + tail[k..].chars().next().map_or(1, char::len_utf8);
    }
    None
}
