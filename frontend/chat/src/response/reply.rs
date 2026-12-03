//! The incremental parser for one assistant reply.

use super::ResponseEvent;
use super::ResponseParser;
use super::closer::tail_hold;
use super::spec::Opener;
use super::tool_stream::{StepOutcome, ToolState};

/// Where a reply stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Text,
    Thinking,
    /// Inside a framed content block.
    Content,
    ToolCall,
    /// Inside an `outer` run of calls.
    Calls,
    Closed,
}

/// A marker the stream found, or a block end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Hit {
    Thinking,
    Content,
    ToolCall,
    Calls,
    Close,
    End,
}

/// Picks the next mode after each hit.
pub(super) trait Turns: Send {
    fn next(&mut self, mode: Mode, hit: Hit) -> Mode;
}

/// Thinking, calls and `outer` runs as the template declares.
#[derive(Default)]
pub(super) struct Blocks {
    /// A call ends back inside an `outer` run.
    calls: bool,
}

impl Turns for Blocks {
    fn next(&mut self, mode: Mode, hit: Hit) -> Mode {
        match (mode, hit) {
            (Mode::Closed, _) | (_, Hit::Close) => Mode::Closed,
            (Mode::Text, Hit::Thinking) => Mode::Thinking,
            (Mode::Text, Hit::Content) => Mode::Content,
            (Mode::Text | Mode::Calls, Hit::ToolCall) => Mode::ToolCall,
            (Mode::Text, Hit::Calls) => {
                self.calls = true;
                Mode::Calls
            }
            (Mode::ToolCall, Hit::End) if self.calls => Mode::Calls,
            _ => {
                self.calls = false;
                Mode::Text
            }
        }
    }
}

#[derive(Clone, Copy)]
struct TokenSpan {
    token: usize,
    start: usize,
    end: usize,
    counted: bool,
}

/// Incremental state machine for one assistant reply.
pub struct ResponseStream<'a> {
    parser: &'a ResponseParser,
    parse_tools: bool,
    mode: Mode,
    /// Prompt opened thinking and the closer has not appeared yet.
    initial_thinking: bool,
    /// `buf` starts with an unstripped pattern opener.
    opening: bool,
    /// Picks each next mode.
    turns: Box<dyn Turns>,
    buf: String,
    /// Drops newlines that open the content after a thinking block.
    lead: bool,
    /// Active incremental tool-call state.
    tool: ToolState,
    /// Confirmed reasoning tokens pushed so far.
    reasoning_tokens: usize,
    /// Auto-assigned token counter for `push`.
    next_token: usize,
    /// Most recent token id pushed via `push_for`.
    last_token: usize,
    /// Whether `last_token` was already counted as reasoning.
    last_counted: bool,
    /// Buffered token byte ranges in `buf`.
    spans: Vec<TokenSpan>,
}

impl<'a> ResponseStream<'a> {
    /// Number of pushed chunks that contributed to thinking blocks.
    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    /// Whether prompt-opened thinking stayed open until stream end.
    pub fn unclosed_initial_thinking(&self) -> bool {
        self.initial_thinking && self.mode == Mode::Thinking
    }

    /// Feeds raw decoded text and appends completed events.
    pub fn push(&mut self, piece: &str, out: &mut Vec<ResponseEvent>) {
        self.next_token += 1;
        self.push_for(self.next_token, piece, out);
    }

    /// Feeds decoded text tagged with its monotonic `token` id.
    pub fn push_for(&mut self, token: usize, piece: &str, out: &mut Vec<ResponseEvent>) {
        if self.mode == Mode::Closed {
            return;
        }
        let start = self.buf.len();
        self.buf.push_str(piece);
        if token == self.last_token {
            if let Some(last) = self.spans.last_mut()
                && last.token == token
            {
                last.end = self.buf.len();
            } else {
                self.spans.push(TokenSpan {
                    token,
                    start,
                    end: self.buf.len(),
                    counted: self.last_counted,
                });
            }
        } else {
            self.last_token = token;
            self.last_counted = false;
            self.spans.push(TokenSpan {
                token,
                start,
                end: self.buf.len(),
                counted: false,
            });
        }
        if !piece.is_empty() {
            self.drain(out, false);
        }
    }

    /// Flushes remaining buffered text when generation ends.
    pub fn finish(&mut self, out: &mut Vec<ResponseEvent>) {
        if self.mode == Mode::Closed {
            self.buf.clear();
            self.spans.clear();
            return;
        }
        self.drain(out, true);
        if self.mode == Mode::Closed {
            self.buf.clear();
            self.spans.clear();
            return;
        }
        if self.mode == Mode::ToolCall
            && let Some(spec) = &self.parser.tool_calls
            && (self.tool.started() || !self.buf.is_empty())
        {
            let rest = std::mem::take(&mut self.buf);
            self.spans.clear();
            self.tool.finish(spec, &rest, out);
            return;
        }
        if self.buf.is_empty() {
            if self.mode == Mode::Thinking && !self.opening {
                self.count_all_spans();
            } else {
                self.spans.clear();
            }
            return;
        }
        let mut rest = std::mem::take(&mut self.buf);
        if std::mem::take(&mut self.opening) {
            let reasoning = self.mode == Mode::Thinking;
            match self.opener_len(&rest, reasoning) {
                Some(cut) => {
                    self.shift_spans(cut, reasoning);
                    drop(rest.drain(..cut));
                }
                None => {
                    self.spans.clear();
                    self.mode = self.turns.next(self.mode, Hit::End);
                }
            }
            if rest.is_empty() {
                if self.mode == Mode::Thinking {
                    self.count_all_spans();
                } else {
                    self.spans.clear();
                }
                return;
            }
        }
        match self.mode {
            Mode::Thinking => {
                self.count_all_spans();
                out.push(ResponseEvent::Reasoning(rest));
            }
            Mode::Text | Mode::Content | Mode::ToolCall | Mode::Calls => {
                self.spans.clear();
                out.push(ResponseEvent::Content(rest));
            }
            Mode::Closed => {}
        }
    }

    fn drain_buf(&mut self, cut: usize, reasoning: bool) {
        if cut == 0 {
            return;
        }
        self.buf.drain(..cut);
        self.shift_spans(cut, reasoning);
    }

    fn shift_spans(&mut self, cut: usize, reasoning: bool) {
        if cut == 0 {
            return;
        }
        let mut kept = 0;
        for i in 0..self.spans.len() {
            let mut span = self.spans[i];
            if reasoning && !span.counted && span.start < cut {
                span.counted = true;
                self.reasoning_tokens += 1;
                if span.token == self.last_token {
                    self.last_counted = true;
                }
            }
            if span.end > cut || (span.start == span.end && span.start == cut) {
                span.start = span.start.saturating_sub(cut);
                span.end -= cut;
                self.spans[kept] = span;
                kept += 1;
            }
        }
        self.spans.truncate(kept);
    }

    fn count_all_spans(&mut self) {
        for span in &self.spans {
            if !span.counted {
                self.reasoning_tokens += 1;
                if span.token == self.last_token {
                    self.last_counted = true;
                }
            }
        }
        self.spans.clear();
    }

    fn drain(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) {
        loop {
            let moved = match self.mode {
                Mode::Text => self.step_text(out, eof),
                Mode::Thinking => self.step_text_block(true, out, eof),
                Mode::Content => self.step_text_block(false, out, eof),
                Mode::ToolCall => self.step_tool(out, eof),
                Mode::Calls => self.step_calls(eof),
                Mode::Closed => false,
            };
            if !moved {
                break;
            }
        }
    }

    fn step_text(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) -> bool {
        if self.lead {
            let kept = self.buf.trim_start_matches('\n').len();
            self.drain_buf(self.buf.len() - kept, false);
            if self.buf.is_empty() {
                return false;
            }
            self.lead = false;
        }
        let close_hold = if eof {
            0
        } else {
            self.parser.content_close.tail_hold(&self.buf)
        };
        let safe_end = self.buf.len() - close_hold;
        if let Some((at, skip, hit)) = self.find_hit(eof)
            && (eof || matches!(hit, Hit::Close) || at < safe_end)
        {
            if at > 0 {
                out.push(ResponseEvent::Content(self.buf[..at].to_string()));
                self.drain_buf(at, false);
            }
            self.drain_buf(skip, matches!(hit, Hit::Thinking));
            match hit {
                Hit::Thinking => {
                    let thinking = self.parser.thinking.as_ref();
                    self.opening =
                        thinking.is_some_and(|t| matches!(t.open, Opener::Pattern { .. }));
                }
                Hit::Content => {
                    let content = self.parser.content.as_ref();
                    self.opening =
                        content.is_some_and(|c| matches!(c.open, Opener::Pattern { .. }));
                }
                Hit::Close => {
                    self.buf.clear();
                    self.spans.clear();
                }
                _ => {}
            }
            self.mode = self.turns.next(self.mode, hit);
            return self.mode != Mode::Closed;
        }
        if eof {
            return false;
        }
        let mut keep = close_hold;
        if let Some(t) = &self.parser.thinking {
            keep = keep.max(t.open.hold(&self.buf));
        }
        if let Some(c) = &self.parser.content {
            keep = keep
                .max(c.open.hold(&self.buf))
                .max(c.close.tail_hold(&self.buf));
        }
        if self.parse_tools
            && let Some(t) = &self.parser.tool_calls
        {
            keep = keep.max(t.open.hold(&self.buf));
            if let Some([o, _]) = &t.outer {
                keep = keep.max(tail_hold(&self.buf, &[o.as_str()]));
            }
        }
        let emit = self.buf.len() - keep;
        if emit > 0 {
            out.push(ResponseEvent::Content(self.buf[..emit].to_string()));
            self.drain_buf(emit, false);
        }
        false
    }

    fn step_text_block(
        &mut self,
        reasoning: bool,
        out: &mut Vec<ResponseEvent>,
        eof: bool,
    ) -> bool {
        let block = if reasoning {
            &self.parser.thinking
        } else {
            &self.parser.content
        };
        let Some(spec) = block else {
            if reasoning {
                self.initial_thinking = false;
            }
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        if self.opening {
            let from = spec.open.min_close_offset(&self.buf);
            let close = spec.close.find_from_for(&self.buf, from, eof);
            match (self.opener_len(&self.buf, reasoning), close) {
                // Text after the match shows that the opener is complete.
                (Some(cut), _) if cut < self.buf.len() || eof => {
                    self.drain_buf(cut, reasoning);
                    self.opening = false;
                }
                (None, Some((at, len))) => {
                    out.push(ResponseEvent::Content(self.buf[..at + len].to_string()));
                    self.drain_buf(at + len, false);
                    self.opening = false;
                    self.mode = self.turns.next(self.mode, Hit::End);
                    return true;
                }
                _ => return false,
            }
        }
        let event = |s: String| {
            if reasoning {
                ResponseEvent::Reasoning(s)
            } else {
                ResponseEvent::Content(s)
            }
        };
        if let Some((at, len)) = spec.close.find_for(&self.buf, eof) {
            if at > 0 {
                out.push(event(self.buf[..at].to_string()));
            }
            self.drain_buf(at + len, reasoning);
            if reasoning {
                self.initial_thinking = false;
            }
            self.mode = self.turns.next(self.mode, Hit::End);
            self.lead = reasoning;
            return true;
        }
        if eof {
            return false;
        }
        let keep = spec.close.tail_hold(&self.buf);
        let emit = self.buf.len() - keep;
        if emit > 0 {
            out.push(event(self.buf[..emit].to_string()));
            self.drain_buf(emit, reasoning);
        }
        false
    }

    fn step_tool(&mut self, out: &mut Vec<ResponseEvent>, eof: bool) -> bool {
        let Some(spec) = &self.parser.tool_calls else {
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        let before = self.buf.len();
        let outcome = self.tool.step(spec, &mut self.buf, out, eof);
        self.shift_spans(before - self.buf.len(), false);
        match outcome {
            StepOutcome::Wait => false,
            StepOutcome::Continue => true,
            StepOutcome::Done => {
                self.tool = ToolState::Start;
                self.mode = self.turns.next(self.mode, Hit::End);
                true
            }
        }
    }

    fn step_calls(&mut self, eof: bool) -> bool {
        let Some(spec) = &self.parser.tool_calls else {
            self.mode = self.turns.next(self.mode, Hit::End);
            return true;
        };
        let open = spec.open.find_for(&self.buf, eof).map(|(at, _)| at);
        let close = spec
            .outer
            .as_ref()
            .and_then(|[_, c]| Some((self.buf.find(c.as_str())?, c.len())));
        match (open, close) {
            (Some(at), c) if c.is_none_or(|(end, _)| at < end) => {
                self.drain_buf(at, false);
                self.mode = self.turns.next(self.mode, Hit::ToolCall);
            }
            (_, Some((at, len))) => {
                self.drain_buf(at + len, false);
                self.mode = self.turns.next(self.mode, Hit::End);
            }
            _ => return false,
        }
        true
    }

    /// Byte length of the block opener that starts `text`.
    fn opener_len(&self, text: &str, reasoning: bool) -> Option<usize> {
        let block = if reasoning {
            &self.parser.thinking
        } else {
            &self.parser.content
        };
        let spec = block.as_ref()?;
        let (_, rest) = spec.open.strip(text)?;
        Some(text.len() - rest.len())
    }

    fn find_hit(&self, eof: bool) -> Option<(usize, usize, Hit)> {
        let mut best: Option<(usize, usize, Hit)> = None;
        let mut pick = |at: usize, skip: usize, hit: Hit| {
            if best.is_none_or(|(b, _, _)| at < b) {
                best = Some((at, skip, hit));
            }
        };
        if let Some(t) = &self.parser.thinking
            && let Some((at, skip)) = t.open.find_for(&self.buf, eof)
        {
            pick(at, skip, Hit::Thinking);
        }
        if let Some(c) = &self.parser.content
            && let Some((at, skip)) = c.open.find_for(&self.buf, eof)
        {
            pick(at, skip, Hit::Content);
        }
        // A framed content closer also ends bare text.
        if let Some(c) = &self.parser.content
            && let Some((at, len)) = c.close.find_for(&self.buf, eof)
        {
            pick(at, len, Hit::End);
        }
        if self.parse_tools
            && let Some(t) = &self.parser.tool_calls
            && let Some((at, _)) = t.open.find_for(&self.buf, eof)
        {
            // Keep opener bytes for matching when the block closes.
            pick(at, 0, Hit::ToolCall);
        }
        if self.parse_tools
            && let Some([open, _]) = self
                .parser
                .tool_calls
                .as_ref()
                .and_then(|t| t.outer.as_ref())
            && let Some(at) = self.buf.find(open.as_str())
        {
            pick(at, open.len(), Hit::Calls);
        }
        if let Some((at, len)) = self.parser.content_close.find_for(&self.buf, eof) {
            pick(at, len, Hit::Close);
        }
        best
    }
}

impl ResponseParser {
    /// Starts an incremental parser for one assistant reply.
    pub fn stream(&self, parse_tools: bool, in_thinking: bool) -> ResponseStream<'_> {
        let initial_thinking = in_thinking && self.thinking.is_some();
        let mode = match initial_thinking {
            true => Mode::Thinking,
            false => Mode::Text,
        };
        ResponseStream {
            parser: self,
            parse_tools: parse_tools && self.tool_calls.is_some(),
            mode,
            initial_thinking,
            opening: false,
            turns: Box::new(Blocks::default()),
            buf: String::new(),
            lead: false,
            tool: ToolState::Start,
            reasoning_tokens: 0,
            next_token: 0,
            last_token: 0,
            last_counted: true,
            spans: Vec::new(),
        }
    }
}
