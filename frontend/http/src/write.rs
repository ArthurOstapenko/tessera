//! Answers on the socket: heads, bodies and streams.

use crate::peer::{DISCONNECT_POLL, peer_closed};
use crate::{Body, Limits, Response, TTFB, observe_us, reason};
use std::io::{self, ErrorKind, Write};
use std::net::TcpStream;
use std::sync::mpsc::RecvTimeoutError;
use std::time::Instant;

/// Writes HTTP 101 Switching Protocols and upgrade headers.
pub(crate) fn write_upgrade(
    stream: &mut TcpStream,
    headers: &[(String, String)],
) -> io::Result<()> {
    let mut out = String::from("HTTP/1.1 101 Switching Protocols\r\n");
    for (name, value) in headers {
        out += &format!("{name}: {value}\r\n");
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())?;
    stream.flush()
}

/// Appends CORS origin headers for `origin`.
fn write_cors(out: &mut String, origin: &str) {
    *out += &format!("Access-Control-Allow-Origin: {origin}\r\n");
    if origin != "*" {
        *out += "Vary: Origin\r\n";
    }
}

/// Answers a CORS preflight request with 204 No Content.
pub(crate) fn preflight(stream: &mut TcpStream, origin: &str, close: bool) -> io::Result<()> {
    let mut out = format!("HTTP/1.1 204 {}\r\n", reason(204));
    write_cors(&mut out, origin);
    out += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
    out += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n";
    out += "Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\n";
    if close {
        out += "Connection: close\r\n";
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())
}

/// Writes a status line and headers. No length: chunked.
pub(crate) fn head(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    length: Option<usize>,
    close: bool,
    extra: &str,
) -> io::Result<()> {
    let mut out = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    if status == 100 {
        out += "\r\n";
        return stream.write_all(out.as_bytes());
    }
    out += &format!("Content-Type: {content_type}\r\n");
    out += extra;
    match length {
        Some(n) => out += &format!("Content-Length: {n}\r\n"),
        None => out += "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n",
    }
    if close {
        out += "Connection: close\r\n";
    }
    out += "\r\n";
    stream.write_all(out.as_bytes())
}

fn chunk(stream: &mut TcpStream, data: &[u8]) -> io::Result<()> {
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    stream.write_all(&out)
}

/// Writes the response. A failed write drops the event receiver.
pub(crate) fn answer(
    stream: &mut TcpStream,
    response: Response,
    close: bool,
    limits: &Limits,
    started: Option<Instant>,
) -> io::Result<()> {
    let (status, mut extra) = (response.status, String::new());
    if let Some(origin) = limits.cors.as_deref() {
        write_cors(&mut extra, origin);
    }
    for (name, value) in &response.headers {
        extra += &format!("{name}: {value}\r\n");
    }
    let events = match response.body {
        Body::Full {
            content_type,
            bytes,
        } => {
            let length = Some(bytes.len());
            head(stream, status, content_type, length, close, &extra)?;
            stream.write_all(&bytes)?;
            if let Some(t) = started {
                observe_us(&TTFB, t.elapsed());
            }
            return Ok(());
        }
        Body::Events(events) => events,
        Body::Stream {
            content_type,
            chunks,
        } => {
            head(stream, status, content_type, None, close, &extra)?;
            let mut ttfb = started;
            loop {
                match chunks.recv_timeout(DISCONNECT_POLL) {
                    Ok(bytes) => {
                        if !bytes.is_empty() {
                            chunk(stream, &bytes)?;
                            if let Some(t) = ttfb.take() {
                                observe_us(&TTFB, t.elapsed());
                            }
                        }
                    }
                    Err(RecvTimeoutError::Timeout) if peer_closed(stream, false) => {
                        return Err(ErrorKind::BrokenPipe.into());
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => return stream.write_all(b"0\r\n\r\n"),
                }
            }
        }
        Body::Upgrade { .. } => return Ok(()),
    };
    head(stream, status, "text/event-stream", None, close, &extra)?;
    let mut ttfb = started;
    let mut next_keep = Instant::now() + limits.keep_alive;
    loop {
        let wait = next_keep
            .saturating_duration_since(Instant::now())
            .min(DISCONNECT_POLL);
        match events.recv_timeout(wait) {
            Ok(data) => {
                let frame = match data.starts_with("event: ") {
                    true => format!("{data}\n\n"),
                    false => format!("data: {data}\n\n"),
                };
                chunk(stream, frame.as_bytes())?;
                if let Some(t) = ttfb.take() {
                    observe_us(&TTFB, t.elapsed());
                }
                next_keep = Instant::now() + limits.keep_alive;
            }
            Err(RecvTimeoutError::Timeout) => {
                if peer_closed(stream, false) {
                    return Err(ErrorKind::BrokenPipe.into());
                }
                if Instant::now() >= next_keep {
                    chunk(stream, b": keep-alive\n\n")?;
                    next_keep = Instant::now() + limits.keep_alive;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return stream.write_all(b"0\r\n\r\n"),
        }
    }
}
