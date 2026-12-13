//! Sessionless mentatd client link for topology claims.

use super::wire::{
    ClaimShape, Daemon, ErrorCode, Frame, Msg, Refusal, View, WireError, read_frame, write_frame,
};
use std::io::{self, ErrorKind};
use std::net::{Shutdown, TcpStream};
use std::time::Duration;

/// Timeout for opening and solving a claim over TCP.
const CLAIM_TIMEOUT: Duration = Duration::from_secs(30);

/// Solved claim returned by `ClaimLink::claim`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClaimView {
    pub(crate) name: String,
    pub(crate) generation: u64,
    pub(crate) head_node_id: String,
    pub(crate) view: View,
    has_links: bool,
}

impl ClaimView {
    /// Whether the daemon's view included a `links` field.
    pub(crate) fn has_links(&self) -> bool {
        self.has_links
    }

    /// Stable claim identity tag `name@head_node_id:generation`.
    pub(crate) fn tag(&self) -> String {
        format!("{}@{}:{}", self.name, self.head_node_id, self.generation)
    }
}

/// Sessionless TCP client link that holds claims until closed.
pub(crate) struct ClaimLink {
    daemon: Daemon,
    group: String,
    client_id: String,
    stream: Option<TcpStream>,
    req: u64,
    tag: String,
}

impl ClaimLink {
    /// Creates an idle claim link for `group` and `client_id`.
    pub(crate) fn new(
        daemon: Daemon,
        group: impl Into<String>,
        client_id: impl Into<String>,
    ) -> Self {
        Self {
            daemon,
            group: group.into(),
            client_id: client_id.into(),
            stream: None,
            req: 0,
            tag: String::new(),
        }
    }

    /// Sends a topology claim and keeps the link open.
    pub(crate) fn claim(&mut self, name: &str, shape: &ClaimShape) -> Result<ClaimView, WireError> {
        if self.stream.is_none() {
            let stream = self
                .daemon
                .open_client(&self.group, &self.client_id, CLAIM_TIMEOUT)?;
            self.stream = Some(stream);
            self.req = 1;
        }
        self.req += 1;
        let req_id = self.req;
        let shape_val = serde_json::to_value(shape)?;
        let frame = Frame::new(
            req_id,
            Msg::Claim {
                name: name.into(),
                shape: shape_val,
            },
        );
        let reply = {
            let sock = self.stream.as_mut().expect("open claim stream");
            write_frame(sock, &frame, &[]).and_then(|()| read_frame(sock))
        };
        let reply = match reply {
            Ok(Some((frame, _))) => frame,
            Ok(None) => {
                self.close();
                return Err(io::Error::new(ErrorKind::UnexpectedEof, "daemon closed link").into());
            }
            Err(err) => {
                self.close();
                return Err(err);
            }
        };
        match reply.msg {
            Msg::ClaimOk {
                name,
                generation,
                head_node_id,
                view,
            } => {
                let has_links = view.get("links").is_some();
                let parsed: View = serde_json::from_value(view)?;
                let claim = ClaimView {
                    name,
                    generation,
                    head_node_id,
                    view: parsed,
                    has_links,
                };
                self.tag = claim.tag();
                Ok(claim)
            }
            Msg::Err {
                error,
                code,
                head,
                proto,
            } => {
                let refusal = Refusal {
                    error,
                    code,
                    head,
                    proto,
                };
                if matches!(refusal.code_kind(), ErrorCode::NotHead | ErrorCode::NoHead) {
                    self.close();
                }
                Err(WireError::Refused(refusal))
            }
            other => {
                self.close();
                Err(WireError::Protocol(format!(
                    "expected claim_ok, got {other:?}"
                )))
            }
        }
    }

    /// Whether the underlying claim TCP socket is currently open.
    pub(crate) fn is_open(&self) -> bool {
        self.stream.is_some()
    }

    /// Latest solved claim tag held by this link.
    pub(crate) fn tag(&self) -> &str {
        &self.tag
    }

    /// Closes the TCP link and releases held sessionless claims.
    pub(crate) fn close(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

impl Drop for ClaimLink {
    fn drop(&mut self) {
        self.close();
    }
}
