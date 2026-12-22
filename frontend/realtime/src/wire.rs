//! The client side of a session, over any transport.

use crate::output::Report;
use serde_json::Value;
use std::io;
use std::sync::Arc;
use tessera_ws::WsSender;

pub(crate) trait Wire: Send + Sync {
    fn send(&self, event: Value) -> io::Result<()>;

    /// Ends the session that reads from this client.
    fn shutdown(&self) -> io::Result<()>;

    /// Drops unplayed replies. Reports how much of each played.
    fn cut(&self) -> Vec<Report> {
        Vec::new()
    }
}

pub(crate) type Tx = Arc<dyn Wire>;

impl Wire for WsSender {
    fn send(&self, event: Value) -> io::Result<()> {
        self.send_text(&event.to_string())
    }

    fn shutdown(&self) -> io::Result<()> {
        WsSender::shutdown(self)
    }
}
