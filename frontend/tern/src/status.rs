//! OSC 7501 status reports for the pane's tab and inbox.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

/// The most bytes a decoded `msg` holds, from the protocol.
const MSG_MAX: usize = 2048;

/// The state tesserax reports to Tern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Report {
    /// Waits for the person's next line.
    Idle,
    /// Busy, with a percent when one is known.
    Working(Option<u8>),
    /// Waits for a yes or no on this question.
    Asking(String),
    /// Finished: a result waits to be seen.
    Done,
    /// Stopped on this error.
    Failed(String),
}

impl Report {
    /// The escape sequence for the report.
    pub(crate) fn osc(&self) -> String {
        let pairs = match self {
            Report::Idle => "state=idle".to_owned(),
            Report::Working(None) => "state=working".to_owned(),
            Report::Working(Some(percent)) => format!("state=working:progress={percent}"),
            Report::Asking(question) => {
                format!("state=blocked:kind=permission:msg={}", line(question))
            }
            Report::Done => "state=done".to_owned(),
            Report::Failed(error) => format!("state=error:msg={}", line(error)),
        };
        format!("\x1b]7501;{pairs}:app=tesserax\x1b\\")
    }
}

/// One line of text as base64: controls void a report.
fn line(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let c = if c.is_control() { ' ' } else { c };
        if out.len() + c.len_utf8() > MSG_MAX {
            break;
        }
        out.push(c);
    }
    STANDARD.encode(out)
}
