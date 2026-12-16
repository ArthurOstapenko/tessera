use crate::hub::Get;
use crate::pull::pull;
use std::sync::atomic::{AtomicBool, Ordering};
use tessera_engine::progress::{Progress, Unit};

/// Refusals are final: a retry here would succeed.
#[test]
fn gated_fails_fast() {
    let first = AtomicBool::new(true);
    let (base, _server) = tessera_testkit::http_serve(move |_, _| {
        let status = match first.swap(false, Ordering::SeqCst) {
            true => "403 Forbidden",
            false => "200 OK",
        };
        let (headers, body) = (Vec::new(), b"{}".to_vec());
        tessera_testkit::HttpReply {
            status,
            headers,
            body,
        }
    });
    let progress = Progress::default();
    let get = Get {
        token: None,
        progress: &progress,
        whole: None,
    };
    let file = progress.step("f", Unit::Bytes, None);
    let path = tessera_testkit::scratch(&format!("{}-recipe-403", std::process::id()));
    let url = format!("{base}/o/n/resolve/main/f");
    let err = pull(&url, &path, get, &file).unwrap_err().to_string();
    assert!(err.contains(&format!("terms on {base}/o/n with")), "{err}");
}
