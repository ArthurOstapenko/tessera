//! HTTP client agents that use graviola for HTTPS.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, LazyLock};

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

static CONFIG: LazyLock<Arc<ClientConfig>> = LazyLock::new(|| {
    let roots = RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let config = ClientConfig::builder_with_provider(Arc::new(rustls_graviola::default_provider()))
        .with_safe_default_protocol_versions()
        .expect("graviola supports the default TLS versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    Arc::new(config)
});

/// Agent with default settings, for one-off requests.
pub static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| builder().build());

/// Agent builder that connects HTTPS URLs with graviola.
pub fn builder() -> ureq::AgentBuilder {
    ureq::AgentBuilder::new().tls_connector(Arc::new(Tls))
}

/// Missing CPU features among those graviola needs.
#[cfg(target_arch = "x86_64")]
fn missing_features() -> Vec<&'static str> {
    macro_rules! needs {
        ($($feature:tt),*) => {
            [$((is_x86_feature_detected!($feature), $feature)),*]
        };
    }
    let needed = needs!("aes", "pclmulqdq", "bmi1", "adx", "avx", "avx2");
    needed.into_iter().filter(|f| !f.0).map(|f| f.1).collect()
}

/// Other CPUs meet graviola's needs.
#[cfg(not(target_arch = "x86_64"))]
fn missing_features() -> Vec<&'static str> {
    Vec::new()
}

/// The error for a CPU graviola cannot run on.
pub(crate) fn refusal(missing: &[&str]) -> Option<io::Error> {
    if missing.is_empty() {
        return None;
    }
    let lacks = missing.join(", ");
    Some(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "HTTPS needs CPU features this CPU lacks: {lacks}. Pass --model <dir> for a local model"
        ),
    ))
}

struct Tls;

impl ureq::TlsConnector for Tls {
    fn connect(
        &self,
        dns_name: &str,
        mut io: Box<dyn ureq::ReadWrite>,
    ) -> Result<Box<dyn ureq::ReadWrite>, ureq::Error> {
        if let Some(refused) = refusal(&missing_features()) {
            return Err(refused.into());
        }
        let host = dns_name
            .strip_prefix('[')
            .and_then(|h| h.strip_suffix(']'))
            .unwrap_or(dns_name);
        let name = ServerName::try_from(host.to_owned())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut conn = ClientConnection::new(CONFIG.clone(), name).map_err(io::Error::other)?;
        conn.complete_io(&mut io)?;
        Ok(Box::new(Stream(StreamOwned::new(conn, io))))
    }
}

#[derive(Debug)]
struct Stream(StreamOwned<ClientConnection, Box<dyn ureq::ReadWrite>>);

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl ureq::ReadWrite for Stream {
    fn socket(&self) -> Option<&TcpStream> {
        self.0.sock.socket()
    }
}
