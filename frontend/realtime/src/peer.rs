//! One WebRTC peer with Opus audio and a data channel.

use crate::audio::TARGET_RATE;
use crate::live::{Input, LiveWire};
use crate::playout::{FRAME, RATE};
use opus_pure::{Application, MAX_PACKET_BYTES, OpusDecoder, OpusEncoder};
use std::error::Error;
use std::io::ErrorKind;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::Arc;
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};
use str0m::change::SdpOffer;
use str0m::channel::ChannelId;
use str0m::media::{Frequency, MediaData, MediaKind, MediaTime, Mid};
use str0m::net::{Protocol, Receive};
use str0m::{Candidate, Event, IceConnectionState, Output, Rtc};
use tessera_http::Drain;

const TICK: Duration = Duration::from_millis(20);
/// RTP time runs at 48 kHz for every Opus rate.
const TICK_RTP: u64 = 960;
/// How long a client may take to connect.
const CONNECT: Duration = Duration::from_secs(30);
/// How long the client may take to read last events.
const LINGER: Duration = Duration::from_secs(2);
/// Samples in 120 ms, the longest Opus packet.
const LONGEST: usize = TARGET_RATE as usize * 120 / 1000;
/// Larger than any UDP payload.
const DATAGRAM: usize = 1 << 16;

/// The local address that routes to `remote`. Sends nothing.
fn route(remote: IpAddr) -> Option<IpAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((remote, 9)).ok()?;
    Some(socket.local_addr().ok()?.ip())
}

/// Local addresses that reach the candidates of `offer`.
fn local_addresses(offer: &str) -> Vec<IpAddr> {
    let lines = offer.lines().filter_map(|l| l.trim().strip_prefix("a="));
    let remotes = lines
        .filter(|l| l.starts_with("candidate:"))
        .filter_map(|l| Some(Candidate::from_sdp_string(l).ok()?.addr().ip()));
    // Any public address finds the default route.
    let public = IpAddr::from([192, 0, 2, 1]);
    let mut found = Vec::new();
    for ip in remotes.chain([public]).filter_map(route) {
        if !found.contains(&ip) {
            found.push(ip);
        }
    }
    found
}

/// Decodes the microphone track to 16 kHz mono.
struct Mic {
    decoder: OpusDecoder,
    /// Samples in the last packet, and its arrival.
    last: Option<(usize, Instant)>,
    seq: u64,
}

impl Mic {
    /// Decodes a packet, and conceals the ones lost before it.
    fn decode(&mut self, data: &MediaData) -> Vec<f32> {
        let mut pcm = Vec::with_capacity(LONGEST);
        let first = **data.seq_range.start();
        if let Some((samples, at)) = self.last {
            let silence = data.network_time.saturating_duration_since(at);
            let room = silence.as_millis() as usize * TARGET_RATE as usize / 1000 / samples;
            let lost = first.saturating_sub(self.seq + 1) as usize;
            for _ in 0..lost.min(room) {
                self.packet(&[], samples, &mut pcm);
            }
        }
        let got = self.packet(&data.data, LONGEST, &mut pcm);
        if got > 0 {
            self.last = Some((got, data.network_time));
        }
        self.seq = **data.seq_range.end();
        pcm
    }

    /// Appends one packet. A broken packet adds nothing.
    fn packet(&mut self, data: &[u8], room: usize, pcm: &mut Vec<f32>) -> usize {
        let start = pcm.len();
        pcm.resize(start + room, 0.0);
        let decoded = self.decoder.decode(data, room, &mut pcm[start..]);
        let got = decoded.unwrap_or(0);
        pcm.truncate(start + got);
        got
    }
}

pub(crate) struct Peer {
    pub rtc: Rtc,
    socket: UdpSocket,
    locals: Vec<SocketAddr>,
    /// Local address by remote, as the socket hears on all.
    routes: Vec<(IpAddr, SocketAddr)>,
    mic: Mic,
    encoder: OpusEncoder,
    connected: bool,
    /// The audio track. An offered track announces itself.
    pub audio: Option<Mid>,
    channel: Option<ChannelId>,
    rtp: u64,
}

impl Peer {
    /// Accepts an SDP offer. Returns the peer and SDP answer.
    pub fn answer(offer: &str) -> Result<(Self, String), String> {
        let parsed = SdpOffer::from_sdp_string(offer).map_err(|e| e.to_string())?;
        let mut peer = Self::open(offer)?;
        let answer = peer.rtc.sdp_api().accept_offer(parsed);
        let answer = answer.map_err(|e| e.to_string())?.to_sdp_string();
        Ok((peer, answer))
    }

    /// Listens on addresses that reach the candidates of `remote`.
    pub fn open(remote: &str) -> Result<Self, String> {
        let mut rtc = Rtc::builder()
            .set_crypto_provider(Arc::new(rind_str0m::default_provider()))
            .clear_codecs()
            .enable_opus(true, false)
            .set_sctp_max_message_size(crate::MAX_CLIENT_MSG)
            .build(Instant::now());
        // shortcut: IPv4 only, add a second socket for IPv6-only clients.
        let socket =
            UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(|e| format!("bind UDP: {e}"))?;
        let port = socket.local_addr().map_err(|e| e.to_string())?.port();
        let mut locals = Vec::new();
        for ip in local_addresses(remote) {
            let addr = SocketAddr::new(ip, port);
            let candidate = Candidate::host(addr, "udp").map_err(|e| e.to_string())?;
            if rtc.add_local_candidate(candidate).is_some() {
                locals.push(addr);
            }
        }
        if locals.is_empty() {
            return Err("the server has no IPv4 route to the client".into());
        }
        let codec = |e: opus_pure::Error| e.to_string();
        Ok(Self {
            rtc,
            socket,
            locals,
            routes: Vec::new(),
            mic: Mic {
                decoder: OpusDecoder::new(TARGET_RATE as i32, 1).map_err(codec)?,
                last: None,
                seq: 0,
            },
            encoder: OpusEncoder::new(RATE as i32, 1, Application::Voip).map_err(codec)?,
            connected: false,
            audio: None,
            channel: None,
            rtp: 0,
        })
    }

    /// Runs until the session or the connection ends.
    pub fn run(mut self, wire: &LiveWire, session: &Sender<Input>) {
        // The session outlives the peer only to say why.
        let _ = self.drive(wire, session);
        let _ = session.send(Input::End("connection_lost"));
        if self.rtc.close().is_ok() {
            while let Ok(Output::Transmit(out)) = self.rtc.poll_output() {
                let _ = self.socket.send_to(&out.contents, out.destination);
            }
        }
    }

    fn drive(&mut self, wire: &LiveWire, session: &Sender<Input>) -> Result<(), Box<dyn Error>> {
        let begun = Instant::now();
        let mut next = begun + TICK;
        let mut ended: Option<Instant> = None;
        let mut buf = vec![0u8; DATAGRAM];
        loop {
            let wake = loop {
                match self.rtc.poll_output()? {
                    Output::Timeout(at) => break at,
                    // ICE drops the pairs that cannot send.
                    Output::Transmit(out) => {
                        let _ = self.socket.send_to(&out.contents, out.destination);
                    }
                    Output::Event(event) => {
                        if !self.event(event, session) {
                            return Ok(());
                        }
                    }
                }
            };
            let now = Instant::now();
            if now >= next {
                next = (next + TICK).max(now);
                self.speak(wire, now)?;
                if Drain::stopped() || (!self.connected && begun.elapsed() > CONNECT) {
                    let _ = session.send(Input::End("connection_lost"));
                }
                // The client hangs up once it reads the close event.
                if wire.ended() && ended.get_or_insert(now).elapsed() > LINGER {
                    return Ok(());
                }
                continue;
            }
            let wait = wake.min(next).saturating_duration_since(now);
            self.listen(wait, &mut buf)?;
        }
    }

    /// Handles a datagram, or the time after `wait`.
    fn listen(&mut self, wait: Duration, buf: &mut [u8]) -> Result<(), Box<dyn Error>> {
        // A zero timeout is an error.
        let wait = wait.max(Duration::from_millis(1));
        self.socket.set_read_timeout(Some(wait))?;
        let got = self.socket.recv_from(buf);
        let now = Instant::now();
        let input = match got {
            Ok((n, source)) => {
                // Other senders can reach this port with anything.
                let Ok(contents) = buf[..n].try_into() else {
                    return Ok(());
                };
                let received = Receive {
                    proto: Protocol::Udp,
                    source,
                    destination: self.local(source.ip()),
                    contents,
                };
                let input = str0m::Input::Receive(now, received);
                if !self.rtc.accepts(&input) {
                    return Ok(());
                }
                input
            }
            Err(e) => match e.kind() {
                ErrorKind::WouldBlock
                | ErrorKind::TimedOut
                | ErrorKind::Interrupted
                | ErrorKind::ConnectionReset => str0m::Input::Timeout(now),
                _ => return Err(e.into()),
            },
        };
        self.rtc.handle_input(input)?;
        Ok(())
    }

    /// The candidate that packets from `remote` arrive on.
    fn local(&mut self, remote: IpAddr) -> SocketAddr {
        if let Some((_, local)) = self.routes.iter().find(|(ip, _)| *ip == remote) {
            return *local;
        }
        let ip = route(remote);
        let found = self.locals.iter().find(|l| Some(l.ip()) == ip);
        let local = *found.unwrap_or(&self.locals[0]);
        self.routes.push((remote, local));
        local
    }

    /// Returns false once the client is gone.
    fn event(&mut self, event: Event, session: &Sender<Input>) -> bool {
        let input = match event {
            Event::Connected => {
                self.connected = true;
                Input::Connected
            }
            Event::MediaAdded(media) if media.kind == MediaKind::Audio => {
                self.audio = self.audio.or(Some(media.mid));
                return true;
            }
            Event::MediaData(data) => Input::Pcm(self.mic.decode(&data)),
            Event::ChannelOpen(id, _) => {
                self.channel = self.channel.or(Some(id));
                return true;
            }
            Event::ChannelData(data) if !data.binary => {
                Input::Event(String::from_utf8_lossy(&data.data).into())
            }
            Event::ChannelClose(id) => return self.channel != Some(id),
            Event::IceConnectionStateChange(IceConnectionState::Disconnected) | Event::Closed => {
                return false;
            }
            _ => return true,
        };
        // An ended session reads no more but still sends events.
        let _ = session.send(input);
        true
    }

    /// Sends the next 20 ms of audio and any events.
    fn speak(&mut self, wire: &LiveWire, now: Instant) -> Result<(), Box<dyn Error>> {
        if !self.connected {
            return Ok(());
        }
        let mut pcm = [0i16; FRAME];
        wire.frame(&mut pcm);
        if let Some(writer) = self.audio.and_then(|mid| self.rtc.writer(mid)) {
            let codec = writer.payload_params().next().ok_or("Opus was refused")?;
            let pt = codec.pt();
            let mut packet = [0u8; MAX_PACKET_BYTES];
            let n = self.encoder.encode_s16(&pcm, FRAME, &mut packet)?;
            let time = MediaTime::new(self.rtp, Frequency::FORTY_EIGHT_KHZ);
            writer.write(pt, now, time, &packet[..n])?;
        }
        self.rtp += TICK_RTP;
        if let Some(mut channel) = self.channel.and_then(|id| self.rtc.channel(id)) {
            wire.flush(|event| matches!(channel.write(false, event.as_bytes()), Ok(true)));
        }
        Ok(())
    }
}
