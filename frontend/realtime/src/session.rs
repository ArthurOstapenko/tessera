//! Modular OpenAI Realtime session driver over WebSocket.

use crate::audio::{AudioFormat, AudioIn};
use crate::protocol::{
    ClientEvent, ProtoError, SessionIntent, SessionPatch, SessionState, buffer_cleared,
    buffer_committed, error_event, parse_client, session_event, speech_started, speech_stopped,
    transcript_delta, transcript_done,
};
use crate::vad::{EnergyVad, ServerVad, TurnManager, VadAction};
use serde_json::Value;
use std::io::ErrorKind;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tessera_http::Drain;
use tessera_tasks::api::{AsrStream, Refused, StreamAsr, StreamAsrConfig};
use tessera_ws::{Message, WebSocket, WsSender};

static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);

/// Extension hook notified after each completed user transcript turn.
pub(crate) trait ResponseHook: Send {
    fn on_transcript(&mut self, _item_id: &str, _transcript: &str, _tx: &WsSender) {}
    fn on_cancel(&mut self) {}
}

struct NoopResponse;
impl ResponseHook for NoopResponse {}

/// Modular Realtime session: `AudioIn -> StreamAsr -> TurnManager -> ResponseHook`.
pub(crate) struct RealtimeSession {
    asr: Arc<dyn StreamAsr>,
    stream: Box<dyn AsrStream>,
    audio: AudioIn,
    turns: TurnManager,
    state: SessionState,
    hook: Box<dyn ResponseHook>,
    event_seq: u64,
    item_seq: u64,
    current_item: String,
    previous_item: Option<String>,
    turn_text: String,
    turn_audio: bool,
}

impl RealtimeSession {
    /// Creates a session and opens its initial [`AsrStream`].
    pub fn open(
        asr: Arc<dyn StreamAsr>,
        model: String,
        intent: SessionIntent,
        config: StreamAsrConfig,
    ) -> Result<Self, tessera_tasks::Error> {
        let stream = asr.open_stream(&config)?;
        let sid = NEXT_SESSION.fetch_add(1, Ordering::Relaxed);
        let format = AudioFormat::default();
        let vad = Some(ServerVad::default());
        let state = SessionState {
            id: format!("sess_{sid:06}"),
            model,
            intent,
            format,
            asr: config,
            vad,
        };
        let detector = asr.open_vad().unwrap_or_else(|| Box::new(EnergyVad));
        Ok(Self {
            asr,
            stream,
            audio: AudioIn::new(format),
            turns: TurnManager::new(vad, detector),
            state,
            hook: Box::new(NoopResponse),
            event_seq: 0,
            item_seq: 1,
            current_item: format!("item_{sid}_1"),
            previous_item: None,
            turn_text: String::new(),
            turn_audio: false,
        })
    }

    fn next_event(&mut self) -> String {
        self.event_seq += 1;
        format!("evt_{}_{}", self.state.id, self.event_seq)
    }

    /// Attaches a custom turn hook for future speech-to-speech pipelines.
    #[cfg(test)]
    pub fn with_hook(mut self, hook: Box<dyn ResponseHook>) -> Self {
        self.hook = hook;
        self
    }

    fn advance_item(&mut self) -> (Option<String>, String) {
        let finished = self.current_item.clone();
        let prev = self.previous_item.replace(finished.clone());
        self.item_seq += 1;
        self.current_item = format!("item_{}_{}", self.state.id, self.item_seq);
        (prev, finished)
    }

    fn send(&mut self, tx: &WsSender, value: Value) -> std::io::Result<()> {
        tx.send_text(&value.to_string())
    }

    fn send_err(&mut self, tx: &WsSender, err: ProtoError) -> std::io::Result<()> {
        let eid = self.next_event();
        self.send(tx, error_event(&eid, &err))
    }

    /// Runs the full WebSocket session loop until close or shutdown.
    pub fn serve(mut self, mut ws: WebSocket) {
        let tx = ws.sender();
        let _ = ws.set_read_timeout(Some(Duration::from_millis(250)));
        let eid = self.next_event();
        if self
            .send(&tx, session_event(&eid, true, &self.state))
            .is_err()
        {
            return;
        }
        loop {
            if Drain::stopped() {
                let _ = ws.close(1001, "server shutting down");
                return;
            }
            match ws.recv() {
                Ok(Some(Message::Text(text))) => {
                    if self.handle_text(&text, &tx).is_err() {
                        return;
                    }
                }
                Ok(Some(Message::Binary(data))) => {
                    let err = ProtoError::invalid(
                        "unsupported_frame",
                        format!(
                            "binary frames ({} bytes) are unsupported; send JSON events",
                            data.len()
                        ),
                        None,
                        None,
                    );
                    if self.send_err(&tx, err).is_err() {
                        return;
                    }
                }
                Ok(Some(Message::Close(info))) => {
                    if let Some((code, reason)) = info
                        && code != 1000
                        && !reason.is_empty()
                    {
                        return;
                    }
                    return;
                }
                Ok(None) => return,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    continue;
                }
                Err(_) => return,
            }
        }
    }

    fn handle_text(&mut self, text: &str, tx: &WsSender) -> std::io::Result<()> {
        let event = match parse_client(text, self.turns.vad()) {
            Ok(ev) => ev,
            Err(err) => return self.send_err(tx, err),
        };
        match event {
            ClientEvent::Update { event_id, patch } => self.apply_update(patch, event_id, tx),
            ClientEvent::AppendAudio { event_id, audio } => {
                self.handle_append(&audio, event_id, tx)
            }
            ClientEvent::Commit { event_id } => self.handle_commit(event_id, true, tx),
            ClientEvent::Clear => self.handle_clear(tx),
            ClientEvent::Unsupported { event_id, kind } => {
                if kind == "response.cancel" {
                    self.hook.on_cancel();
                }
                let err = ProtoError::invalid(
                    "unsupported_event",
                    format!("event `{kind}` is not supported in transcription mode"),
                    Some("type"),
                    event_id,
                );
                self.send_err(tx, err)
            }
        }
    }

    fn apply_update(
        &mut self,
        patch: SessionPatch,
        event_id: Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        let mut next_asr = self.state.asr.clone();
        if let Some(lang) = patch.language {
            next_asr.language = lang;
        }
        if let Some(prompt) = patch.prompt {
            next_asr.prompt = prompt;
        }
        if let Some(lookahead) = patch.lookahead {
            next_asr.lookahead = lookahead;
        }
        if next_asr != self.state.asr {
            match self.asr.open_stream(&next_asr) {
                Ok(stream) => {
                    self.stream = stream;
                    self.state.asr = next_asr;
                    self.turn_text.clear();
                    self.turn_audio = false;
                }
                Err(e) => {
                    let err = match e.downcast_ref::<Refused>() {
                        Some(r) => {
                            ProtoError::invalid("invalid_value", r.0.clone(), Some(r.1), event_id)
                        }
                        None => ProtoError::server(e.to_string(), event_id),
                    };
                    return self.send_err(tx, err);
                }
            }
        }
        if let Some(fmt) = patch.format {
            self.audio.set_format(fmt);
            self.state.format = fmt;
        }
        if let Some(vad) = patch.vad {
            self.turns.set_vad(vad);
            self.state.vad = vad;
        }
        let eid = self.next_event();
        self.send(tx, session_event(&eid, false, &self.state))
    }

    fn push_audio(
        &mut self,
        pcm: &[f32],
        event_id: &Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        self.turn_audio = true;
        let deltas = match self.stream.push_pcm_16k(pcm) {
            Ok(d) => d,
            Err(e) => {
                return self.send_err(tx, ProtoError::server(e.to_string(), event_id.clone()));
            }
        };
        for delta in deltas {
            if !delta.text.is_empty() {
                self.turn_text.push_str(&delta.text);
                let eid = self.next_event();
                let item = self.current_item.clone();
                self.send(tx, transcript_delta(&eid, &item, &delta.text))?;
            }
        }
        Ok(())
    }

    fn handle_append(
        &mut self,
        encoded: &str,
        event_id: Option<String>,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        let pcm = match self.audio.decode_b64(encoded) {
            Ok(pcm) => pcm,
            Err(msg) => {
                return self.send_err(
                    tx,
                    ProtoError::invalid("invalid_audio", msg, Some("audio"), event_id),
                );
            }
        };
        let actions = match self.turns.push(&pcm) {
            Ok(actions) => actions,
            Err(e) => return self.send_err(tx, ProtoError::server(e.to_string(), event_id)),
        };
        for action in actions {
            match action {
                VadAction::SpeechStarted {
                    audio_start_ms,
                    prefix,
                } => {
                    let eid = self.next_event();
                    let item = self.current_item.clone();
                    self.send(tx, speech_started(&eid, audio_start_ms, &item))?;
                    self.push_audio(&prefix, &event_id, tx)?;
                }
                VadAction::Audio(chunk) => {
                    self.push_audio(&chunk, &event_id, tx)?;
                }
                VadAction::SpeechStopped { audio_end_ms } => {
                    let eid = self.next_event();
                    let item = self.current_item.clone();
                    self.send(tx, speech_stopped(&eid, audio_end_ms, &item))?;
                    self.handle_commit(None, false, tx)?;
                }
            }
        }
        Ok(())
    }

    fn handle_commit(
        &mut self,
        event_id: Option<String>,
        require_audio: bool,
        tx: &WsSender,
    ) -> std::io::Result<()> {
        if require_audio {
            let rem = self.audio.flush();
            if !rem.is_empty() {
                self.push_audio(&rem, &event_id, tx)?;
            }
        }
        if require_audio && !self.turn_audio {
            let err = ProtoError::invalid(
                "input_audio_buffer_commit_empty",
                "cannot commit an empty input audio buffer",
                None,
                event_id,
            );
            return self.send_err(tx, err);
        }
        let tail = match self.stream.flush() {
            Ok(d) => d,
            Err(e) => return self.send_err(tx, ProtoError::server(e.to_string(), event_id)),
        };
        if !tail.text.is_empty() {
            self.turn_text.push_str(&tail.text);
            let eid = self.next_event();
            let item = self.current_item.clone();
            self.send(tx, transcript_delta(&eid, &item, &tail.text))?;
        }
        debug_assert!(tail.is_final);
        let transcript = std::mem::take(&mut self.turn_text);
        self.turn_audio = false;
        let _ = self.stream.reset();
        if require_audio {
            self.turns.reset_state();
        }
        let (prev, item) = self.advance_item();
        let eid = self.next_event();
        self.send(tx, buffer_committed(&eid, prev.as_deref(), &item))?;
        let eid = self.next_event();
        self.send(tx, transcript_done(&eid, &item, &transcript))?;
        self.hook.on_transcript(&item, &transcript, tx);
        Ok(())
    }

    fn handle_clear(&mut self, tx: &WsSender) -> std::io::Result<()> {
        self.audio.reset();
        self.turns.reset_all();
        self.turn_text.clear();
        self.turn_audio = false;
        let _ = self.stream.reset();
        let eid = self.next_event();
        self.send(tx, buffer_cleared(&eid))
    }
}
