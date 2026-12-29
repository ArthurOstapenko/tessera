//! Chat completions request handler for AX8860P HTTP server.

use super::engine::Engine;
use super::gguf::{BOS_TOKEN_ID, EOS_TOKEN_ID, IM_END_ID, Vocab, encode_chat_prompt};
use super::http::write_http;
use crate::bpe::drain_utf8;
use crate::stage::finish_reason;
use std::io::Write;
use std::net::TcpStream;
use std::time::Instant;

pub(super) struct ChatStats {
    pub(super) n_gen: usize,
    pub(super) round_ms: f64,
    pub(super) tps: f64,
}

pub(super) fn send_error_json(stream: &mut TcpStream, headers_sent: bool, message: &str) {
    let payload = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error"
        }
    })
    .to_string();
    if headers_sent {
        let _ = stream.write_all(format!("data: {payload}\n\ndata: [DONE]\n\n").as_bytes());
        let _ = stream.flush();
    } else {
        let _ = write_http(
            stream,
            "500 Internal Server Error",
            "application/json",
            &payload,
        );
    }
}

pub(super) fn handle_chat(
    engine: &mut Engine,
    vocab: &Vocab,
    stream: &mut TcpStream,
    body: &[u8],
    prefill_chunk: usize,
    headers_sent: &mut bool,
) -> Result<ChatStats, Box<dyn std::error::Error>> {
    let req: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .max(1) as usize;
    let stream_mode = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let prompt_ids = encode_chat_prompt(&req, vocab);
    let vocab_size = vocab.len();
    let dflash = engine.dflash;
    let mode = if dflash { "dflash" } else { "decode" };

    engine.reset_state()?;
    let mut pos = 0i32;
    let mut cur_tok = BOS_TOKEN_ID;
    let step_inc = if dflash { 8i32 } else { 1i32 };
    let mut history: Vec<u32> = Vec::with_capacity(prompt_ids.len() + max_tokens);

    const MASK_TOKEN_ID: u32 = 248_077;
    let mut prev_accepted = 0usize;
    let mut next_draft = [MASK_TOKEN_ID; 7];
    let t_prefill = Instant::now();
    if prompt_ids.len() > 1 {
        let pre = &prompt_ids[..prompt_ids.len() - 1];
        cur_tok = *prompt_ids.last().unwrap_or(&BOS_TOKEN_ID);
        if dflash {
            let n_chunks = pre.len().div_ceil(prefill_chunk);
            for (ci, chunk) in pre.chunks(prefill_chunk).enumerate() {
                let is_last = ci + 1 == n_chunks;
                history.extend_from_slice(chunk);
                let q = chunk.len();
                engine.prefill_batch(pos, pos + 1, chunk, &history, prev_accepted)?;
                engine.commit_verify_state(pos, q)?;
                let anchor = if is_last {
                    cur_tok
                } else {
                    *chunk.last().unwrap_or(&BOS_TOKEN_ID)
                };
                let draft = engine.run_dflash_draft(pos, q, anchor, MASK_TOKEN_ID)?;
                if is_last {
                    next_draft = draft;
                }
                pos += q as i32;
                prev_accepted = q;
            }
        } else {
            for &pt in pre {
                history.push(pt);
                engine.prefill_batch(pos, pos + 1, &[pt], &history, prev_accepted)?;
                pos += 1;
                prev_accepted = 1;
            }
        }
    } else if let Some(&first) = prompt_ids.first() {
        cur_tok = first;
    }
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

    if stream_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.flush();
        *headers_sent = true;
    }

    let t_decode_wall = Instant::now();
    let mut total_ms = 0.0f64;
    let mut ids = Vec::with_capacity(max_tokens);
    let mut stream_buf = Vec::new();
    let mut hit_eos = false;
    let mut client_closed = false;
    let mut round_idx = 0usize;
    while ids.len() < max_tokens && !hit_eos && !client_closed {
        let (ms, accepted_toks) = if dflash {
            let mut draft = [MASK_TOKEN_ID; 8];
            draft[0] = cur_tok;
            draft[1..8].copy_from_slice(&next_draft);
            for &dt in &draft {
                history.push(dt);
            }
            let (ms, verify_ids) =
                engine.step_batch(pos, pos + 1, &draft, &history, prev_accepted)?;
            history.truncate(history.len().saturating_sub(8));
            let mut accepted = Vec::with_capacity(8);
            let first = verify_ids[0].max(0) as u32;
            accepted.push(first);
            for k in 1..verify_ids.len().min(8) {
                if draft[k] == verify_ids[k - 1].max(0) as u32 {
                    accepted.push(verify_ids[k].max(0) as u32);
                } else {
                    break;
                }
            }
            let n_acc = accepted.len();
            let new_anchor = accepted[n_acc - 1];
            prev_accepted = n_acc;
            engine.commit_verify_state(pos, n_acc)?;
            let t_dfl = Instant::now();
            next_draft = engine.run_dflash_draft(pos, n_acc, new_anchor, MASK_TOKEN_ID)?;
            let ms = ms + t_dfl.elapsed().as_secs_f64() * 1e3;
            if engine.dflash_trace {
                let s0 = engine.read_draft_score0();
                let v4: Vec<i32> = verify_ids.iter().copied().take(4).collect();
                let d4: &[u32] = &draft[..4];
                eprintln!(
                    "  [trace] round={round_idx} pos={pos} acc={n_acc}/8 tok={new_anchor} score={s0:.2} ver={v4:?} draft={d4:?}"
                );
            } else if round_idx <= 3 {
                eprintln!("  [dflash] round={round_idx} draft={draft:?} ver={verify_ids:?}");
            }
            eprintln!("  [dflash] round={round_idx} pos={pos} accepted={n_acc}/8 ms={ms:.2}");
            round_idx += 1;
            (ms, accepted)
        } else {
            history.push(cur_tok);
            let (ms, next_id) = engine.step(pos, pos + 1, cur_tok, &history)?;
            (ms, vec![next_id.max(0) as u32])
        };
        total_ms += ms;
        let n_acc = accepted_toks.len();
        for (idx, next_u) in accepted_toks.into_iter().enumerate() {
            if ids.len() >= max_tokens {
                break;
            }
            if next_u == EOS_TOKEN_ID || next_u == IM_END_ID || next_u == BOS_TOKEN_ID {
                hit_eos = true;
                break;
            }
            if dflash {
                if idx == 0 {
                    history.push(cur_tok);
                }
                if idx + 1 < n_acc {
                    history.push(next_u);
                }
            }
            ids.push(next_u);
            if stream_mode {
                let piece = if vocab_size > 0 {
                    vocab.decode_bytes(next_u, &mut stream_buf);
                    drain_utf8(&mut stream_buf)
                } else {
                    format!(" {next_u}")
                };
                if !piece.is_empty() {
                    let chunk = serde_json::json!({
                        "id": "chatcmpl-ax8860",
                        "object": "chat.completion.chunk",
                        "model": "qwen4-35b-a3b-nvfp4",
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]
                    })
                    .to_string();
                    if stream
                        .write_all(format!("data: {chunk}\n\n").as_bytes())
                        .is_err()
                    {
                        client_closed = true;
                        break;
                    }
                    let _ = stream.flush();
                }
            }
            cur_tok = next_u;
        }
        pos += if dflash { n_acc as i32 } else { step_inc };
    }

    let wall_ms = t_decode_wall.elapsed().as_secs_f64() * 1e3;
    let n_gen = ids.len();
    let denom = n_gen.max(1) as f64;
    let round_ms = total_ms / denom;
    let tps = denom * 1e3 / total_ms.max(0.001);
    let wall_tps = denom * 1e3 / wall_ms.max(0.001);
    let wall_ms_per_tok = wall_ms / denom;
    let reason = finish_reason(hit_eos);
    eprintln!(
        "  [wall] mode={mode} prompt={} prefill_ms={prefill_ms:.2} gen={n_gen} finish={reason} wall_ms={wall_ms:.2} tok/s={wall_tps:.2} ms/tok={wall_ms_per_tok:.2} npu_ms={total_ms:.2} npu_tok/s={tps:.2}",
        prompt_ids.len()
    );

    if stream_mode {
        if !client_closed {
            if !stream_buf.is_empty() {
                let tail = String::from_utf8_lossy(&stream_buf).into_owned();
                let chunk = serde_json::json!({
                    "id": "chatcmpl-ax8860",
                    "object": "chat.completion.chunk",
                    "model": "qwen4-35b-a3b-nvfp4",
                    "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": null}]
                })
                .to_string();
                let _ = stream.write_all(format!("data: {chunk}\n\n").as_bytes());
            }
            let done_chunk = serde_json::json!({
                "id": "chatcmpl-ax8860",
                "object": "chat.completion.chunk",
                "model": "qwen4-35b-a3b-nvfp4",
                "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
                "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
            })
            .to_string();
            let _ = stream.write_all(format!("data: {done_chunk}\n\ndata: [DONE]\n\n").as_bytes());
            let _ = stream.flush();
        }
    } else {
        let text = if vocab_size > 0 {
            vocab.decode(&ids)
        } else {
            format!(
                "ax8860:{mode}:tokens={n_gen}:last_id={}",
                ids.last().copied().unwrap_or(0)
            )
        };
        let resp = serde_json::json!({
            "id": "chatcmpl-ax8860",
            "object": "chat.completion",
            "model": "qwen4-35b-a3b-nvfp4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
            "token_ids": ids,
            "usage": {"prompt_tokens": prompt_ids.len(), "completion_tokens": n_gen, "total_tokens": prompt_ids.len() + n_gen},
            "timings": {"predicted_n": n_gen, "predicted_ms": total_ms, "predicted_per_second": tps, "round_ms": round_ms}
        })
        .to_string();
        let _ = write_http(stream, "200 OK", "application/json", &resp);
    }
    Ok(ChatStats {
        n_gen,
        round_ms,
        tps,
    })
}
